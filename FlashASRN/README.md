# SPEC: Flash-ASRN (Tensor Core Banded Kernel)
**Target:** `CapaASRNEstable` en `KIROKOWA/ASRN` (`asrn/nucleo.py`)
**Objetivo:** Migrar búsqueda dispersa (SIMT Gather + GEMV) a Tensor Cores (`mma.sync` / `tl.dot`) reduciendo la latencia en contextos cortos (1k tokens: de 12.1 ms a ~3.5 ms) manteniendo complejidad $O(N)$ y equivalencia numérica.

---

## 1. Principio Geométrico: Ventana Acotada sin Padding
Ordenar la secuencia $t \in [0, N-1]$ de forma estable por `bucket_id` ($b_{t,h} \in [0, 16383]$) genera la permutación $\pi_h$ donde tokens del mismo casillero quedan contiguos y en orden temporal.
* **Teorema:** Para cualquier bloque contiguo de 32 consultas $i \in [m, m+31]$ en el espacio permutado $\pi_h$, sus hasta 32 predecesores del mismo casillero están garantizadamente contenidos en la ventana contigua de 64 claves $k \in [m-32, m+31]$.
* **Ejecución en SRAM:** Cada Threadblock carga 32 consultas y 64 claves contiguas (0% padding), ejecuta GEMM denso `[32, D] x [D, 64]` en Tensor Cores y aplica máscara en registros: `(bucket_i == bucket_k) & (i > k) & (i - k <= 32)`.

---

## 2. Optimizaciones de Hardware Requeridas

1. **Fusión Hash + Confirmación ($D_{aug}$):** Concatenar el vector de hash ($\tilde{H}_{t,h}$, 14 dims + 2 ceros de padding = 16) y el vector de confirmación ($Q_{t,h}, K_{t,h}$) para cumplir alineación de 16 bytes en `bf16` ($D_{aug}$ múltiplo de 16, ej. 32):
   $$\hat{Q}_{t,h} = [\alpha_{hash}\tilde{H}_{t,h}, 0, 0 \;\Vert{}\; d_k^{-1/2}Q_{t,h}], \quad \hat{K}_{j,h} = [\tilde{H}_{j,h}, 0, 0 \;\Vert{}\; K_{j,h}]$$
2. **Sufijos Exactos (4 tokens) en `int64`:** Empaquetar $(x_t, x_{t-1}, x_{t-2}, x_{t-3})$ a 16 bits cada uno en un escalar `int64` antes de permutar. Evaluar coincidencias en registros con XOR bit a bit (`diff = suf_q ^ suf_k`).
3. **Segundo GEMM en Tensor Cores:** Multiplicar matriz de probabilidades post-softmax `[32, 64]` (`bf16`) por los embeddings siguientes permutados $\tilde{V}_{next}$ `[64, D_v]` usando `tl.dot`.
4. **Ordenamiento Estable:** Usar `torch.argsort(bucket_ids, dim=-1, stable=True)` (o `cub::DeviceRadixSort::SortPairs` con `end_bit=14` sobre `uint16_t` en C++) aprovechando que la entrada ya está ordenada por $t$.

---

## 3. Implementación Base (Triton + PyTorch)

```python
import torch
import triton
import triton.language as tl

@triton.jit
def flash_asrn_banded_tc_kernel(
    Q_hat_ptr, K_hat_ptr, V_next_ptr,
    Bucket_ptr, Tau_ptr, Suf64_ptr,
    W_suf_ptr, Gamma_ptr, Out_ptr,
    N,
    stride_qb, stride_qn, stride_qd,
    stride_vb, stride_vn, stride_vd,
    stride_mb, stride_mn,
    D_AUG: tl.constexpr, D_V: tl.constexpr,
    BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    h_idx = pid_bh % 8

    offs_q = pid_m * BLOCK_Q + tl.arange(0, BLOCK_Q)
    mask_q = offs_q < N

    offs_k = pid_m * BLOCK_Q - 32 + tl.arange(0, BLOCK_K)
    mask_k = (offs_k >= 0) & (offs_k < N)

    offs_d_aug = tl.arange(0, D_AUG)
    offs_d_v = tl.arange(0, D_V)

    # 1. Carga coalescente Q_hat [32, D_AUG] y K_hat [64, D_AUG]
    q_ptrs = Q_hat_ptr + pid_bh * stride_qb + offs_q[:, None] * stride_qn + offs_d_aug[None, :] * stride_qd
    k_ptrs = K_hat_ptr + pid_bh * stride_qb + offs_k[:, None] * stride_qn + offs_d_aug[None, :] * stride_qd
    q_tile = tl.load(q_ptrs, mask=mask_q[:, None], other=0.0)
    k_tile = tl.load(k_ptrs, mask=mask_k[:, None], other=0.0)

    # 2. Tensor Core GEMM #1: Hash + Confirmación
    scores = tl.dot(q_tile, tl.trans(k_tile))

    # 3. Metadatos en SRAM
    b_q = tl.load(Bucket_ptr + pid_bh * stride_mb + offs_q * stride_mn, mask=mask_q, other=-1)
    b_k = tl.load(Bucket_ptr + pid_bh * stride_mb + offs_k * stride_mn, mask=mask_k, other=-2)
    tau_q = tl.load(Tau_ptr + pid_bh * stride_mb + offs_q * stride_mn, mask=mask_q, other=0.0)
    tau_k = tl.load(Tau_ptr + pid_bh * stride_mb + offs_k * stride_mn, mask=mask_k, other=0.0)
    suf_q = tl.load(Suf64_ptr + pid_bh * stride_mb + offs_q * stride_mn, mask=mask_q, other=0)
    suf_k = tl.load(Suf64_ptr + pid_bh * stride_mb + offs_k * stride_mn, mask=mask_k, other=0)

    # 4. Sufijos exactos por XOR de bloques de 16 bits
    diff_suf = suf_q[:, None] ^ suf_k[None, :]
    m1 = (diff_suf & 0xFFFF) == 0
    m2 = m1 & ((diff_suf & 0xFFFF0000) == 0)
    m3 = m2 & ((diff_suf & 0xFFFF00000000) == 0)
    m4 = m3 & (diff_suf == 0)

    w0 = tl.load(W_suf_ptr + h_idx * 5 + 0)
    w1 = tl.load(W_suf_ptr + h_idx * 5 + 1)
    w2 = tl.load(W_suf_ptr + h_idx * 5 + 2)
    w3 = tl.load(W_suf_ptr + h_idx * 5 + 3)
    w4 = tl.load(W_suf_ptr + h_idx * 5 + 4)

    suf_bonus = (
        w0
        + tl.where(m1, w1 - w0, 0.0)
        + tl.where(m2, w2 - w1, 0.0)
        + tl.where(m3, w3 - w2, 0.0)
        + tl.where(m4, w4 - w3, 0.0)
    )

    # 5. Reloj de tiempo propio (Tau)
    gamma = tl.load(Gamma_ptr + h_idx)
    delta_tau = tl.maximum(tau_q[:, None] - tau_k[None, :], 0.0)
    scores = scores + suf_bonus - gamma * delta_tau

    # 6. Máscara de casillero y ventana causal de 32 vecinos
    dist_in_bucket = offs_q[:, None] - offs_k[None, :]
    valid_mask = (
        mask_q[:, None] & mask_k[None, :]
        & (b_q[:, None] == b_k[None, :])
        & (dist_in_bucket >= 1) & (dist_in_bucket <= 32)
    )
    scores = tl.where(valid_mask, scores, float("-inf"))

    # 7. Softmax seguro en registros
    row_max = tl.max(scores, axis=1)
    safe_max = tl.where(row_max > float("-inf"), row_max, 0.0)
    probs = tl.where(valid_mask, tl.exp(scores - safe_max[:, None]), 0.0)
    denom = tl.sum(probs, axis=1)
    probs = probs / tl.where(denom > 0.0, denom, 1.0)[:, None]

    # 8. Tensor Core GEMM #2: Copia ponderada de V_next
    v_ptrs = V_next_ptr + pid_bh * stride_vb + offs_k[:, None] * stride_vn + offs_d_v[None, :] * stride_vd
    v_tile = tl.load(v_ptrs, mask=mask_k[:, None], other=0.0)
    out_tile = tl.dot(probs.to(v_tile.dtype), v_tile)

    # 9. Store en orden permutado
    out_ptrs = Out_ptr + pid_bh * stride_vb + offs_q[:, None] * stride_vn + offs_d_v[None, :] * stride_vd
    tl.store(out_ptrs, out_tile.to(v_tile.dtype), mask=mask_q[:, None])


def pack_suffix_64(tokens: torch.Tensor) -> torch.Tensor:
    B, N = tokens.shape
    t16 = tokens.to(torch.int64) & 0xFFFF
    t_pad = torch.cat([torch.zeros((B, 3), dtype=torch.int64, device=tokens.device), t16], dim=1)
    return t_pad[:, 3:] | (t_pad[:, 2:-1] << 16) | (t_pad[:, 1:-2] << 32) | (t_pad[:, 0:-3] << 48)


def flash_asrn_forward(q_hat, k_hat, v_next, bucket_ids, tau, tokens, w_suf, gamma):
    B, H, N, D_aug = q_hat.shape
    D_v = v_next.shape[-1]
    BH = B * H

    suf64 = pack_suffix_64(tokens)[:, None, :].expand(B, H, N).reshape(BH, N)
    b_flat = bucket_ids.reshape(BH, N)
    perm = torch.argsort(b_flat, dim=-1, stable=True)

    idx_d_aug = perm.unsqueeze(-1).expand(-1, -1, D_aug)
    idx_d_v = perm.unsqueeze(-1).expand(-1, -1, D_v)

    q_perm = torch.gather(q_hat.reshape(BH, N, D_aug), 1, idx_d_aug).contiguous()
    k_perm = torch.gather(k_hat.reshape(BH, N, D_aug), 1, idx_d_aug).contiguous()
    v_perm = torch.gather(v_next.reshape(BH, N, D_v), 1, idx_d_v).contiguous()
    b_perm = torch.gather(b_flat, 1, perm).to(torch.int32).contiguous()
    tau_perm = torch.gather(tau.reshape(BH, N), 1, perm).contiguous()
    suf_perm = torch.gather(suf64, 1, perm).contiguous()

    out_perm = torch.empty_like(v_perm)
    grid = (triton.cdiv(N, 32), BH)

    flash_asrn_banded_tc_kernel[grid](
        q_perm, k_perm, v_perm, b_perm, tau_perm, suf_perm,
        w_suf, gamma, out_perm, N,
        q_perm.stride(0), q_perm.stride(1), q_perm.stride(2),
        v_perm.stride(0), v_perm.stride(1), v_perm.stride(2),
        b_perm.stride(0), b_perm.stride(1),
        D_AUG=D_aug, D_V=D_v, BLOCK_Q=32, BLOCK_K=64,
        num_warps=4, num_stages=2,
    )

    out_temporal = torch.empty_like(out_perm)
    out_temporal.scatter_(1, idx_d_v, out_perm)
    return out_temporal.view(B, H, N, D_v)
---

## 4. Diseño del Backward Pass

1. **Contexto guardado (`ctx.save_for_backward`):** Guardar únicamente `perm` (`int32`) y $L_i = \text{safe\_max}_i + \log(\text{denom}_i)$ de forma `[B, 8, N]` (`fp32`). No re-ejecutar `argsort`.
2. **Simetría de Banda Superior:** En el espacio permutado $\pi_h$, cada clave en el bloque $[m, m+31]$ solo recibe gradiente de las consultas en la ventana $[m, m+63]$. Calcular $d\hat{K}$ y $d\tilde{V}_{next}$ con dos llamadas `tl.dot` transpuestas ($P^T \cdot dO$ y $dS^T \cdot \hat{Q}$) sin usar `atomicAdd`.

---

## 5. Plan de Tareas para el Agente (Checklist de Ejecución)

- [x] **Paso 1:** Ejecutar `pytest` sobre la suite actual (76 tests CPU / 7 checks GPU) para confirmar línea base.
- [x] **Paso 2:** En `asrn/nucleo.py`, empaquetar y alinear con `F.pad` las dimensiones de Hash (14) + Confirmación ($d_k$) a múltiplo de 16 (`D_AUG = 32`).
- [x] **Paso 3:** Integrar `flash_asrn_banded_tc_kernel` y `flash_asrn_forward` dentro de `CapaASRNEstable`.
- [x] **Paso 4:** Crear test de paridad numérica (`semilla=0`) comparando logits contra la versión original (tolerancia `< 1e-3` en `bf16`, `< 1e-6` en `fp32` con `allow_tf32=False`).
- [ ] **Paso 5:** (kernel listo; falta el perfil en GPU) Implementar `autograd.Function` con el kernel Backward simétrico y perfilar tiempos Forward+Backward en $N \in [1024, 262144]$.

---

## 6. Implementación (estado)

Todo vive en esta carpeta; `asrn/` (ASRN 1.0 estable) no se toca.

| Archivo | Qué es |
|---|---|
| `asrn_flash/` | Copia del paquete `asrn` (`__init__.py`, `nucleo.py`, `estable.py`) con Flash-ASRN. Se importa como `asrn_flash`. |
| `paridad.py` | Paridad numérica (ida, vuelta y todos los gradientes) contra PyTorch y contra el kernel de v89. |
| `banco.py` | Tiempos y memoria pico de ida + vuelta, de N = 1 024 a 262 144 (solo GPU). |
| `escritura.py` | Escribir paso a paso = texto entero (Flash, v89, PyTorch) y velocidad de prefill y por pieza. |
| `perfil.py` | `torch.profiler` de una capa: reloj contra tiempo de GPU, kernels lanzados, lo que más pesa. |
| `diagnostico.py` | Qué genera el compilador por kernel: `mma.sync` (Tensor Cores) o FMA, registros y spills. |
| `flash_asrn_colab.ipynb` | Cuaderno de Colab (L4 o T4) con todo lo anterior adentro (`%%writefile`). |
| `resultados/` | Mediciones en GPU. |
| `construir_cuaderno.py` | Regenera el cuaderno desde los archivos de la carpeta. |

En `asrn_flash/nucleo.py`: `_fl_puntajes`, `_flash_ida`, `_flash_vuelta_q`, `_flash_vuelta_k`, `_FlashTriton` y
`_casilleros_flash`. `CapaASRN._acumular_triton` y `CapaASRNEstable._acumular_triton` los usan cuando `_usar_flash()`.
`ASRN_FLASH=0` vuelve al kernel de v89 (`_CasillerosTriton`) y `ASRN_TRITON_CASILLEROS=0`, a PyTorch. El modo ESTABLE
(reloj de 64 bits en dos partes y máscara exacta) y el modo v89 están los dos.

### Diferencias con la spec (secciones 1 a 4), por cómo es la capa real

1. **`D_AUG` es 128, no 32.** `φ` no es de 14 dimensiones por tabla: el puntaje de hash es `φ_q · φ_k` sobre las
   8 × 14 = 112 salidas de *todas* las tablas (dividido por `temperatura = √112`), y la confirmación tiene
   `confirmar = 16`. `X = [φ/temp ‖ Qc/√16]` e `Y = [φ ‖ Kc]` suman 112 + 16 = 128, múltiplo de 16 sin relleno.
2. **Sin copias permutadas por tabla.** `X`, `Y` y `V` quedan en orden del texto, `(B, L, ·)`, y el kernel lee filas
   enteras por `ORDEN`. Cada fila son 256 bytes contiguos, así que la lectura ya es coalescente. Las copias
   permutadas de la spec costarían T = 8 veces la memoria de `X`, `Y` y `V`.
3. **El sufijo es el de t-1..t-4, no el de t..t-3.** En la capa, la coincidencia exacta compara las piezas
   *anteriores* (`_anteriores(sig, sufijo)`), y el peso es `w_sufijo[largo]`. La cadena de `tl.where` de la spec
   da lo mismo. El empaque en `int64` necesita `sufijo ≤ 4` y piezas en [0, 65535). Si no se cumple (o si la firma
   sale de `E · r`), el kernel usa el camino de firmas en 32 bits (`EMPACADO=False`). Revisarlo cuesta una
   sincronización por llamada.
4. **El núcleo de tiempo es el de la capa:** `log α_k + (γ_τ / C)(B_k − B_q)`, no `−γ · max(Δτ, 0)`.
5. **La salida no es solo `out`.** El kernel también escribe las señales de la puerta (hay, máximo, pico) y suma
   las T tablas, igual que `_CasillerosTriton`.
6. **Vuelta.** Hay dos formas, sin atómicas, y `ASRN_FLASH_VUELTA` elige:
   - `unica` (por omisión): un kernel, como el de v89. Recalcula los puntajes una vez y escribe dos lugares por
     llave.
   - `banda`: la simetría de banda de la spec. El kernel de preguntas escribe `dX`, `delta = Σ P·dP` y las partes
     de `γ` y `w_sufijo`. El de llaves toma un bloque de C llaves contra las 2C preguntas que lo ven y calcula
     `P = exp(S − LSE)`, con el LSE guardado en la ida. Usa 20% menos memoria, pero recalcula una vez más: en la
     L4 fue ~15% más lenta que la vuelta de v89.
7. **T4.** sm_75 no tiene bf16 en los Tensor Cores: allí se usa fp16. Con bf16 en una GPU anterior a sm_80,
   `_usar_flash()` devuelve `False`.
8. **Tiles.** El producto `X·Yᵀ` se hace en rebanadas de `BK` columnas, y `V` en bloques de `BD`. Por omisión:
   `BK=16`, `BD=32` y 8 warps, la configuración sin spills de registros en sm_75 y sm_89. Se cambian con
   `ASRN_FLASH_BK`, `ASRN_FLASH_BD` y `ASRN_FLASH_WARPS`.

### Lo que está comprobado y lo que no

- **Paridad, en CPU con el intérprete de Triton** (`TRITON_INTERPRET=1 python paridad.py`): `CapaASRN` y
  `CapaASRNEstable` dan lo mismo que PyTorch. En fp32 la diferencia es ≤ 1e-7 en la salida y ≤ 7e-5 relativo en
  los gradientes. En bf16 queda dentro del criterio de `tests/test_nucleo.py`. Pasa con sufijo empacado y sin
  empacar, y con largos de 5, 70, 90 y 100.
- **T4, primera versión** (`resultados/banco_t4_v1.json`, fp16, d = 256, una capa, ida + vuelta). Tiles
  completas, 4 warps y `BD = 64`.

  | N | Flash | v89 | PyTorch |
  |---:|---:|---:|---:|
  | 1 024 | 15.3 ms | 16.0 ms | 14.7 ms |
  | 8 192 | 44.9 ms | 82.2 ms | 22.1 ms |
  | 65 536 | 343 ms | 643 ms | — |
  | 262 144 | 1 383 ms | 2 568 ms | — |

  Flash es 1.86× más rápido que v89 y usa 20% menos memoria. Pero PyTorch le gana 2× en N = 8 192.
- **Por qué** (`diagnostico.py`, compilando con el ptxas de Triton 3.9):
  - En sm_75, Triton no emite `mma.sync` ni para un `tl.dot` de 64×64 en fp16: todo va por FMA en los CUDA cores.
    En sm_80 y sm_89 sí.
  - Con las tiles completas, los kernels de v89 y la primera versión de Flash hacían spills de 4 a 7 KB de pila
    por hilo.
  - Con las tiles actuales, en sm_89 Flash usa Tensor Cores y no tiene spills: pila de 0 B en los tres kernels,
    frente a 3.6 KB en la vuelta de v89. En sm_75 la pila queda entre 0 y 128 B, pero sigue sin Tensor Cores.
- **L4, primera versión** (`resultados/banco_l4_v1.json`, bf16, d = 256, una capa, ida + vuelta). Flash con
  tiles sin spills y vuelta en banda:

  | N | Flash | v89 | PyTorch |
  |---:|---:|---:|---:|
  | 1 024 | 11.0 ms | 10.7 ms | 14.0 ms |
  | 8 192 | 11.2 ms | 10.9 ms | 15.9 ms |
  | 65 536 | 50.6 ms | 43.1 ms | 129.4 ms |
  | 262 144 | 220 ms | 185 ms | 539 ms |

  - Con Tensor Cores, los kernels de Triton le ganan a PyTorch 2.5–2.9×.
  - La vuelta en banda deja a Flash 15–19% más lento que v89. Por eso se agregó la vuelta `unica`, que es ahora
    la de omisión.
  - Hasta N = 8 192, el paso tarda ~11 ms sin importar el largo. Ese piso no es el kernel de casilleros: es lo que
    mide `perfil.py`.
- **L4, segunda versión** (`resultados/banco_l4_v2.json`): vuelta única por omisión.

  | N | Flash (única) | Flash (banda) | v89 | PyTorch |
  |---:|---:|---:|---:|---:|
  | 8 192 | 11.7 ms | 12.0 ms | 11.3 ms | 16.4 ms |
  | 65 536 | 47.9 ms | 50.7 ms | 43.3 ms | 129.8 ms |
  | 262 144 | 206.7 ms | 221.7 ms | 185.9 ms | 539.7 ms |

  La vuelta única mejora 7% sobre la banda, pero v89 sigue ~10% adelante. Faltan el perfil y el barrido de tiles
  para saber por qué.
- **Paridad en 16 bits en la L4:** `log_kappa_racha` quedó a 0.107 de fp32 con Flash, contra 0.033 con PyTorch.
  Es un escalar que suma todas las posiciones y le llega por la puerta. Ahora la referencia también incluye el
  kernel de v89 en 16 bits: Flash no tiene que ser peor que lo que ya se usa.
- **Escritura, en CPU con el intérprete:** escribir paso a paso da los mismos logits que el texto entero (dif.
  máxima 3e-7), con Flash y con PyTorch, en las dos capas. Los dos modos escriben el mismo texto.
- **L4, tercera medición** (`resultados/banco_l4_v3.json`): repite la segunda dentro de ±1%; la medición es
  reproducible.
- **Autotuning (pendiente de medir en GPU):** los kernels Flash prueban 12 configuraciones de `BK`, `BD` y warps
  en la primera llamada con cada `(L, DA, D)`, incluida la del kernel de v89, y se quedan con la más rápida.
  `banco.py` muestra la elegida. `ASRN_FLASH_AUTO=0`, o fijar `ASRN_FLASH_BK`/`BD`/`WARPS`, vuelve a una
  configuración fija. En el intérprete pasan la paridad y la escritura con la configuración fija; el autotuning
  en sí no se ha ejecutado todavía.
- **Paridad de las dos vueltas:** las dos pasan en el intérprete. En 16 bits, los gradientes del MLP del hash
  (`afin_palabra.*`) son caóticos también en PyTorch: quedan entre 60% y 170% lejos de fp32. La prueba los reporta
  como no informativos en vez de juzgar el kernel con ellos.
- **Falta medir:** la vuelta `unica` y el perfil en la L4.
