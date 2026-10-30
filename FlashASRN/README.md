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

- [ ] **Paso 1:** Ejecutar `pytest` sobre la suite actual (76 tests CPU / 7 checks GPU) para confirmar línea base.
- [ ] **Paso 2:** En `asrn/nucleo.py`, empaquetar y alinear con `F.pad` las dimensiones de Hash (14) + Confirmación ($d_k$) a múltiplo de 16 (`D_AUG = 32`).
- [ ] **Paso 3:** Integrar `flash_asrn_banded_tc_kernel` y `flash_asrn_forward` dentro de `CapaASRNEstable`.
- [ ] **Paso 4:** Crear test de paridad numérica (`semilla=0`) comparando logits contra la versión original (tolerancia `< 1e-3` en `bf16`, `< 1e-6` en `fp32` con `allow_tf32=False`).
- [ ] **Paso 5:** Implementar `autograd.Function` con el kernel Backward simétrico y perfilar tiempos Forward+Backward en $N \in [1024, 262144]$.
