# Resultados en GPU (A100, octubre 2026)

Una corrida completa de `pruebas_gpu_a100.ipynb` en Google Colab: NVIDIA A100-SXM4-40GB, PyTorch 2.11.0 (CUDA 13.0),
Python 3.13, cuentas en bf16. Los números se publican tal como salieron, incluidos los que no favorecen a ASRN.

| Archivo | Contenido |
|---|---|
| `RESUMEN.md` | Todas las tablas que generó el cuaderno, sin editar |
| `resultados.json` | Todos los números (cada corrida, cada medición, cada curva de aprendizaje) |
| `verificacion_gpu.json` | Las 7 comprobaciones de `verificar_gpu_v89.py` |
| `*.png` | Las gráficas |
| `cuaderno_ejecutado_a100.ipynb` | El cuaderno tal como corrió, con todas sus salidas |

## Qué se comprobó

- **ASRN da lo mismo en GPU que en CPU:** misma salida y mismo gradiente (diferencia máxima 6·10⁻⁷, el redondeo normal
  de 32 bits). Causalidad: el futuro no cambia el pasado. Escribir paso a paso da lo mismo que procesar el texto entero.
- **Entrena en bf16** (un modelo de 31 millones aprende: pérdida de 9.7 a 0.2), el checkpoint por niveles baja la
  memoria de 3 390 MB a 1 756 MB y a 1 147 MB, y FSDP con NCCL da exactamente lo mismo repartido que sin repartir.
- **Lo que falló en esta corrida y ya está arreglado:**
  - `torch.compile` falla con PyTorch 2.11 en la A100 (un error interno del compilador Triton, no de ASRN; con
    PyTorch 2.14 funciona en CPU). Ahora la comprobación se marca *saltada* con PyTorch anterior a 2.14.
  - 2 pruebas automáticas de FSDP fallaron: en una máquina con GPU, FSDP armaba su "malla" (cómo se ordenan los
    procesos) en la GPU aunque la prueba usara comunicación por CPU. Arreglado en `repartir_fsdp`: con gloo la malla
    va en la CPU. Esto no afecta al uso normal con GPU (NCCL), que pasó la comprobación 3.

## Una capa sola: tiempo y memoria según el largo del texto

*Pendiente* = cómo crece el costo: 1 es lineal (el doble de texto, el doble de costo), 2 es cuadrático (el doble de
texto, cuatro veces el costo).

- **Tiempo:** ASRN crece de forma lineal (pendiente 0.88); la atención con FlashAttention, de forma cuadrática (1.88).
  FlashAttention es más rápida hasta 65 mil piezas; **ASRN es más rápida desde 131 mil** (284 ms contra 367 ms) y
  **2.6 veces más rápida con 262 mil** (562 ms contra 1 449 ms).
- **Memoria:** las dos crecen de forma lineal, pero **ASRN usa unas 4 veces más memoria** que FlashAttention a
  cualquier largo (16.8 GB contra 4.1 GB con 262 mil piezas). La atención ingenua (la que arma la tabla de N×N) se
  queda sin memoria desde 16 mil piezas.

## Un modelo entero de ~50 millones de parámetros

- **El Transformer entrena más rápido:** 5.9 veces más piezas por segundo con textos de 1 024 (207 mil contra 35 mil)
  y 2.1 veces con textos de 32 mil (92 mil contra 44 mil). La velocidad de ASRN casi no cambia con el largo; la del
  Transformer baja, pero en este rango sigue arriba.
- **Memoria:** ASRN 28.7 GB, ASRN con checkpoint 17.1 GB, Transformer 22.2 GB.

## Copiar desde lejos (memoria a larga distancia)

Cada modelo (~2.5 millones de parámetros) aprende a repetir un pedazo de texto que vio mucho antes. Se entrena con
textos de 1 024 piezas y se prueba también con textos 4 y 16 veces más largos. Al azar se acertaría 0.2%.

| Modelo | Con 1 024 | Con 4 096 | Con 16 384 |
|---|---|---|---|
| ASRN | 99.9% ± 0.0 | 99.8% ± 0.3 | 83.4% ± 25.9 |
| Transformer | 67.7% ± 43.6 | 0.2% | 0.2% |
| Solo bloques locales (ASRN sin su capa de copia) | 0.2% | 0.2% | 0.2% |

- ASRN aprendió la tarea con las 3 semillas y **la sigue haciendo con textos más largos de los que vio**. Con 16 veces
  el largo, una de las 3 semillas baja a 54% (las otras: 97% y 99.8%).
- El Transformer la aprendió bien con 1 de 3 semillas (99.7%), a medias con otra (85%) y casi nada con la tercera
  (18%); con textos más largos no acierta nunca.
- Sin la capa de copia no se aprende: lo que hace el trabajo es la capa ASRN.
- Ojo: ASRN solo aprendió con la tasa de aprendizaje más alta (0.003); con 0.001 no aprendió. Y cada corrida de ASRN
  tardó unos 9.5 minutos contra 36 segundos del Transformer.

## Texto real: WikiText-103

Dos modelos de ~44 millones de parámetros ven las mismas 30 millones de piezas (tokenizador de GPT-2), con textos de
1 024. *Perplejidad*: qué tan sorprendido está el modelo por el texto que sigue; menos es mejor.

| Modelo | Perplejidad con 1 024 | Perplejidad con 4 096 | Tiempo por corrida |
|---|---|---|---|
| ASRN | **56.75 ± 0.61** | **52.76 ± 0.72** | 12.7 min |
| Transformer | 63.76 ± 0.48 | 128.17 ± 2.77 | 3.1 min |

- **Con los mismos datos, ASRN predice mejor** (11% menos perplejidad) y la diferencia es mucho mayor que lo que varía
  entre semillas.
- **Con textos 4 veces más largos de los que vio, ASRN mejora** (usa el contexto extra) y el Transformer empeora
  mucho (no sabe usar posiciones que nunca vio).
- **Pero ASRN tardó 4 veces más.** Esta comparación es a igual cantidad de datos, no a igual tiempo de cómputo. Con
  los mismos 12.7 minutos el Transformer habría visto unas 4 veces más texto; eso no se ha medido.

## Lo que estos resultados no dicen

- Son modelos chicos (hasta 50 millones de parámetros) y entrenamientos cortos (30 millones de piezas, unos minutos).
  No dicen qué pasa con modelos de miles de millones.
- Solo se probaron dos tasas de aprendizaje por modelo (0.001 y 0.003); con otras, cualquiera de los dos podría mejorar.
- No hay comparación a igual tiempo de cómputo, ni contra otras arquitecturas lineales (Mamba, RWKV y similares).
- Hoy la capa ASRN es lenta para entrenar textos cortos y medianos: su ventaja de velocidad aparece por encima de
  ~100 mil piezas, y su memoria es mayor que la de FlashAttention.
