# Results

The measured results of ASRN 1.0, as they came out of the scripts (including what does not favour ASRN). Each folder
has a `RESUMEN.md` with the tables: read the numbers there or in the JSON, not in this index. The analysis, with the
caveats of each figure, is in the [technical report](../docs/TECHNICAL_REPORT.md).

| Folder | Produced by | Contents |
|---|---|---|
| [`banco_a100/`](banco_a100/RESUMEN.md) | the A100 notebook of that time, `banco_a100.ipynb` (now [`benchmarks/asrn_colab.ipynb`](../benchmarks/README.md)): `banco_asrn.py` with the `a100` profile, plus `banco_gpu.py` | The A100 benchmark of 9 and 11 October 2026 |
| [`banco_cpu/`](banco_cpu/RESUMEN.md) | `python benchmarks/banco_asrn.py ...` | The CPU benchmark: exact cost, latency, generation, small-scale copy |
| `citas/` | `python benchmarks/experimento_citas.py` | The bounded-quotation experiment of ASRN 1.0 |

## `banco_a100/`

One NVIDIA A100-SXM4-80GB in Google Colab (PyTorch 2.11.0+cu130, CUDA 13.0, Python 3.13, nothing compiled), against
Transformer++, Mamba-2 (`mamba_ssm`) and RWKV-7 (`flash-linear-attention`): GPU stability, one layer alone, a ~50 M
model, generation, copy, MQAR, WikiText-103 and the ablation.

| File | Contents |
|---|---|
| `resultados.json` | Every number: each training run and seed (with its learning curve), each timing row, the test and GPU-check results, and the environments |
| `RESUMEN.md` | The tables, generated from `resultados.json` by the notebook's last cell |
| `*.png` | The charts: `capa_tiempo`, `capa_memoria` (one layer), `modelo_velocidad` (~50 M model), `escritura` (generation), `calidad_copia`, `calidad_mqar`, `calidad_wikitext`, `ablacion_copia`, `ablacion_mqar` |

**Which execution produced which rows.** The notebook ran twice, the second time resuming from the results saved in
Drive. The execution of **11 October** (code fingerprint sha256 `176cfe250773`) added RWKV-7 to every section and
repeated the stability probes with TF32 disabled; every other row, including the ablation, comes from the execution of
**9 October** (run from a ZIP, without a code fingerprint). In the JSON, `entorno` is the environment of the
last session (11 October, 03:05 UTC), `entornos_anteriores` lists the earlier sessions (9 October 22:42 UTC and
11 October 02:53 UTC), `estado` gives each section's status and minutes in the last session, and each row's
`implementacion` says which implementation of the model was used. The `pruebas` field names the test files as they were
called then (`pruebas/test_asrn_v89.py` and `pruebas/test_asrn_estable.py`, now `tests/test_nucleo.py` and
`tests/test_estable.py`).

## `banco_cpu/`

A 4-thread CPU without GPU, PyTorch 2.14.1 (the `entorno` field); `costo_kernel` ran the Triton kernel in Triton's
interpreter.

| File | Contents |
|---|---|
| `resultados.json` | One key per section: `costo` (exact FLOPs and bytes saved for the backward pass, per layer), `costo_kernel` (saved bytes with the Triton kernel), `latencia`, `escritura`, `calidad` (each run with its curve and evaluation) |
| `RESUMEN.md` | The tables, from `python benchmarks/banco_asrn.py resumir` |

The quality section covers only the copy task: as its `nota` field says, the run was stopped midway through it (RWKV-7
with one seed and one learning rate); MQAR, text and the ablation were left to the A100 notebook.

## `citas/`

The bounded-quotation experiment with the ASRN 1.0 stable layer (full layer, `sin_hawkes_racha`,
`puerta_sin_senales`, `sin_puerta`, `sin_reloj`; 3 seeds, 6,000 steps, CPU). What it measures and how to run it:
[`benchmarks/README.md`](../benchmarks/README.md#the-bounded-quotation-experiment-experimento_citaspy).

| File | Produced by | Contents |
|---|---|---|
| `semilla_<s>.json` | `experimento_citas.py --semillas <s>` | One seed: `receta`, `entorno` (date, PyTorch, threads, commit), `texto_real` (quoted fraction and streak-length counts of the real continuation) and, per model, the validation loss, training seconds, `respuesta_racha` (the gate's learned response to the streak, per ASRN layer) and `escritura` (quoted fraction and streak-length counts for each sampling mode). Saved after each model, so it can be partial while a seed runs |
| `semilla_<s>.log` | the console output of that seed's process | Progress lines and warnings |
| `resultados.json` | `experimento_citas.py --resumir` | The seeds joined: validation loss and gate response per seed, and per sampling mode the quoted percentage, number, mean and maximum of streaks, maximum per seed, and the share of streaks longer than 9 |
| `RESUMEN.md` | `experimento_citas.py --resumir` | The same as tables |

`resultados.json` and `RESUMEN.md` appear only once the three seeds have finished and `--resumir` has been run.

## Earlier results

The five v89 development runs on the GPU (against reimplementations of Mamba-2 and RWKV-7), the local-block variants,
the compiled speed and their interactive charts are in [`history/results/`](../history/results/README.md). They used an
earlier protocol and are kept as development history.

## Español

Los resultados medidos de ASRN 1.0, tal como salieron de los programas (incluido lo que no favorece a ASRN). Cada carpeta
tiene un `RESUMEN.md` con las tablas: los números se leen ahí o en el JSON, no en este índice. El análisis, con las
salvedades de cada cifra, está en el [informe técnico](../docs/TECHNICAL_REPORT_es.md).

| Carpeta | Lo produjo | Qué hay |
|---|---|---|
| [`banco_a100/`](banco_a100/RESUMEN.md) | el cuaderno de la A100 de entonces, `banco_a100.ipynb` (hoy [`benchmarks/asrn_colab.ipynb`](../benchmarks/README.md)): `banco_asrn.py` con el perfil `a100`, más `banco_gpu.py` | El banco en A100 del 9 y el 11 de octubre de 2026 |
| [`banco_cpu/`](banco_cpu/RESUMEN.md) | `python benchmarks/banco_asrn.py ...` | El banco en CPU: costo exacto, latencia, escritura, copia a escala chica |
| `citas/` | `python benchmarks/experimento_citas.py` | El experimento de citas acotadas de ASRN 1.0 |

### `banco_a100/`

Una NVIDIA A100-SXM4-80GB en Google Colab (PyTorch 2.11.0+cu130, CUDA 13.0, Python 3.13, sin compilar), contra
Transformer++, Mamba-2 (`mamba_ssm`) y RWKV-7 (`flash-linear-attention`): estabilidad en la GPU, una capa sola, un
modelo de ~50 M, escritura, copia, MQAR, WikiText-103 y la ablación.

| Archivo | Qué hay |
|---|---|
| `resultados.json` | Todos los números: cada entrenamiento y semilla (con su curva), cada fila de tiempos, el resultado de las pruebas y de las comprobaciones en GPU, y los entornos |
| `RESUMEN.md` | Las tablas, generadas desde `resultados.json` por la última celda del cuaderno |
| `*.png` | Las gráficas: `capa_tiempo`, `capa_memoria` (una capa), `modelo_velocidad` (modelo de ~50 M), `escritura`, `calidad_copia`, `calidad_mqar`, `calidad_wikitext`, `ablacion_copia`, `ablacion_mqar` |

**Qué ejecución produjo qué filas.** El cuaderno corrió dos veces, la segunda retomando desde los resultados guardados
en Drive. La ejecución del **11 de octubre** (huella del código sha256 `176cfe250773`) agregó RWKV-7 a todas las
secciones y repitió las sondas de estabilidad con TF32 apagado; todas las demás filas, incluida la ablación, son de la
ejecución del **9 de octubre** (desde un ZIP, sin huella del código). En el JSON, `entorno` es el entorno de la última
sesión (11 de octubre, 03:05 UTC), `entornos_anteriores` lista las sesiones anteriores (9 de octubre 22:42 UTC y 11 de
octubre 02:53 UTC), `estado` da el estado y los minutos de cada sección en la última sesión, y el campo
`implementacion` de cada fila dice qué implementación del modelo se usó. El campo `pruebas` nombra los archivos de
pruebas como se llamaban entonces (`pruebas/test_asrn_v89.py` y `pruebas/test_asrn_estable.py`, hoy
`tests/test_nucleo.py` y `tests/test_estable.py`).

### `banco_cpu/`

Una CPU de 4 hilos sin GPU, PyTorch 2.14.1 (el campo `entorno`); `costo_kernel` corrió el kernel Triton en el
intérprete de Triton.

| Archivo | Qué hay |
|---|---|
| `resultados.json` | Una clave por sección: `costo` (FLOPs exactos y bytes guardados para la vuelta, por capa), `costo_kernel` (bytes guardados con el kernel Triton), `latencia`, `escritura`, `calidad` (cada corrida con su curva y su evaluación) |
| `RESUMEN.md` | Las tablas, de `python benchmarks/banco_asrn.py resumir` |

La sección de calidad cubre solo la copia: como dice su campo `nota`, la corrida se detuvo a mitad de esa tarea
(RWKV-7 con una semilla y una tasa); MQAR, texto y la ablación quedaron para el cuaderno de la A100.

### `citas/`

El experimento de citas acotadas con la capa estable de ASRN 1.0 (capa completa, `sin_hawkes_racha`,
`puerta_sin_senales`, `sin_puerta`, `sin_reloj`; 3 semillas, 6 000 pasos, CPU). Qué mide y cómo se corre:
[`benchmarks/README.md`](../benchmarks/README.md#el-experimento-de-citas-acotadas-experimento_citaspy).

| Archivo | Lo produce | Qué hay |
|---|---|---|
| `semilla_<s>.json` | `experimento_citas.py --semillas <s>` | Una semilla: `receta`, `entorno` (fecha, PyTorch, hilos, commit), `texto_real` (fracción citada y conteo de largos de racha de la continuación real) y, por modelo, la pérdida de validación, los segundos de entrenamiento, `respuesta_racha` (la respuesta aprendida de la puerta a la racha, por capa ASRN) y `escritura` (fracción citada y conteo de largos de racha en cada modo de escritura). Se guarda después de cada modelo, así que puede estar a medias mientras corre una semilla |
| `semilla_<s>.log` | la salida en consola del proceso de esa semilla | Líneas de avance y avisos |
| `resultados.json` | `experimento_citas.py --resumir` | Las semillas juntas: pérdida de validación y respuesta de la puerta por semilla, y por modo de escritura el porcentaje citado, número, media y máximo de las rachas, el máximo por semilla y la fracción de rachas de más de 9 |
| `RESUMEN.md` | `experimento_citas.py --resumir` | Lo mismo en tablas |

`resultados.json` y `RESUMEN.md` aparecen solo cuando terminan las tres semillas y se corre `--resumir`.

### Resultados anteriores

Las cinco corridas de desarrollo de v89 en GPU (contra reimplementaciones de Mamba-2 y RWKV-7), las variantes del
bloque local, la velocidad compilada y sus gráficas interactivas están en
[`history/results/`](../history/results/README.md). Usaron un protocolo anterior y se conservan como historia del
desarrollo.
