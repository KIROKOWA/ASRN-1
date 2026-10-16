# Resultados / Results

Los resultados del banco de pruebas de ASRN 1.0, tal como salieron (incluido lo que no favorece a ASRN). El análisis
completo, con las salvedades de cada cifra, está en [`ASRN_Technical_Report.md`](../ASRN_Technical_Report.md).

| Carpeta | Qué hay |
|---|---|
| [`banco_a100/`](banco_a100/RESUMEN.md) | `banco_a100.ipynb` en una NVIDIA A100-SXM4-80GB (Colab; PyTorch 2.11, CUDA 13.0, sin compilar), dos ejecuciones (9 y 11 de octubre de 2026): estabilidad en la GPU, capa sola, modelo de ~50 M, escritura, copia, MQAR, WikiText-103 y ablación, contra Transformer++, Mamba-2 y RWKV-7. `resultados.json` (cada corrida, con su entorno), `RESUMEN.md` (las tablas) y las gráficas |
| [`banco_cpu/`](banco_cpu/RESUMEN.md) | `banco_asrn.py` en CPU (4 núcleos, PyTorch 2.14.1): costo exacto por capa (FLOPs y bytes guardados para la vuelta), latencia, escritura y copia a escala chica |

Las cinco corridas de desarrollo de v89 en GPU (contra las reimplementaciones de Mamba-2 y RWKV-7), las variantes del
bloque local, la velocidad compilada y sus gráficas interactivas están en
[`archive_v89/resultados/`](../archive_v89/resultados/LEEME.md).
