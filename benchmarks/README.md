# Experimentos / Benchmarks

El banco de pruebas de ASRN 1.0 y los cuadernos de Google Colab que lo corren. Los resultados están en
[`resultados/`](../resultados/LEEME.md); el análisis, en [`ASRN_Technical_Report.md`](../ASRN_Technical_Report.md).

| Archivo | Qué hace |
|---|---|
| `banco_a100.ipynb` | **El banco completo en una A100** contra los rivales en su mejor versión disponible: estabilidad numérica en la GPU, una capa sola, un modelo de ~50 M, escritura, copia, MQAR, WikiText-103 y la ablación. Guarda cada resultado en Drive y retoma si Colab se desconecta |
| `banco_asrn.py` | El banco en sí: costo exacto (FLOPs y bytes guardados), latencia, escritura, calidad (copia, MQAR, texto) y ablación; perfiles `cpu` y `a100` |
| `banco_gpu.py` | Lo que solo se mide en GPU: estabilidad (reloj de 32 bits con `cumsum` de CUDA, kernel `ESTABLE`, fuga causal, reloj corrido, TF32), capa sola, modelo de ~50 M, escritura y las gráficas |
| `banco_modelos.py` | ASRN y sus variantes de ablación, y las capas de referencia para el costo exacto |
| `modelos_oficiales.py` | Los rivales: Transformer++ (receta de Llama con FlashAttention-2), Mamba-2 (`mamba_ssm`) y RWKV-7 (`flash-linear-attention`), con escritura paso a paso |
| `rivales_lineales.py` | Reimplementaciones de Mamba-2 y RWKV-7 (con los kernels de flash-linear-attention): se usan si el original no se puede instalar |
| `pruebas_gpu_a100.ipynb` | El cuaderno de verificación en GPU de v89 (pruebas, comprobaciones en GPU, velocidad, copia y WikiText contra las reimplementaciones); produjo las corridas de `archive_v89/resultados/` |
| `fuentes/` | Los programas que arman los cuadernos (incluido el de `entrenar_100m/`) |

**Correr el banco en CPU** (el costo exacto y la calidad a escala chica):

```bash
python experimentos/banco_asrn.py costo latencia escritura      # ~5 min
TRITON_INTERPRET=1 python experimentos/banco_asrn.py costo_kernel
python experimentos/banco_asrn.py calidad ablacion --tareas copia,mqar
python experimentos/banco_asrn.py resumir                       # tablas en resultados/banco_cpu/RESUMEN.md
```

La tarea de texto en CPU lee la documentación de Vim 9.1 de `/usr/share/vim/vim91/doc` (paquete `vim-runtime`).

**Cambiar un cuaderno:** no edites el `.ipynb` a mano. Cambia su fuente en `fuentes/` y vuelve a generarlo desde la
carpeta principal del repositorio:

```bash
python experimentos/fuentes/construir_banco_a100.py experimentos/banco_a100.ipynb
python experimentos/fuentes/construir_pruebas_gpu.py experimentos/pruebas_gpu_a100.ipynb
python experimentos/fuentes/construir_entrenar_100m.py entrenar_100m/entrenar_asrn_100m.ipynb
```

Lo que se usó para desarrollar v89 (el experimento de citas, la medición de velocidad por versión, las sondas
numéricas) está en [`archive_v89/`](../archive_v89/README.md).
