# Training a 100-million-parameter ASRN on FineWeb

Everything needed to train from scratch an ASRN 1.0 language model of **103.5 million parameters** in Google Colab,
with **FineWeb** data downloaded from Hugging Face.

| File | What it does |
|---|---|
| `entrenar_asrn_100m.ipynb` | The Colab notebook: open this one. It does everything in order and can be re-run if it is interrupted |
| `preparar_fineweb.py` | Downloads FineWeb, tokenizes it with the GPT-2 tokenizer and writes the `.bin` files (continues where it stopped if interrupted) |
| `entrenar.py` | Trains with `asrn.entrenar()` (stable layer); saves every 100 steps and resumes from there by itself. `--modelo transformer` trains the Transformer++ rival with the same recipe |
| `experimento_100m.ipynb` | **The experiment**: trains ASRN and the Transformer++ rival on the same data, runs every test and compares them, and ends with a PDF search demo (see below) |
| `pruebas.py` | The tests, `RESUMEN.md` with the plots, and the search demo (`buscar()`) |
| `modelos.py` | The Transformer++ rival (102.3 M parameters, 9 layers of width 768) and a loader for both models |

## The model and the recipe

| | |
|---|---|
| Shape | 12 layers of width 768 (like GPT-2 small); one ASRN layer every two blocks, 6 in total |
| Parameters | **103,473,612** in total; 64.9 million without the vocabulary (the vocabulary matrix is shared by input and output) |
| Tokenizer | GPT-2 (`tiktoken`), 50,257 tokens; `<\|endoftext\|>` between documents |
| Data | FineWeb, 10-billion-token sample (`HuggingFaceFW/fineweb`, `sample/10BT`). Training: 2 billion tokens (~20 per parameter, the Chinchilla ratio). Validation: 10 million from a file that training does not use |
| Step | 16 texts of 1,024 tokens, 32 accumulated batches: 524,288 tokens per step, 3,815 steps |
| Optimizer | AdamW, betas (0.9, 0.95), weight decay 0.1, gradient clipping 1.0 |
| Learning rate | 2e-3; 200 warm-up steps and cosine down to 2e-4 |
| Precision | bf16 (autocast); with `COMPILAR = True`, PyTorch 2.14 and `torch.compile` by parts |

Other shapes above 100 million (changing `ANCHO` and `CAPAS` in the notebook): 14 × 768 = 114 million,
13 × 832 = 123 million, 16 × 704 = 108 million. The notebook and `entrenar.py` stop if the model falls below
100 million.

## How to run it

1. Open `entrenar_asrn_100m.ipynb` in Google Colab (**File → Upload notebook**).
2. **Runtime → Change runtime type → A100 GPU**.
3. **Runtime → Run all**. It asks for permission to use Google Drive and, if the repository is private, for the
   repository ZIP (on GitHub: **Code → Download ZIP**).

Everything is kept in `My Drive/asrn_100m/`:

```
asrn_100m/
├── codigo/       copy of the repository (every session uses the same code)
├── datos/        val.bin, train_000.bin, ... and info.json (~4 GB)
└── modelo/       modelo.pt (to resume), modelo.mejor.pt, asrn_100m.pt (the final one), registro.txt, curvas.html
```

**If Colab disconnects**, open the notebook again and **Run all**: the data is not prepared again and training
continues from the last saved point (every 100 steps, about 10 minutes of work).

**Without the notebook**, from the repository root (see each script's `--help` for the options):

```bash
python examples/train_100m/preparar_fineweb.py --salida DATA_DIR [--piezas 2000000000] [--val 10000000]
python examples/train_100m/entrenar.py --datos DATA_DIR --salida MODEL_DIR [options]
```

To change the notebook, edit its builder and regenerate it:
`python benchmarks/builders/construir_entrenar_100m.py examples/train_100m/entrenar_asrn_100m.ipynb`.

## Time and cost

- Preparing the data: 20–40 minutes, only once.
- Training: about 5–7 hours on an A100 with 2 billion tokens (depends on the A100 you get and on whether it compiles).
  The log shows the speed and how much is left. With `PIEZAS = 1_000_000_000` it takes half.
- Space in Drive: ~6 GB.

## Using the model

```python
import asrn, tiktoken, torch
modelo = asrn.cargar('asrn_100m.pt', 'cuda')
enc = tiktoken.get_encoding('gpt2')
x = torch.tensor([enc.encode_ordinary('The history of the city began')], device='cuda')
salida, _ = asrn.escribir(modelo, x, n_nuevos=80, temperatura=0.8, top_k=40, devolver_logits=False)
print(enc.decode(salida[0].tolist()))
```

## The experiment: ASRN against a Transformer++

`experimento_100m.ipynb` answers whether ASRN works at this scale by training a **Transformer++** (the Llama recipe:
RMSNorm, SwiGLU, RoPE, FlashAttention-2 through SDPA; 9 layers of width 768, 102.3 M parameters) on **the same
tokens, with the same loop, batches and learning-rate schedule** as the 103.5 M ASRN, and testing both:

| Test | Question |
|---|---|
| `posiciones` | Does the loss keep falling with more context, beyond the 1,024 training tokens? (FineWeb validation and PG-19 books, up to 32,768 tokens) |
| `aguja` | Is a 5-digit pass key hidden in 1k–32k tokens of real text recovered, at 5 depths? |
| `cita` | Given the first 32 tokens of a 64-token passage that is in the context, how many of the next 32 are right? A control without the passage measures what the language model guesses alone |
| `lambada`, `hellaswag`, `arc` | Zero-shot LAMBADA (OpenAI), HellaSwag and ARC-Easy, in the lm-evaluation-harness format (own code: close to, not identical with, that library) |
| `velocidad` | Training tokens/s with 1k–32k tokens per sequence at 16,384 tokens per step: prediction 3 of the technical report |
| `escritura` | ms per new token with 1k–64k tokens of context: prediction 10 |

Each result is saved as `asrn_100m/pruebas/<asrn|transformer>/<test>.json` in Drive (nothing is repeated after a
disconnect), and `pruebas.py --resumir` writes `RESUMEN.md` and the plots. The last section is a **search demo**:
upload a PDF and the beginning of a sentence; an exact search gives the pages where it appears, and each model reads
the whole document and continues the sentence, which shows whether it copies what really follows.

Without the notebook:

```bash
python examples/train_100m/entrenar.py --modelo transformer --datos DATA_DIR --salida RIVAL_DIR [options]
python examples/train_100m/pruebas.py --modelo MODEL_DIR/asrn_100m.pt --datos DATA_DIR --salida TESTS_DIR
python examples/train_100m/pruebas.py --modelo RIVAL_DIR/transformer_100m.pt --datos DATA_DIR --salida TESTS_DIR
python examples/train_100m/pruebas.py --resumir TESTS_DIR
```

Time on an A100 with 2 billion tokens: 5–7 h for ASRN, 4–6 h for the Transformer++ (estimates from the ~50 M bench),
about 1 h of tests. One seed per model: small differences are not conclusive.

`--fuente fineweb2-es` prepares the Spanish part of FineWeb2 instead (still with the GPT-2 tokenizer, which needs
more tokens per word in Spanish); the English-only tests are skipped with that source.

## Tested

The experiment notebook and `pruebas.py` were run end to end on CPU with small models (4 blocks of width 64), byte
tokens in the GPT-2 shape and no network (the Hugging Face tests were exercised with stand-in data): training both
models, resuming, every test, the summary and the search demo. The passage-copy and pass-key tests were checked with
a perfect-copy oracle (it predicts what followed the last occurrence of the previous 8 tokens): 98–100% of the passage
and 100% of the keys, against a 0–2% control. On a GPU they have not been run yet.

The whole pipeline (prepare, train, interrupt halfway with Ctrl+C, resume, plot, evaluate, generate) was tested on CPU
with a small model, local parquet files and a fake tokenizer of the same shape (no network access to Hugging Face). It
has not been run on a real A100 yet: the memory, speed and quality of the 100-million model are still to be measured.

## Español

### Entrenar ASRN de 100 millones de parámetros con FineWeb

Todo lo necesario para entrenar desde cero un modelo de lenguaje ASRN 1.0 de **103.5 millones de parámetros** en
Google Colab, con datos de **FineWeb** bajados de Hugging Face.

| Archivo | Qué hace |
|---|---|
| `entrenar_asrn_100m.ipynb` | El cuaderno de Colab: abre este. Hace todo en orden y se puede volver a correr si se corta |
| `preparar_fineweb.py` | Baja FineWeb, lo tokeniza con el tokenizador de GPT-2 y escribe los `.bin` (sigue donde quedó si se corta) |
| `entrenar.py` | Entrena con `asrn.entrenar()` (capa estable); guarda cada 100 pasos y sigue solo desde ahí. `--modelo transformer` entrena el rival Transformer++ con la misma receta |
| `experimento_100m.ipynb` | **El experimento**: entrena ASRN y el rival Transformer++ con los mismos datos, corre todas las pruebas, los compara y termina con una demo de buscador en un PDF (ver abajo) |
| `pruebas.py` | Las pruebas, `RESUMEN.md` con las gráficas y la demo del buscador (`buscar()`) |
| `modelos.py` | El rival Transformer++ (102.3 millones de parámetros, 9 capas de ancho 768) y un cargador para los dos modelos |

### El modelo y la receta

| | |
|---|---|
| Forma | 12 capas de ancho 768 (como GPT-2 small); una capa ASRN cada dos bloques, 6 en total |
| Parámetros | **103 473 612** en total; 64.9 millones sin el vocabulario (la matriz de vocabulario es la misma de entrada y de salida) |
| Tokenizador | GPT-2 (`tiktoken`), 50 257 piezas; `<\|endoftext\|>` entre documentos |
| Datos | FineWeb, muestra de 10 mil millones de piezas (`HuggingFaceFW/fineweb`, `sample/10BT`). Entrenamiento: 2 mil millones de piezas (~20 por parámetro, la proporción de Chinchilla). Validación: 10 millones de un archivo que el entrenamiento no usa |
| Paso | 16 textos de 1 024 piezas, 32 lotes acumulados: 524 288 piezas por paso, 3 815 pasos |
| Optimizador | AdamW, betas (0.9, 0.95), decaimiento 0.1, recorte de gradiente 1.0 |
| Tasa | 2e-3; 200 pasos de calentamiento y coseno hasta 2e-4 |
| Precisión | bf16 (autocast); con `COMPILAR = True`, PyTorch 2.14 y `torch.compile` por partes |

Otras formas de más de 100 millones (cambiando `ANCHO` y `CAPAS` en el cuaderno): 14 × 768 = 114 millones,
13 × 832 = 123 millones, 16 × 704 = 108 millones. El cuaderno y `entrenar.py` se detienen si el modelo queda por
debajo de 100 millones.

### Cómo correrlo

1. Abre `entrenar_asrn_100m.ipynb` en Google Colab (**Archivo → Subir cuaderno**).
2. **Entorno de ejecución → Cambiar tipo de entorno de ejecución → A100 GPU**.
3. **Entorno de ejecución → Ejecutar todas**. Pide permiso para usar Google Drive y, si el repositorio es privado,
   el ZIP del repositorio (en GitHub: **Code → Download ZIP**).

Todo queda en `Mi unidad/asrn_100m/` de tu Drive:

```
asrn_100m/
├── codigo/       copia del repositorio (todas las sesiones usan el mismo código)
├── datos/        val.bin, train_000.bin, ... e info.json (~4 GB)
└── modelo/       modelo.pt (para seguir), modelo.mejor.pt, asrn_100m.pt (el final), registro.txt, curvas.html
```

**Si Colab se desconecta**, abre el cuaderno otra vez y **Ejecutar todas**: los datos no se repiten y el
entrenamiento sigue desde el último punto guardado (cada 100 pasos, unos 10 minutos de trabajo).

**Sin el cuaderno**, desde la raíz del repositorio (las opciones, con `--help` de cada programa):

```bash
python examples/train_100m/preparar_fineweb.py --salida DIR_DATOS [--piezas 2000000000] [--val 10000000]
python examples/train_100m/entrenar.py --datos DIR_DATOS --salida DIR_MODELO [opciones]
```

Para cambiar el cuaderno, edita su programa y vuelve a generarlo:
`python benchmarks/builders/construir_entrenar_100m.py examples/train_100m/entrenar_asrn_100m.ipynb`.

### Tiempo y costo

- Preparar los datos: 20–40 minutos, una sola vez.
- Entrenar: unas 5–7 horas en una A100 con 2 mil millones de piezas (depende de la A100 que toque y de si compila).
  El registro muestra la velocidad y cuánto falta. Con `PIEZAS = 1_000_000_000` es la mitad.
- Espacio en Drive: ~6 GB.

### Usar el modelo

```python
import asrn, tiktoken, torch
modelo = asrn.cargar('asrn_100m.pt', 'cuda')
enc = tiktoken.get_encoding('gpt2')
x = torch.tensor([enc.encode_ordinary('The history of the city began')], device='cuda')
salida, _ = asrn.escribir(modelo, x, n_nuevos=80, temperatura=0.8, top_k=40, devolver_logits=False)
print(enc.decode(salida[0].tolist()))
```

### El experimento: ASRN contra un Transformer++

`experimento_100m.ipynb` responde si ASRN funciona a esta escala: entrena un **Transformer++** (la receta de Llama:
RMSNorm, SwiGLU, RoPE y FlashAttention-2 a través de SDPA; 9 capas de ancho 768, 102.3 millones de parámetros) con
**las mismas piezas, el mismo bucle, los mismos lotes y la misma curva de la tasa** que el ASRN de 103.5 millones, y
prueba a los dos:

| Prueba | Pregunta |
|---|---|
| `posiciones` | ¿La pérdida sigue bajando con más contexto, más allá de las 1 024 piezas de entrenamiento? (validación de FineWeb y libros de PG-19, hasta 32 768 piezas) |
| `aguja` | ¿Recupera una clave de 5 cifras escondida en 1k–32k piezas de texto real, a 5 profundidades? |
| `cita` | Dadas las primeras 32 piezas de un pasaje de 64 que está en el contexto, ¿cuántas de las 32 siguientes acierta? Un control sin el pasaje mide lo que adivina el modelo de lenguaje solo |
| `lambada`, `hellaswag`, `arc` | LAMBADA (OpenAI), HellaSwag y ARC-Easy sin ejemplos, con el formato de lm-evaluation-harness (código propio: cifras parecidas, no idénticas, a las de esa biblioteca) |
| `velocidad` | Piezas/s al entrenar con 1k–32k piezas por texto y 16 384 piezas por paso: la predicción 3 del reporte técnico |
| `escritura` | ms por pieza nueva con 1k–64k piezas de contexto: la predicción 10 |

Cada resultado queda en Drive como `asrn_100m/pruebas/<asrn|transformer>/<prueba>.json` (nada se repite si Colab se
desconecta), y `pruebas.py --resumir` escribe `RESUMEN.md` y las gráficas. La última sección es una **demo de
buscador**: subes un PDF y el comienzo de una frase; una búsqueda exacta da las páginas donde aparece, y cada modelo
lee el documento entero y continúa la frase, lo que muestra si copia lo que de verdad sigue.

Sin el cuaderno:

```bash
python examples/train_100m/entrenar.py --modelo transformer --datos DIR_DATOS --salida DIR_RIVAL [opciones]
python examples/train_100m/pruebas.py --modelo DIR_MODELO/asrn_100m.pt --datos DIR_DATOS --salida DIR_PRUEBAS
python examples/train_100m/pruebas.py --modelo DIR_RIVAL/transformer_100m.pt --datos DIR_DATOS --salida DIR_PRUEBAS
python examples/train_100m/pruebas.py --resumir DIR_PRUEBAS
```

Tiempo en una A100 con 2 mil millones de piezas: 5–7 h para ASRN, 4–6 h para el Transformer++ (estimaciones a partir
del banco de ~50 millones) y cerca de 1 h de pruebas. Una semilla por modelo: las diferencias chicas no son
concluyentes.

`--fuente fineweb2-es` prepara en cambio la parte en español de FineWeb2 (todavía con el tokenizador de GPT-2, que en
español necesita más piezas por palabra); con esa fuente se omiten las pruebas que son solo en inglés.

### Probado

El cuaderno del experimento y `pruebas.py` se corrieron de punta a punta en CPU con modelos chicos (4 bloques de
ancho 64), piezas de bytes con la forma de GPT-2 y sin red (las pruebas de Hugging Face, con datos de reemplazo):
entrenar los dos modelos, seguir tras un corte, cada prueba, el resumen y la demo del buscador. Las pruebas de copiar un
pasaje y de la aguja se revisaron con un oráculo que copia perfecto (predice lo que siguió a la última aparición de las
8 piezas anteriores): 98–100% del pasaje y 100% de las claves, contra 0–2% del control. En una GPU todavía no se han
corrido.

Toda la cadena (preparar, entrenar, cortar a la mitad con Ctrl+C, seguir, graficar, evaluar, escribir) se probó en
CPU con un modelo chico, parquet locales y un tokenizador falso de igual forma (sin red a Hugging Face). En una A100
de verdad todavía no se ha corrido: la memoria, la velocidad y la calidad del modelo de 100 millones están por medirse.
