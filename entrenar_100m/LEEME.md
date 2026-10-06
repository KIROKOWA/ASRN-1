# Entrenar ASRN de 100 millones de parámetros con FineWeb

Todo lo necesario para entrenar desde cero un modelo de lenguaje ASRN 1.0 de **103.5 millones de parámetros** en
Google Colab, con datos de **FineWeb** bajados de Hugging Face.

| Archivo | Qué hace |
|---|---|
| `entrenar_asrn_100m.ipynb` | El cuaderno de Colab: abre este. Hace todo en orden y se puede volver a correr si se corta |
| `preparar_fineweb.py` | Baja FineWeb, lo tokeniza con el tokenizador de GPT-2 y escribe los `.bin` (sigue donde quedó si se corta) |
| `entrenar.py` | Entrena con `asrn_v89.entrenar()`; guarda cada 100 pasos y sigue solo desde ahí |

## El modelo y la receta

| | |
|---|---|
| Forma | 12 capas de ancho 768 (como GPT-2 small); una capa ASRN cada dos bloques, 6 en total |
| Parámetros | **103 473 612** en total; 64.9 millones sin el vocabulario (la matriz de vocabulario es la misma de entrada y de salida) |
| Tokenizador | GPT-2 (`tiktoken`), 50 257 piezas; `<\|endoftext|>` entre documentos |
| Datos | FineWeb, muestra de 10 mil millones de piezas (`HuggingFaceFW/fineweb`, `sample/10BT`). Entrenamiento: 2 mil millones de piezas (~20 por parámetro, la proporción de Chinchilla). Validación: 10 millones de un archivo que el entrenamiento no usa |
| Paso | 16 textos de 1 024 piezas, 32 lotes acumulados: 524 288 piezas por paso, 3 815 pasos |
| Optimizador | AdamW, betas (0.9, 0.95), decaimiento 0.1, recorte de gradiente 1.0 |
| Tasa | 2e-3; 200 pasos de calentamiento y coseno hasta 2e-4 |
| Precisión | bf16 (autocast); con `COMPILAR = True`, PyTorch 2.14 y `torch.compile` por partes |

Otras formas de más de 100 millones (cambiando `ANCHO` y `CAPAS` en el cuaderno): 14 × 768 = 114 millones,
13 × 832 = 123 millones, 16 × 704 = 108 millones. El cuaderno y `entrenar.py` se detienen si el modelo queda por
debajo de 100 millones.

## Cómo correrlo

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

## Tiempo y costo

- Preparar los datos: 20–40 minutos, una sola vez.
- Entrenar: unas 5–7 horas en una A100 con 2 mil millones de piezas (depende de la A100 que toque y de si compila).
  El registro muestra la velocidad y cuánto falta. Con `PIEZAS = 1_000_000_000` es la mitad.
- Espacio en Drive: ~6 GB.

## Usar el modelo

```python
import asrn_v89 as asrn, tiktoken, torch
modelo = asrn.cargar('asrn_100m.pt', 'cuda')
enc = tiktoken.get_encoding('gpt2')
x = torch.tensor([enc.encode_ordinary('The history of the city began')], device='cuda')
salida, _ = asrn.escribir(modelo, x, n_nuevos=80, temperatura=0.8, top_k=40, devolver_logits=False)
print(enc.decode(salida[0].tolist()))
```

## Probado

Toda la cadena (preparar, entrenar, cortar a la mitad con Ctrl+C, seguir, graficar, evaluar, escribir) se probó en
CPU con un modelo chico, parquet locales y un tokenizador falso de igual forma (sin red a Hugging Face). En una A100
de verdad todavía no se ha corrido: la memoria, la velocidad y la calidad del modelo de 100 millones están por medirse.
