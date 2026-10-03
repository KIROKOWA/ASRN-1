# ASRN — Adaptive Sparse Recurrence Network (Red de Recurrencia Dispersa Adaptativa)

**Una capa de copia para modelos de lenguaje: con tablas de hash aprendidas encuentra dónde apareció antes el contexto actual y copia lo que vino después, con memoria proporcional al largo del texto.**

[English version](README.md) · [Reporte técnico](ASRN_v88_Whitepaper.md) · Licencia: Apache 2.0

---

## Qué es

Un Transformer compara cada pieza de texto con todas las anteriores, y eso cuesta O(N²) en tiempo y memoria. ASRN se especializa en un trabajo concreto, **encontrar y reutilizar lo que ya apareció en el texto**, y lo hace sin comparar todo contra todo:

1. **Tablas de hash aprendidas.** Cada una de las T tablas reparte las posiciones en casilleros. Cada pregunta solo mira a sus C compañeros de casillero más recientes, así que el costo por pieza es constante.
2. **Confirmación por sufijo exacto.** Los candidatos que comparten un final exacto (hasta 4 piezas) con la posición actual reciben un bono aprendido.
3. **Reloj de tiempo propio.** Cada pieza avanza un reloj aprendido β_t ≥ 0. La memoria se desvanece con un núcleo continuo α_s·e^(−κ(B_t − B_s)), medido en ese tiempo propio y no en número de piezas.
4. **Intensidad de Hawkes y racha.** Una intensidad de Hawkes por grupo de palabras y un contador de racha de repetición le dicen a la puerta de copia *cuánto lleva* la cita actual. Su respuesta no monótona le permite aprender cuándo dejar de copiar.
5. **Escaneo asociativo paralelo.** Todas las recurrencias anteriores se calculan con un escaneo par-impar: trabajo O(N), profundidad O(log N) y memoria O(N), estable en fp32 y bf16.

El modelo completo apila bloques locales causales (convolución corta + capa densa) con capas ASRN entre ellos. No usa tabla de posiciones.

**Complejidad, dicha con precisión:** la memoria es **O(N)**; el tiempo es **O(N log N)** por los ordenamientos de casilleros. Ambos están muy por debajo del O(N²) de la atención completa.

## Estado (octubre 2026)

Es código de investigación. Separamos lo medido de lo que no se ha medido.

**Confirmado con pruebas automáticas (41 pruebas, CPU):**
- Misma función que las versiones anteriores: los modelos guardados con v85 a v87 cargan y dan exactamente la misma salida.
- Checkpointing por niveles (`'asrn'` / `'todo'`): misma pérdida y mismos gradientes. La memoria guardada pasa de 631 MB a 175 MB y a 94 MB en un modelo de prueba (d=256, 8 capas, L=1024).
- Creación en `meta` + `materializar()`: idéntico bit a bit a la creación normal con la misma semilla, sin tener nunca el modelo entero en un solo proceso.
- FSDP2 con 2 procesos (CPU, gloo): la ida, la norma del gradiente y el paso de AdamW coinciden con un solo proceso. Entrenar, guardar y reanudar funcionan en ambos sentidos (1 proceso ↔ varios).
- `torch.compile` hace un solo grafo con los mismos resultados (CPU).

**Confirmado en experimentos (ver el reporte técnico):**
- Tarea sintética de citas: la puerta aprende sola a cortar en el largo máximo de cita de los datos. La racha copiada más larga baja de 63 a 10–11 piezas con el muestreo por defecto, sin perillas al escribir.
- −44% de memoria guardada por capa ASRN frente a v85, con la misma matemática.

**Sin probar todavía:** v88 en GPU (el script está incluido: `verificar_gpu_v88.py`), varias GPUs, Long Range Arena, la comparación de velocidad y memoria de v88 contra Transformer, y las curvas de escalado. Versiones anteriores de la capa midieron buena velocidad contra Transformer con contexto largo; esos números se repetirán con esta versión antes de reportarlos.

## Tamaños

`ConfigASRN` describe el modelo entero en un solo objeto. `TALLAS` trae configuraciones listas, con número exacto de parámetros:

| Talla | Parámetros | d | Capas |
|---|---|---|---|
| `nano-3k` | 2,948 | 10 | 2 (capa ASRN reducida, V=48) |
| `esp32-12m` | 11,980,218 | 256 | 14 (V=8000) |
| `30m` | 31,069,686 | 384 | 12 |
| `125m` | 121,207,806 | 768 | 16 |
| `350m` | 331,822,742 | 1024 | 28 |
| `1b` | 1,076,708,878 | 2048 | 24 |
| `7b` | 6,849,740,846 | 4096 | 40 |
| `27b` | 27,053,854,766 | 8192 | 40 |

Que el código pueda *crear y repartir* una talla no dice nada de qué tan bien *aprende*. Las tallas de más de ~300 millones nunca se han entrenado.

## Instalar

```bash
pip install "torch>=2.6"
```

Probado con PyTorch 2.14. FSDP necesita PyTorch 2.6 o más nuevo.

## Uso rápido

```python
import asrn_v88 as asrn

cfg = asrn.TALLAS['125m'].con(V=32000)        # cambia cualquier campo; la configuración se revisa
print(cfg.contar_parametros())                  # conteo exacto, sin gastar memoria

modelo = asrn.crear_desde_config(cfg, semilla=0).to('cuda')
asrn.entrenar(modelo, piezas, validacion=piezas_val, largo=1024, lote=16, pasos=20000,
              guardar_en='modelo.pt')           # bf16, calentamiento + coseno, reanudar, Ctrl+C guarda
texto, _ = asrn.escribir(modelo, inicio, n_nuevos=200)
```

`piezas` es un tensor 1D con los números de pieza de cualquier tokenizador.

## Línea de comandos

```bash
# una GPU
python asrn_v88.py --datos piezas.bin --talla 125m --V 32000 --checkpoint todo --guardar modelo.pt

# varias GPUs (FSDP); con torchrun usa --ancho en lugar de --d
torchrun --nproc_per_node=8 asrn_v88.py --fsdp --talla 1b --V 32000 --datos piezas.bin --guardar modelo.pt

# reanudar (también de 1 GPU a varias, o al revés)
python asrn_v88.py --datos piezas.bin --reanudar modelo.pt --guardar modelo.pt
```

Formatos de datos: `.pt` (tensor 1D), `.bin` (uint16 crudo), `.i32` (int32 crudo).

## Pruebas

```bash
python test_asrn_v88.py            # las 41 (2–3 minutos en CPU)
python test_asrn_v88.py fsdp       # solo las que tienen "fsdp" en el nombre
python verificar_gpu_v88.py        # GPU: bf16, memoria del checkpoint, FSDP con NCCL, torch.compile
```

## Archivos

| Archivo | Contenido |
|---|---|
| `asrn_v88.py` | La capa, el modelo, la configuración, entrenar, escribir, FSDP y la línea de comandos |
| `test_asrn_v88.py` | Pruebas |
| `verificar_gpu_v88.py` | Verificación en GPU |
| `ASRN_v88_Whitepaper.md` | Reporte técnico: matemática, análisis de memoria, experimentos, limitaciones |
| `experimento_cita_v87.py` | Experimento sintético de citas |
| `asrn_v85.py` | Versión base que usan las pruebas |
| `asrn_v87.py` | Versión anterior: la usan el experimento de citas y una prueba de compatibilidad |
| `acantilado_racha.png` | Figura 1 del reporte técnico |

## Limitaciones conocidas

- Correr dentro de un microcontrolador (ESP32) requiere exportar el modelo a C por separado y comprimirlo a 8 bits. Las herramientas TinyML estándar no tienen el ordenamiento por casilleros. `nano-3k` y `esp32-12m` describen modelos para *entrenar*, no una ruta de instalación en la placa.
- La ventaja de ASRN viene de encontrar y reutilizar repeticiones. En piezas que nunca se repiten, experimentos anteriores lo midieron un poco peor que una línea base solo local.
- fp16 con FSDP se rechaza a propósito; usa bf16.

## Cómo citar

```bibtex
@misc{asrn2026,
  title  = {ASRN: Adaptive Sparse Recurrence Network},
  author = {Alberto},
  year   = {2026},
  note   = {https://github.com/KIROKOWA/ASRN-1}
}
```

## Licencia

Apache License 2.0. Puedes usar, modificar y distribuir este código, también con fines comerciales, siempre que conserves los avisos de licencia y de autoría.
