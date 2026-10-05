# ASRN — Adaptive Sparse Recurrence Network (Red de Recurrencia Dispersa Adaptativa)

**Una capa de copia para modelos de lenguaje: con tablas de hash aprendidas encuentra dónde apareció antes el contexto actual y copia lo que vino después, con memoria proporcional al largo del texto.**

[English version](README.md) · [Reporte técnico](ASRN_v89_Whitepaper.md) · Licencia: Apache 2.0

---

## Qué es

Un Transformer compara cada pieza de texto con todas las anteriores, y eso cuesta O(N²) en tiempo y memoria. ASRN se especializa en un trabajo concreto, **encontrar y reutilizar lo que ya apareció en el texto**, y lo hace sin comparar todo contra todo:

1. **Tablas de hash aprendidas.** Cada una de las T tablas reparte las posiciones en casilleros. Cada pregunta solo mira a sus C compañeros de casillero más recientes, así que el costo por pieza es constante.
2. **Confirmación por sufijo exacto.** Los candidatos que comparten un final exacto (hasta 4 piezas) con la posición actual reciben un bono aprendido.
3. **Reloj de tiempo propio.** Cada pieza avanza un reloj aprendido β_t ≥ 0. La memoria se desvanece con un núcleo continuo α_s·e^(−κ(B_t − B_s)), medido en ese tiempo propio y no en número de piezas.
4. **Intensidad de Hawkes y racha.** Una intensidad de Hawkes por grupo de palabras y un contador de racha de repetición le dicen a la puerta de copia *cuánto lleva* la cita actual. Su respuesta no monótona le permite aprender cuándo dejar de copiar.
5. **Escaneo asociativo paralelo.** Todas las recurrencias anteriores se calculan con un escaneo par-impar: trabajo O(N), profundidad O(log N) y memoria O(N), estable en fp32 y bf16.

El modelo completo apila bloques locales causales (convolución corta + capa densa) con capas ASRN entre ellos. No usa tabla de posiciones.

![Dentro de una capa ASRN: dónde copiar (verde) y si conviene copiar (naranja)](docs/arquitectura_capa.svg)

**[Cómo funciona, con todas las fórmulas →](ARQUITECTURA.md)**

**Complejidad, dicha con precisión:** la memoria es **O(N)**; el tiempo es **O(N log N)** por los ordenamientos de casilleros. Ambos están muy por debajo del O(N²) de la atención completa.

## Estado (octubre 2026)

Es código de investigación. Separamos lo medido de lo que no se ha medido.

**Confirmado con pruebas automáticas (62 pruebas, CPU):**
- Misma función que las versiones anteriores: los modelos guardados con v85 y v87 cargan y dan la misma salida (salvo
  el redondeo de 32 bits, ~1e-7).
- Checkpointing por niveles (`'asrn'` / `'todo'`): misma pérdida y mismos gradientes. La memoria guardada pasa de 631 MB a 175 MB y a 94 MB en un modelo de prueba (d=256, 8 capas, L=1024).
- Creación en `meta` + `materializar()`: idéntico bit a bit a la creación normal con la misma semilla, sin tener nunca el modelo entero en un solo proceso.
- FSDP2 con 2 procesos (CPU, gloo): la ida, la norma del gradiente y el paso de AdamW coinciden con un solo proceso. Entrenar, guardar y reanudar funcionan en ambos sentidos (1 proceso ↔ varios).
- `torch.compile` hace un solo grafo con los mismos resultados (CPU, PyTorch 2.14).
- Causalidad: cambiar las piezas futuras nunca cambia las salidas anteriores; los casos límite (largo 1, lote 1, vocabulario de 2) funcionan; opciones y archivos equivocados fallan con mensajes claros.

**Confirmado en experimentos (ver el reporte técnico):**
- Tarea sintética de citas: la puerta aprende sola a cortar en el largo máximo de cita de los datos. La racha copiada más larga baja de 63 a 10–11 piezas con el muestreo por defecto, sin perillas al escribir.
- −44% de memoria guardada por capa ASRN frente a v85, con la misma matemática.

**Medido en una GPU A100 (detalle completo en [`resultados_gpu/`](resultados_gpu/LEEME.md)):**
- En GPU da lo mismo que en CPU, respeta la causalidad, entrena en bf16 y FSDP con NCCL da lo mismo repartido.
- Copiar desde lejos (3 corridas, 9 semillas): ASRN acierta 99.9–100% y, con textos 4 veces más largos de los que
  vio, 99.8% ± 0.3, 95.5% ± 7.7 y 99.9% ± 0.2. Con 16 veces varía entre semillas (de 30% a 99.8%; 90.9% ± 9.4 en la
  última corrida). El Transformer del mismo tamaño no acierta nada con textos más largos.
- WikiText-103 con los mismos datos (30 millones de piezas, ~44 millones de parámetros), en las 3 corridas:
  perplejidad 56.8, 57.2 y 57.0 de ASRN contra 63.8, 63.4 y 63.4 del Transformer; con textos 4 veces más largos, ~53
  contra ~121–128. ASRN tarda **1.45 veces más** (4.0 contra 2.8 minutos; antes de acelerarlo, 12.7 minutos); a
  igual tiempo de cómputo no se ha medido.
- Velocidad (después de acelerarlo con kernels Triton, [`docs/RENDIMIENTO.md`](docs/RENDIMIENTO.md)): un modelo de 50
  millones entrena a ~162 mil piezas por segundo con cualquier largo de texto, 4.6 veces más que al principio.
  **Es más rápido que el Transformer desde 16 mil piezas** (1.18 veces con 16 mil, 1.68 con 32 mil) y más lento con
  textos cortos (1.24 veces con 4 mil, 1.41 con mil). Una capa sola es 20 veces más rápida que FlashAttention con 262
  mil piezas (A100 de 80 GB). Compilando por partes (`compilar='partes'`, PyTorch 2.14) entrena a ~183 mil piezas por
  segundo; el Transformer compilado también gana, así que la comparación queda igual: ASRN 1.20 y 1.76 veces más
  rápido con 16 y 32 mil piezas, 1.26 y 1.45 veces más lento con 4 mil y mil.
- Una capa ASRN cada dos bloques (`largo_cada=2`, mismos parámetros) aprende igual (WikiText 57.06 contra 56.97; la
  copia a larga distancia se mantiene) y entrena 16–18% más rápido: es la forma recomendada
  ([`docs/RENDIMIENTO.md`](docs/RENDIMIENTO.md), sección 5f).
- **Contra Mamba-2 y RWKV-7** (los otros modelos de costo lineal, `rivales_lineales.py`; mismos datos y tamaño, 3
  semillas; [`resultados_gpu/`](resultados_gpu/LEEME.md), quinta corrida):
  - **RWKV-7 predice mejor el texto**: perplejidad 47.9 contra 56.5 de ASRN en WikiText-103 (Mamba-2 59.5,
    Transformer 64.3).
  - **Solo ASRN copia desde lejos**: 100% con 1 024 piezas y 99.6% con 4 096; Mamba-2 y RWKV-7, 0.2% y 2.4% (al azar).
  - **Con textos muy largos, la capa ASRN es la más rápida**: 60 ms con 262 mil piezas, contra 216 de Mamba-2, 547 de
    RWKV-7 y 1 485 de FlashAttention. Con textos cortos, Mamba-2 y la atención son más rápidas.

**Sin probar todavía:** varias GPUs, modelos grandes, comparación a igual tiempo de cómputo, Long Range Arena y las
curvas de escalado. Mamba-2 y RWKV-7 son reimplementaciones (no los modelos oficiales entrenados) y su velocidad de
entrenamiento aquí no representa a sus versiones optimizadas.

## El tamaño que quieras

Pide el número de parámetros que quieras y el código arma la configuración:

```python
import asrn_v89 as asrn

cfg = asrn.ConfigASRN.para_parametros('50m', V=32000)       # también '3k', '1.5b', 7e9 ...
print(cfg.d, cfg.n_capas, cfg.contar_parametros())          # 576 9 48785808 (conteo exacto, sin gastar memoria)

cfg = asrn.ConfigASRN.para_parametros('50m', V=32000, n_capas=12)   # fija lo que quieras; lo demás se adapta
```

En la línea de comandos: `--parametros 50m --V 32000`. La búsqueda usa una fórmula exacta del número de parámetros, así
que revisa miles de formas en menos de 4 segundos y queda a menos de 3% de lo pedido, desde unos miles de parámetros
(con una capa ASRN reducida) hasta decenas de miles de millones. Entre las formas a menos de 3%, elige una proporción
ancho/capas cercana a 64. Es una regla de forma razonable, no un óptimo medido. Si lo pedido no se puede (por ejemplo,
un vocabulario tan grande que solo su tabla ya pasa el objetivo, o valores fijados que no dejan nada que mover), avisa,
o da un error que explica por qué cuando lo más cercano queda a más de 50%.

También puedes fijar todo a mano con `asrn.ConfigASRN(V=..., d=..., n_capas=..., ...)`, y `asrn.TALLAS` trae algunas
configuraciones de ejemplo.

Que el código pueda *crear y repartir* un modelo de cualquier tamaño no dice nada de qué tan bien *aprende*. Los modelos
de más de ~300 millones de parámetros nunca se han entrenado.

## Instalar

```bash
pip install -r requirements.txt      # torch>=2.9 y numpy
```

Necesita PyTorch 2.9 o más nuevo y NumPy (lo usa el guardado con el modelo repartido). Todas las pruebas pasan con
PyTorch 2.14 y con 2.9 (donde la prueba de `torch.compile` se salta); con 2.6 a 2.8 fallan las de FSDP.
`torch.compile` es opcional y necesita PyTorch 2.14 (de 2.6 a 2.13 falla o se cae con este modelo). Lo más rápido
en GPU es compilar por partes (`compilar='partes'`, `--compilar`, o `asrn.compilar_partes(modelo)`): los bloques
locales y las partes chicas de cada capa, dejando los kernels Triton de la capa; en una A100 eso solo, en las capas,
bajó el paso de entrenamiento 15%. `compilar=True` (`--compilar todo`) compila el modelo entero y deja de usar los
kernels Triton.

## Uso rápido

```python
import asrn_v89 as asrn

cfg = asrn.ConfigASRN.para_parametros('125m', V=32000)   # el tamaño que quieras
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
python asrn_v89.py --datos piezas.bin --parametros 125m --V 32000 --checkpoint todo --guardar modelo.pt

# varias GPUs (FSDP); con torchrun usa --ancho en lugar de --d
torchrun --nproc_per_node=8 asrn_v89.py --fsdp --parametros 1b --V 32000 --datos piezas.bin --guardar modelo.pt

# reanudar (también de 1 GPU a varias, o al revés); usa el mismo --pasos que la corrida original
python asrn_v89.py --datos piezas.bin --reanudar modelo.pt --guardar modelo.pt
```

Formatos de datos: `.pt` (tensor 1D), `.bin` o `.u16` (uint16 crudo), `.i32` o `.u32` (int32 crudo).

Se reanuda desde el archivo de `--guardar` (trae el estado del optimizador y el paso). El archivo `.mejor.pt` (la mejor
pérdida de validación) trae solo los pesos: se abre con `cargar()`.

## Pruebas

```bash
python test_asrn_v89.py            # las 60 (de 2 a 4 minutos en CPU)
python test_asrn_v89.py fsdp       # solo las que tienen "fsdp" en el nombre
python verificar_gpu_v89.py        # 7 comprobaciones en GPU: bf16, memoria del checkpoint, FSDP con NCCL,
                                   #   torch.compile, GPU = CPU, causalidad, escribir paso a paso
```

**En una GPU (Google Colab, A100):** abre `pruebas_gpu_a100.ipynb` en Colab y elige *Entorno de ejecución → Ejecutar
todas*. Corre las pruebas y las comprobaciones de GPU, mide memoria y tiempo frente a la atención (con FlashAttention y
la ingenua de N×N), entrena ASRN y un Transformer del mismo tamaño en una tarea de copia a larga distancia y en
WikiText-103 (dos tasas de aprendizaje por modelo; la mejor se repite con 3 semillas y se informa el promedio ± la
desviación), y guarda todos los números y gráficas en `resultados_gpu.zip`.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KIROKOWA/ASRN-1/blob/main/pruebas_gpu_a100.ipynb)

**Velocidad:** `medir_velocidad_a100.ipynb` (unos 10 minutos en una A100) compara la versión actual de la capa con la
anterior en la misma sesión y muestra dónde se va el tiempo. Por qué ASRN entrena más lento que un Transformer y el
plan para acelerarlo: [`docs/RENDIMIENTO.md`](docs/RENDIMIENTO.md).

## Archivos

| Archivo | Contenido |
|---|---|
| `asrn_v89.py` | La capa, el modelo, la configuración, entrenar, escribir, FSDP y la línea de comandos |
| `test_asrn_v89.py` | Pruebas |
| `verificar_gpu_v89.py` | Verificación en GPU |
| `medir_velocidad_v89.py`, `medir_velocidad_a100.ipynb` | Velocidad en GPU: antes y ahora, y dónde se va el tiempo |
| `rivales_lineales.py` | Mamba-2 y RWKV-7 (con los kernels Triton de flash-linear-attention): los rivales de costo lineal en las pruebas de GPU |
| `pruebas_gpu_a100.ipynb` | Cuaderno para Google Colab: comprobaciones en GPU, comparación con un Transformer, copia a larga distancia y WikiText-103 |
| `ARQUITECTURA.md`, `docs/` | Cómo funciona: diagramas y todas las fórmulas de la capa; velocidad en `docs/RENDIMIENTO.md` |
| `ASRN_v89_Whitepaper.md` | Reporte técnico: matemática, análisis de memoria, experimentos, limitaciones |
| `experimento_cita_v87.py` | Experimento sintético de citas |
| `versiones_anteriores/` | v85 y v87, solo para que las pruebas y el experimento de citas puedan comparar (no son para usar) |
| `resultados_gpu/` | Resultados de una corrida del cuaderno en una A100: resumen, tablas, gráficas y el cuaderno ejecutado |
| `acantilado_racha.png` | Figura 1 del reporte técnico |

## Limitaciones conocidas

- La ventaja de ASRN viene de encontrar y reutilizar repeticiones. En piezas que nunca se repiten, experimentos anteriores lo midieron un poco peor que una línea base solo local.
- fp16 con FSDP se rechaza a propósito; usa bf16.
- Los pesos van en float32 y la velocidad de bf16/fp16 se obtiene con autocast (`entrenar(..., precision='bf16')`, o
  `torch.autocast` al usar el modelo). Convertir el modelo con `.to(torch.bfloat16)` o `.half()` se rechaza con un
  mensaje claro: la capa mezcla cuentas de 32 y 64 bits (reloj, firmas, claves de los grupos de piezas).
- Al guardar con el modelo repartido (FSDP), los pesos completos y el estado de AdamW se juntan en la memoria del
  proceso 0 (unos 12 bytes por parámetro: ~84 GB para 7B). Al reanudar, los procesos de una misma máquina comparten
  una sola copia del archivo en memoria.

## Cómo se hizo ASRN

ASRN fue concebido y dirigido por **Alexis Calvario**. Suyas son la idea de una capa de copia que encuentra dónde
apareció antes el contexto actual, y la dirección de cada versión: qué probar después, qué resultados conservar y
cuáles descartar.

El código, las pruebas, la corrección de errores y las optimizaciones se escribieron con asistencia de IA (Claude, de
Anthropic), trabajando bajo su dirección a lo largo de todas las versiones de ASRN. Alexis no programa; su papel fue el de la
investigación: proponer las ideas, decidir los experimentos y juzgar los resultados.

Por eso, todo lo que afirma este repositorio está respaldado por algo que se puede correr: las pruebas automáticas
(`python test_asrn_v89.py`), el experimento de citas (`experimento_cita_v87.py`) y la verificación en GPU
(`verificar_gpu_v89.py`). Lo que no se ha medido está marcado como sin probar. Si encuentras algo que no se cumple,
abre un *issue* en GitHub.

## Cómo citar

```bibtex
@misc{asrn2026,
  title  = {ASRN: Adaptive Sparse Recurrence Network},
  author = {Alexis Calvario},
  year   = {2026},
  note   = {https://github.com/KIROKOWA/ASRN-1}
}
```

## Licencia

Apache License 2.0. Puedes usar, modificar y distribuir este código, también con fines comerciales, siempre que conserves los avisos de licencia y de autoría.
