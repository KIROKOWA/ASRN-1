# ASRN — Adaptive Sparse Recurrence Network (Red de Recurrencia Dispersa Adaptativa)

**Una capa de copia para modelos de lenguaje: con tablas de hash aprendidas encuentra dónde apareció antes el contexto actual y copia lo que vino después, con memoria proporcional al largo del texto.**

[English version](README.md) · [Cómo funciona](docs/ARQUITECTURA.md) · [Reporte técnico](docs/ASRN_v89_Whitepaper.md) · [Resultados](resultados/LEEME.md) · Licencia: Apache 2.0

---

## Qué es

Un Transformer compara cada pieza de texto con todas las anteriores, y eso cuesta O(N²) en tiempo y memoria. ASRN se especializa en un trabajo concreto, **encontrar y reutilizar lo que ya apareció en el texto**, y lo hace sin comparar todo contra todo:

1. **Tablas de hash aprendidas.** Cada una de las T tablas reparte las posiciones en casilleros. Cada pregunta solo mira a sus C compañeros de casillero más recientes, así que el costo por pieza es constante.
2. **Confirmación por sufijo exacto.** Los candidatos que comparten un final exacto (hasta 4 piezas) con la posición actual reciben un bono aprendido.
3. **Reloj de tiempo propio.** Cada pieza avanza un reloj aprendido β_t ≥ 0. La memoria se desvanece con un núcleo continuo α_s·e^(−κ(B_t − B_s)), medido en ese tiempo propio y no en número de piezas.
4. **Intensidad de Hawkes y racha.** Una intensidad de Hawkes por grupo de palabras y un contador de racha de repetición le dicen a la puerta de copia *cuánto lleva* la cita actual. Su respuesta no monótona le permite aprender cuándo dejar de copiar.
5. **Escaneo asociativo paralelo.** Todas las recurrencias anteriores se calculan con un escaneo par-impar: trabajo O(N), profundidad O(log N) y memoria O(N), estable en fp32 y bf16.

El modelo completo apila bloques locales causales (convolución corta + capa densa) y pone **una capa ASRN cada dos
bloques** (`largo_cada=2`, la forma por omisión). No usa tabla de posiciones.

![Dentro de una capa ASRN: dónde copiar (verde) y si conviene copiar (naranja)](docs/arquitectura_capa.svg)

**[Cómo funciona, con todas las fórmulas →](docs/ARQUITECTURA.md)**

**Complejidad, dicha con precisión:** la memoria es **O(N)**; el tiempo es **O(N log N)** por los ordenamientos de casilleros. Ambos están muy por debajo del O(N²) de la atención completa.

## Resultados en una GPU A100

ASRN contra un Transformer con FlashAttention y contra **Mamba-2** y **RWKV-7**, las otras capas de costo lineal.
Mismos datos y mismo tamaño para todos, la mejor de dos tasas de aprendizaje y 3 semillas por modelo. Todos los números
están en [`resultados/`](resultados/LEEME.md); **las gráficas interactivas** (pasar el ratón muestra cada número, la
leyenda prende y apaga modelos) están en [`resultados/graficas.html`](resultados/graficas.html): descárgalo y ábrelo
en el navegador.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="resultados/graficas/capa_tiempo_oscuro.svg">
  <img alt="Tiempo de una capa contra el largo del texto: ASRN casi no crece; a 262 mil piezas tarda 60 ms y FlashAttention 1 485 ms" src="resultados/graficas/capa_tiempo_claro.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="resultados/graficas/modelo_velocidad_oscuro.svg">
  <img alt="Piezas por segundo al entrenar un modelo de 50 millones: ASRN se mantiene en ~200 mil con cualquier largo; el Transformer baja de 232 mil a 96 mil" src="resultados/graficas/modelo_velocidad_claro.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="resultados/graficas/texto_perplejidad_oscuro.svg">
  <img alt="Perplejidad en WikiText-103: RWKV-7 47.9, ASRN 57.0, Mamba-2 59.5, Transformer 64.3; con textos 4 veces más largos el Transformer sube a 123" src="resultados/graficas/texto_perplejidad_claro.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="resultados/graficas/copia_oscuro.svg">
  <img alt="Aciertos al copiar de muy atrás: solo ASRN aprende y lo sigue haciendo con textos 4 y 16 veces más largos" src="resultados/graficas/copia_claro.svg">
</picture>

En corto:

- **Textos largos, rápido.** Una capa ASRN tarda 60 ms con 262 mil piezas: 25 veces menos que FlashAttention, 3.6
  menos que Mamba-2 y 9.2 menos que RWKV-7. Con textos cortos FlashAttention y Mamba-2 son más rápidas.
- **Entrenar no se frena.** Un modelo de 50 millones entrena a ~200 mil piezas por segundo con textos de 1 mil o de
  32 mil piezas. El Transformer es 1.16 veces más rápido con 1 024 piezas, empata con 4 096 y es 1.45 y 2.1 veces más
  lento con 16 y 32 mil. Compilando los dos (PyTorch 2.14): ASRN 214 mil piezas/s, Transformer 272 mil con 1 024
  piezas y 104 mil con 32 mil.
- **Copia que generaliza.** Solo ASRN aprende a copiar de muy atrás: 99.97% con textos como los de entrenamiento y
  99.3% con textos 4 veces más largos (con 16 veces, 77% ± 23: varía entre semillas). Transformer, Mamba-2 y RWKV-7
  quedan al azar con textos más largos.
- **Donde pierde.** RWKV-7 predice mejor el texto: perplejidad 47.9 contra 57.0 de ASRN (Mamba-2 59.5, Transformer
  64.3). Con textos 4 veces más largos ASRN mejora a 53.1 y el Transformer se rompe (122.6).

Cómo se aceleró (de 45 mil a 214 mil piezas/s) y por qué el Transformer sigue adelante con textos cortos:
[`docs/RENDIMIENTO.md`](docs/RENDIMIENTO.md).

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

**Medido en GPU A100** (cinco corridas completas del cuaderno; [`resultados/`](resultados/LEEME.md)):
- En GPU da lo mismo que en CPU, respeta la causalidad, entrena en bf16 y FSDP con NCCL da lo mismo repartido.
- Una capa ASRN cada dos bloques (`largo_cada=2`) tiene casi los mismos parámetros, aprende igual (WikiText 57.0
  contra 56.5, dentro de la variación entre semillas; la copia se mantiene) y entrena 13–18% más rápido. Por eso es
  la forma por omisión desde octubre de 2026; `largo_cada=1` da la forma de antes.
- Bloques locales: cambiar la convolución por una memoria que se desvanece (`mezcla='memoria'`) baja la perplejidad
  5.7% pero rompe la copia con textos más largos (35% a 4 veces). La convolución sigue por omisión.

**Revisión de estabilidad (octubre de 2026, en CPU y en una A100; [informe](docs/ESTABILIDAD_Y_BANCO.md)):** se encontraron dos
defectos numéricos en `asrn_v89.py`, corregidos en [`asrn_estable.py`](asrn_estable.py), que usa los mismos pesos y da
lo mismo en el uso normal (salvo el redondeo, 1e-7): (1) la máscara de los casilleros es un puntaje de −1e9, no −∞, así
que con un núcleo de tiempo extremo el softmax manda su masa a llaves no válidas, entre ellas la propia pregunta y piezas
posteriores (una fuga causal, reproducida en PyTorch y en el kernel Triton); (2) el reloj de tiempo propio es una suma
acumulada en 32 bits, que pierde 2% de precisión entre piezas vecinas con 1 millón de piezas, 10% con 4 millones y se
detiene desde 16 millones (el `cumsum` de CUDA en una A100 da lo mismo: 2.2%, 8.6% y el reloj parado en el 16% de
los pasos con 16 millones). La capa estable usa una máscara exacta y un reloj de 64 bits (dos partes de 32 en el
kernel; en GPU su proyección no pasa por TF32), más topes para β, log α y las señales de la puerta, y un recorte
dinámico del gradiente por grupos (`RecorteDinamico`), opcional. En una A100 cierra la fuga exactamente y cuesta +3%
de tiempo y +4–5% de memoria con 262 mil piezas.

**Contra los rivales en una A100 (octubre de 2026):** con nuestro Transformer++ (receta de Llama con
FlashAttention-2; sus normas, RoPE y SwiGLU sin fusionar), Mamba-2 oficial (`mamba_ssm`, sin `causal-conv1d`) y RWKV-7
oficial (`flash-linear-attention`), nada compilado. Un modelo ASRN de ~50 M entrena a 170–173 mil piezas/s con textos
de 1 a 32 mil piezas; el Transformer++ baja de 183 mil a 78 mil (ASRN es 2.17 veces más rápido con 32 mil y 5% más
lento con mil), Mamba-2 queda en ~115 mil y RWKV-7 en 45–49 mil. Una capa sola está entre las más lentas por debajo de
16 mil piezas (un piso de ~12 ms de lanzamientos) y es la más rápida desde ~19 mil (con 262 mil: 22.5 veces la
atención, 2.7 veces un bloque entero de Mamba-2 y 7.8 veces RWKV-7, con 2.0, 1.3 y 0.5 veces su memoria). Escribir es
lo más lento (41 ms por pieza; Transformer++ 14, Mamba-2 25, RWKV-7 35). Calidad a escala chica (3 semillas, dos
tasas): copia con 4 veces el largo de entrenamiento 99.9% (el Transformer++, al azar; Mamba-2 no la aprendió y RWKV-7
no terminó de aprenderla con este presupuesto), MQAR con 4 veces los pares 98.5% contra 54.4% de Mamba-2 y 30.0% de RWKV-7 (el
Transformer++ no aprendió MQAR con este presupuesto) y perplejidad en WikiText-103 (45 M de parámetros, 20 M de
posiciones de entrenamiento) 67.8 contra 72.4 (RWKV-7, que varía mucho entre semillas: no significativo), 74.2
(Mamba-2) y 93.7 (Transformer++). Salvedades en el informe: en una corrida anterior, con otro protocolo y RWKV-7
reimplementado, RWKV-7 fue el mejor en texto; tasas en el borde de la grilla (con 10⁻³ Mamba-2 queda por delante de
ASRN), un solo corpus, lejos de converger.

**Sin probar todavía:** varias GPUs, modelos grandes (el [kit para entrenar uno de 100 millones](entrenar_100m/LEEME.md)
está listo, pero no se ha corrido), comparación a igual tiempo de cómputo, Long Range Arena y las curvas de escalado.
En las cinco corridas de arriba, Mamba-2 y RWKV-7 son reimplementaciones (no los modelos oficiales entrenados) y su
velocidad de entrenamiento allí no representa a sus versiones optimizadas; el banco de octubre de 2026 usa en cambio el
código oficial de Mamba-2 y RWKV-7.

## Entrenar un ASRN de 100 millones

[`entrenar_100m/`](entrenar_100m/LEEME.md) tiene todo para entrenar desde cero un ASRN de **103.5 millones de
parámetros** (12 capas de ancho 768, como GPT-2 small) en Google Colab con **FineWeb** de Hugging Face: baja y
tokeniza los datos, entrena con ~2 mil millones de piezas, guarda en Google Drive cada 100 pasos y sigue solo si Colab
se desconecta, y al final dibuja las curvas, mide la perplejidad y escribe texto de ejemplo. Unas 5–7 horas en una A100.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KIROKOWA/ASRN-1/blob/main/entrenar_100m/entrenar_asrn_100m.ipynb)

## El tamaño que quieras

Pide el número de parámetros que quieras y el código arma la configuración:

```python
import asrn_v89 as asrn

cfg = asrn.ConfigASRN.para_parametros('50m', V=32000)       # también '3k', '1.5b', 7e9 ...
print(cfg.d, cfg.n_capas, cfg.contar_parametros())          # 600 9 48623832 (conteo exacto, sin gastar memoria)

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
locales y las partes chicas de cada capa, dejando los kernels Triton de la capa; en una A100 sube la velocidad de
entrenamiento ~25%. `compilar=True` (`--compilar todo`) compila el modelo entero y deja de usar los kernels Triton.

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
pérdida de validación) trae solo los pesos: se abre con `cargar()`. `--largo_cada 1` da una capa ASRN por bloque (la
forma de antes) y `--mezcla memoria` cambia la convolución de los bloques locales por la memoria.

## Pruebas

```bash
python pruebas/test_asrn_v89.py            # las 62 (de 2 a 4 minutos en CPU)
python pruebas/test_asrn_v89.py fsdp       # solo las que tienen "fsdp" en el nombre
python pruebas/test_asrn_estable.py        # 15 pruebas de la capa con protecciones (asrn_estable.py)
python pruebas/verificar_gpu_v89.py        # 7 comprobaciones en GPU: bf16, memoria del checkpoint, FSDP con NCCL,
                                           #   torch.compile, GPU = CPU, causalidad, escribir paso a paso
```

**En una GPU (Google Colab, A100):** abre [`experimentos/pruebas_gpu_a100.ipynb`](experimentos/pruebas_gpu_a100.ipynb)
en Colab y elige *Entorno de ejecución → Ejecutar todas*. Corre las pruebas y las comprobaciones de GPU, mide memoria y
tiempo frente a la atención (FlashAttention y la ingenua de N×N), Mamba-2 y RWKV-7, entrena todos los modelos del mismo
tamaño en una tarea de copia a larga distancia y en WikiText-103 (dos tasas de aprendizaje por modelo; la mejor se
repite con 3 semillas y se informa el promedio ± la desviación), y guarda todos los números y gráficas en
`resultados_gpu.zip`, con la página interactiva `graficas.html` de esa corrida. Para que las gráficas del repositorio
usen una corrida nueva: descomprímela en `resultados/corrida_N/` y corre
`python resultados/hacer_graficas.py --corrida resultados/corrida_N`.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KIROKOWA/ASRN-1/blob/main/experimentos/pruebas_gpu_a100.ipynb)

**Todo contra los rivales:** [`experimentos/banco_a100.ipynb`](experimentos/banco_a100.ipynb) corre el banco de
[docs/ESTABILIDAD_Y_BANCO.md](docs/ESTABILIDAD_Y_BANCO.md) en una A100 contra Transformer++ (nuestra receta de Llama con
FlashAttention-2), Mamba-2 oficial (`mamba_ssm`) y RWKV-7 (`flash-linear-attention`): las protecciones en la GPU
de verdad, el costo por capa, la velocidad de entrenar y de escribir, copia, MQAR, WikiText-103 y la ablación (~3 h 20
min; guarda en Google Drive después de cada corrida y retoma solo si Colab se desconecta; los resultados de la primera
corrida están en [`resultados/banco_a100/`](resultados/banco_a100/RESUMEN.md)).

**Velocidad:** [`experimentos/medir_velocidad_a100.ipynb`](experimentos/medir_velocidad_a100.ipynb) (unos 10 minutos en
una A100) compara la versión actual de la capa con la anterior en la misma sesión y muestra dónde se va el tiempo.

## Cómo está organizado

```
asrn_v89.py           todo ASRN en un archivo: la capa, el modelo, la configuración, entrenar, escribir, FSDP y la
                      línea de comandos
asrn_estable.py       la capa ASRN con protecciones numéricas para textos muy largos (mismos pesos que asrn_v89)
requirements.txt      torch y numpy
docs/                 cómo funciona (ARQUITECTURA.md), el reporte técnico, la velocidad (RENDIMIENTO.md) y los diagramas
resultados/           las corridas en A100 (resultados.json), las gráficas (SVG y la página interactiva) y su resumen
entrenar_100m/        todo para entrenar un ASRN de 103 millones con FineWeb en Colab
experimentos/         los cuadernos de Colab (pruebas en GPU, velocidad), Mamba-2 y RWKV-7 (rivales_lineales.py), el
  fuentes/            banco de pruebas (banco_asrn.py) y el experimento de citas; en fuentes/, los que arman los cuadernos
pruebas/              las pruebas automáticas y la verificación en GPU
  versiones_anteriores/   v85 y v87, solo para que las pruebas y el experimento de citas puedan comparar
```

## Limitaciones conocidas

- La ventaja de ASRN viene de encontrar y reutilizar repeticiones. En piezas que nunca se repiten, experimentos anteriores lo midieron un poco peor que una línea base solo local.
- En `asrn_v89.CapaASRN` el reloj de tiempo propio es de 32 bits: con más de ~1 millón de piezas por texto, usa
  `asrn_estable` (reloj de 64 bits y máscara exacta).
- Escribir (`escribir`) puntúa la pieza nueva contra toda la memoria antes de quedarse con las C más recientes de cada
  casillero: O(t) por pieza nueva (3.8 ms con 512 piezas de contexto, 14.6 ms con 32 mil, en CPU). En una A100 es plano,
  ~41 ms por pieza hasta 64 mil de contexto (lo fijan los lanzamientos), y 2.8 veces más lento que el Transformer++. El
  diseño para O(1) está en [docs/ESTABILIDAD_Y_BANCO.md](docs/ESTABILIDAD_Y_BANCO.md), sección 2.4.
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
(`python pruebas/test_asrn_v89.py`), el experimento de citas (`experimentos/experimento_cita_v87.py`), la verificación
en GPU (`pruebas/verificar_gpu_v89.py`) y los cuadernos de Colab. Lo que no se ha medido está marcado como sin probar.
Si encuentras algo que no se cumple, abre un *issue* en GitHub.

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
