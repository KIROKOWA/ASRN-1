# ASRN v89: análisis, kernel, protecciones y banco de pruebas

Revisión completa hecha desde cero en octubre de 2026: se analizó el código de `asrn_v89.py` pieza por pieza, se
buscaron con mediciones (no con suposiciones) los modos de falla numérica, se implementaron las protecciones en
[`asrn_estable.py`](../asrn_estable.py) y se volvió a medir todo con un banco de pruebas nuevo
([`experimentos/banco_asrn.py`](../experimentos/banco_asrn.py)). Todo lo medido aquí es nuevo; las pocas veces que
se cita una medición anterior del proyecto en GPU (para dimensionar una propuesta de kernel) se dice explícitamente.

**Dónde se midió.** Una máquina de 4 núcleos de CPU, sin GPU, con PyTorch 2.14.1 y Triton 3.8. Los kernels Triton se
ejecutaron con el intérprete de Triton (`TRITON_INTERPRET=1`): comprueba que las cuentas son correctas, no su velocidad.
Por eso:

- **Lo que no depende del hardware se midió exacto:** FLOPs (contador de PyTorch), bytes que se guardan para la vuelta
  (ganchos de autograd), errores numéricos, causalidad, y calidad de aprendizaje (mismos datos, mismos pasos).
- **Las latencias son de CPU.** Sirven para ver cómo crece el costo con el largo (el exponente), no para comparar con
  los kernels de GPU de cada modelo. Las propuestas de kernel de la sección 2 son estimaciones a partir del código, a
  confirmar en una GPU con el mismo script.
- **La calidad es a escala chica** (modelos de ~0.7 millones de parámetros, 400 pasos): compara arquitecturas con el
  mismo presupuesto chico, no predice un modelo grande.

## Resumen

| | Resultado |
|---|---|
| Pruebas | Las 62 pruebas de v89 pasan antes y después de los cambios; 14 pruebas nuevas para la capa estable, todas pasan |
| Fuga causal | **Encontrada y cerrada.** La máscara de v89 es un puntaje de −10⁹, no −∞: si todos los puntajes válidos quedan debajo (núcleo de tiempo enorme), la masa del softmax va a llaves no válidas, que incluyen la propia pregunta (copia la pieza *siguiente*) y piezas posteriores. Medido en PyTorch y en el kernel Triton con γ = 10⁹: el futuro cambia el pasado (diferencia de 0.016 a 0.075). Con la máscara exacta: 0 |
| Reloj en 32 bits | **Se degrada desde ~1 millón de piezas.** La diferencia B_t − B_s entre piezas vecinas pierde 2% a 1 M, 10% a 4 M, y desde 16 M el reloj se detiene en 16–61% de los pasos. La capa entera cambia 0.03% si el reloj está corrido 10⁶, 0.5% a 1.6·10⁷ y 11% a 10⁹. Con el reloj en 64 bits: ≤ 8·10⁻⁸ en todos los casos |
| Reloj con bf16 | v89 calcula w·ĥ del reloj en 16 bits: β con 3 cifras y un **sesgo sistemático** que se suma en B (4.1 unidades de error tras 4 096 piezas, crece lineal). En 32 bits: 0 |
| Gradientes y largo | **No crecen con el largo** (medido de 256 a 65 536 piezas, dos distribuciones de texto): la hipótesis de que el gradiente del reloj (cuya adjunta es una suma acumulada hacia atrás) explota con el largo es falsa en este modelo |
| Costo por pieza | Constante en ASRN (5.1 MFLOP por capa con d = 512; 5.9 MFLOP el modelo de 0.7 M); el Transformer crece lineal (4.3 → 13.2 MFLOP de 256 a 4 096 piezas en el modelo chico) |
| Memoria guardada | ASRN: 43 KB por pieza y capa en PyTorch, **20 KB con el kernel Triton** (d = 512, fp32), constante con el largo |
| Latencia (CPU) | ASRN crece con exponente 1.14–1.22, el Transformer 1.83; se cruzan entre 2 y 8 mil piezas, y con 32 768 ASRN es 2.6–3.0× más rápido |
| Escritura | **Hoy cuesta O(t) por pieza** (recorre toda la memoria): 3.8 → 14.6 ms por pieza de 512 a 32 768 piezas de contexto. Se puede hacer O(1) (sección 2.4) |
| Calidad | Copia (CPU, 3 semillas): ASRN 99.8% con 4 veces el largo de entrenamiento y 74% con 16; el Transformer cae al azar fuera de su largo; Mamba-2 no la aprendió con este presupuesto. MQAR, WikiText y ablación: en la A100 (`banco_a100.ipynb`) |

## 1. Análisis arquitectónico y matemático

Notación del código: B lote, L largo, d ancho, T = 8 tablas, b = 14 bits, P = T·b = 112, C = 32 candidatos, cf = 16
(confirmación), K = 4 (sufijo), n = 4 (grupos de 1 a 4 piezas). La capa calcula

```math
h'_t = h_t + g_t \cdot W_o\, c_t, \qquad c_t = \frac{1}{\max(1, n_t)} \sum_{\tau} \sum_{s \in \mathcal{N}_\tau(t)} a_\tau(t,s)\, W_v E_{s+1}
```

### 1.1 El hash aprendido (8 tablas) y la función de puntuar y elegir

**Qué hace.** Dos redes chicas dan φ_t ∈ ℝ¹¹² (4 tablas ven la pieza sola, 4 la pieza y la anterior); el casillero de la
tabla τ son los signos de sus 14 números. Cada pieza compara con a lo sumo C = 32 compañeros de casillero anteriores
por tabla (los más recientes), con el puntaje

```math
s_\tau(t,s) = \frac{\langle \varphi_t, \varphi_s \rangle}{\sqrt{112}} + \frac{\langle W_q \hat h_t, W_k \hat h_s\rangle}{4}
+ w^{\text{suf}}_{\ell(t,s)} + \log\alpha_s - \frac{\gamma_\tau}{C}(B_t - B_s)
```

y un softmax **por tabla**; las salidas de las tablas con candidatos se **promedian**.

**Lo que aporta.**
- Trabajo fijo por pieza: 8 × 32 candidatos = 256 comparaciones como máximo, sin importar el largo. Es la misma idea que
  la atención LSH de Reformer (ordenar por casillero, atender dentro del bloque y el anterior), con tres diferencias: el
  hash se aprende, la búsqueda es causal y por recencia, y el puntaje suma evidencia exacta (sufijo) y tiempo.
- El sufijo exacto (hasta 4 piezas iguales hacia atrás) es lo que permite copiar sin error: es una señal discreta que
  una similitud de vectores no da.
- La recursión a la pieza siguiente (se copia W_v E_{s+1}) convierte la búsqueda en un mecanismo de inducción explícito.

**Cuellos de botella y riesgos.**
1. **El casillero no tiene gradiente.** Los signos de φ no son derivables; el hash aprende solo de forma indirecta: el
   gradiente del puntaje acerca φ_t y φ_s de los pares útiles que *ya* comparten casillero, y eso tiende a alinear sus
   signos. Un par útil que nunca cae junto no recibe señal. Con bf16, un φ cerca de 0 cambia de signo por redondeo (el
   documento de rendimiento ya lo vio en el hash de contexto).
2. **Recencia truncada.** En un casillero frecuente (una pieza común) solo se ven las 32 apariciones más recientes: el
   alcance largo de lo frecuente depende de las tablas de contexto (pares de piezas, casilleros más raros).
3. **Las tablas comparten el puntaje.** El producto ⟨φ_t, φ_s⟩ usa los 112 números, no los 14 de la tabla: las tablas solo
   difieren en *qué candidatos* ven y en su γ_τ.
4. **Promedio uniforme entre tablas.** Una tabla con candidatos malos pesa lo mismo que una con un candidato exacto; la
   puerta corrige solo globalmente (con `mejor` y `pico`). Reformer combina sus rondas pesándolas por su normalizador
   (logsumexp), que equivale a un solo softmax sobre la unión de candidatos. Es una mejora candidata barata (el kernel ya
   calcula el máximo y la suma de cada fila), pero **cambia el modelo** y hay que medirla.
5. **El softmax por tabla ya es estable** (resta el máximo, en 32 bits). Su defecto real era la máscara finita: −10⁹ no
   es −∞ (sección 3).
6. **Cuentas:** por pieza y tabla, 2C·(P + cf) = 8 192 multiplicaciones para los puntajes y 2C·d para la salida; la
   ventana de 2C llaves solo tiene C válidas por pregunta (banda), así que la mitad de esas cuentas se descartan. No
   importa: la capa está limitada por memoria, no por cuentas (sección 2).

### 1.2 El reloj propio y el estado normalizado de h

**Qué hace.** Desde el estado normalizado ĥ_t = LN(h_t):

```math
\beta_t = \mathrm{softplus}(w_\beta \cdot \hat h_t + b_\beta) \ge 0, \qquad
\alpha_t = 2\sigma(w_\alpha \cdot \hat h_t) \in (0,2), \qquad B_t = \sum_{u \le t} \beta_u
```

El núcleo de memoria es α_s e^{−κ(B_t − B_s)}: un decaimiento exponencial medido en **tiempo propio**, que cada pieza
avanza lo que la red decida (β ≈ 0 dentro de una cita: nada se olvida; β grande en un cambio de tema).

**Lo que aporta.**
- Decaimiento que depende del contenido (como el Δ de Mamba), pero aplicado a una búsqueda dispersa y a las
  intensidades de Hawkes.
- Como el núcleo es exponencial, en el puntaje el tiempo entra **lineal** en B: el término se separa en (llave) −
  (pregunta) y la vuelta no necesita guardar un tensor C × 2C. Es una decisión muy buena para la memoria.
- Todo arranca neutro (β = 1, α = 1, γ = 0): con pesos de v85, v89 calcula lo mismo.

**Cuellos de botella y riesgos (medidos).**
1. **B es una suma acumulada en 32 bits.** Un número de 32 bits tiene 24 bits de mantisa: a B = 2²⁰ el paso mínimo es
   0.06, a 2²⁴ es 1. Medido sobre β = softplus(N(0,1)) (media 0.81):

   | Largo | Error de B_t − B_{t−1} (acumulador de 32 bits) | Reloj detenido | Error con salida redondeada (CPU) |
   |---|---|---|---|
   | 2¹⁶ | 0.13% | 0% | 0.16% |
   | 2²⁰ (1 M) | 2.0% | 0.01% | 2.5% |
   | 2²² (4 M) | 8.1% | 0.9% | 10% |
   | 2²⁴ (16 M) | 44% | 16% | 64% |
   | 2²⁶ (67 M) | 100% | 61% | 100% |

   El acumulador de 32 bits es el caso de la escritura paso a paso (`c['B'][:, t] = c['B'][:, t-1] + β`); `cumsum` en GPU
   queda entre las dos columnas.
2. **Cancelación en el puntaje.** v89 calcula (log α_k + tasa·B_k) − tasa·B_q: dos números grandes que se restan después
   de sumarles el puntaje. Medido sobre la capa entera, desplazando el reloj (solo importan diferencias, así que la
   salida no debería cambiar): 4·10⁻⁵ a 10⁵, 2.8·10⁻⁴ a 10⁶, 4.7·10⁻³ a 1.6·10⁷, 2·10⁻² a 6.4·10⁷ y 0.11 a 10⁹.
3. **β no tiene techo.** Con pesos rotos, B pasa de 3.4·10³⁸ en pocas piezas, y el núcleo da ∞ − ∞ = NaN (prueba
   `test_beta_enorme_no_rompe_la_capa`).
4. **Precisión de w·ĥ.** Para ahorrar una lectura de ĥ, v89 calcula el reloj en la misma multiplicación que Qc y Kc, en
   16 bits con autocast. En fp16 eso puede desbordar (d sumandos > 65 504 ⇒ β = ∞); en bf16 β tiene 3 cifras y un sesgo
   sistemático (el redondeo de b_β es siempre el mismo) que B acumula: medido, 4.1 unidades de error tras 4 096
   piezas, lineal en el largo.
5. **El estado normalizado en sí es seguro:** LayerNorm corre en 32 bits también con autocast y su ε = 10⁻⁵ evita dividir
   por cero; h tendría que pasar de ~10¹⁹ para desbordar el cuadrado. No hizo falta protegerlo.
6. **Hipótesis descartada con datos:** la adjunta de una suma acumulada es otra suma acumulada hacia atrás
   (∂L/∂β_u = Σ_{t≥u} ∂L/∂B_t), así que se esperaba que el gradiente del reloj creciera con el largo. Medido con el mismo
   número de piezas por paso, de 256 a 65 536 piezas, con texto tipo Zipf y con vocabulario uniforme: la norma del
   gradiente del reloj queda plana en cada distribución (1.7·10⁻⁵ con Zipf, 0.7·10⁻⁵ con vocabulario uniforme) y la de γ
   entre 2 y 6·10⁻⁷, ≈ 0.0% de la norma total. Tampoco se desplazan con el
   largo las señales de la puerta (`mejor` entre −1.8 y −0.6). No se agregó ninguna protección para esto.

### 1.3 El escaneo asociativo O(N), los vistos y Hawkes

**Qué hace.** Tres recurrencias lineales S_i = a_i S_{i−1} + b_i con a_i ∈ [0, 1]:

- **Vistos** v_n(t): si el grupo de n piezas que termina en t ya salió antes. Se obtiene ordenando las claves de los
  grupos (orden estable): la aparición anterior queda justo antes.
- **Hawkes** λ_n(t) = Σ α_s e^{−κ_n(B_t − B_s)} sobre las apariciones anteriores del mismo grupo: un escaneo segmentado en
  ese mismo orden, con a_i = e^{−κ ΔB} si sigue el mismo grupo y 0 si empieza otro.
- **Racha** ℓ_t = v_4(t)(e^{−κ_r β_t} ℓ_{t−1} + 1): cuánto lleva la cita en curso. La puerta la lee con una función lineal
  por tramos no monótona, que aprende a cortar las citas demasiado largas.

Las funciones x ↦ a x + b se componen como (a₁, b₁)∘(a₂, b₂) = (a₁a₂, a₂b₁ + b₂), que es asociativa: el escaneo par-impar
hace trabajo O(N) con profundidad O(log N); el kernel Triton hace bloques de 1 024 con `tl.associative_scan` y un
acarreo entre bloques.

**Lo que aporta.** Rompe el aliasing de las señales binarias (una cita de 5 piezas y una de 50 se ven iguales con solo
`vistos` y el sufijo ≤ 4): la puerta sabe *cuánto* y *cuán recientemente* se repitió algo, y cuánto lleva la cita.

**Estabilidad (buena por diseño).** Con a ∈ [0, 1] solo hay productos que se achican y sumas; un a que se va a 0 por
debajo del mínimo de 32 bits solo reinicia la recurrencia, que es lo correcto. λ ≤ 2 × (número de apariciones) y entra a
la puerta como log(1 + λ); la racha entra por una función constante pasado su último nodo. Las claves de los grupos son
sumas en 64 bits con coeficientes al azar: dos grupos distintos con la misma clave tienen probabilidad ~10⁻¹⁶ por par
(un falso "visto" cada ~10¹⁶ pares de posiciones; despreciable).

**Cuellos de botella.**
1. **El orden de los grupos se repite en cada capa.** Depende solo de las piezas (y de `c_vistos`, que sale de la misma
   semilla en todas las capas), pero cada capa ASRN hace sus 4 ordenamientos estables de claves de 64 bits.
2. **El kernel del escaneo usa un programa por fila.** Con lote 1 son 4 filas de Hawkes y 1 de racha: 5 programas, que
   ocupan 5 de los 108 multiprocesadores de una A100 y recorren el largo en serie, de 1 024 en 1 024.
3. **Alrededor del escaneo hay muchas operaciones chicas** (reunir por `orden`, exp, relleno, devolver al orden del
   texto), cada una con su viaje a la memoria.
4. **La escritura no aprovecha nada de esto:** `_repeticion_paso` compara la clave nueva con *todas* las anteriores y
   `_atender` puntúa contra *toda* la memoria antes de quedarse con las 32 más recientes de cada casillero: O(t) por pieza.

## 2. El kernel propio: análisis de hardware y propuestas

### 2.1 Dónde se van los bytes

La capa está limitada por memoria: hace del orden de 10 cuentas por byte, y una A100 necesita ~100 para que las
cuentas sean el límite. Lo que hay que bajar son bytes. Conteo a partir del código de los kernels (por pieza, por capa,
d = 512, bf16; cada posición es pregunta una vez y llave dos veces en cada una de las 8 tablas):

| Parte | Ida | Vuelta | Qué lo causa |
|---|---|---|---|
| Lecturas de llaves (φ, Kc, V, sufijo, reloj) | ~2.6 KB × 8 tablas | lo mismo, más ∂salida | cada llave se lee en **dos** ventanas (bloque actual y siguiente) |
| Salida por tabla `OUT` (B·T, L, d) y su suma | 8 KB escritos + 8 KB leídos + 1 KB | — | cada tabla escribe su vector entero y se suman después |
| Gradientes de llaves en dos lugares `(2, B·T, L, ·)` y su suma | — | ~20 KB escritos + ~23 KB leídos | sin atómicas, cada llave escribe en el lugar de cada ventana |
| **Total de los kernels** | **≈ 41 KB** | **≈ 81 KB** | ≈ 122 KB por pieza y capa |

A 1.55 TB/s, 122 KB son ~80 ns por pieza, del orden de lo que midió el proyecto antes en una A100 para estos kernels
(2–3 ms por capa con 32 mil piezas, [RENDIMIENTO.md](RENDIMIENTO.md), sección 5g): **los kernels ya están cerca del
ancho de banda**, y lo que queda se gana bajando bytes, no reordenando cuentas. Según esa misma medición, con textos de
1–32 mil piezas pesa más lo que rodea a los kernels (hash, ordenar, piezas anteriores, conversiones) que los kernels.

**SRAM y registros.** Un programa de la ida tiene vivos φ de 32 preguntas y 64 llaves (8 + 16 KB en bf16), los puntajes
y sus máscaras (varios tiles de 32 × 64 en 32 bits, ~8 KB cada uno) y un bloque de V: ~60 KB por programa. Con 4 warps
son ~120 registros de 32 bits por hilo: cabe justo en la ida; en la vuelta (con ∂p, ∂s y la atención vivos a la vez) es
muy probable que derrame a memoria local. Hoy `num_warps`, `num_stages` y `BD = 64` están fijos.

### 2.2 Propuestas, en orden de beneficio esperado

| # | Propuesta | Qué ahorra (estimado del código) | ¿Cambia el modelo? |
|---|---|---|---|
| 1 | **Ventana deslizante persistente:** un programa recorre varios bloques seguidos de su tabla y guarda en registros el bloque actual, que es el "anterior" del siguiente. Cada llave se lee una vez, y en la vuelta su gradiente se acumula en registros y se escribe una vez | −34% de bytes de los kernels (~41 de 122 KB por pieza); elimina la mitad de los espacios `(2, B·T, L, ·)`: con 262 mil piezas y d = 512, ~2 GB menos (el proyecto midió antes 12 GB sin atómicas contra 7 GB con atómicas) | No: mismas cuentas, determinista |
| 2 | **Compartir el orden de los grupos entre capas:** calcular una vez por paso las claves, `orden` y `vistos` (dependen solo de las piezas) y pasarlos a cada capa | (capas ASRN − 1) × 4 ordenamientos estables de claves de 64 bits (~1 KB por pieza entre los 4) y sus lanzamientos | No: mismos números |
| 3 | **Ordenar por casillero con 14 bits e índices de 32 bits:** `argsort` estable de PyTorch ordena claves de 32 bits con valores de 64 (≈ 4 pasadas × 12 B × 2); un radix de 2 pasadas de 7 bits con índices `int32` (CUB con `end_bit = 14`, o Triton) mueve ~3× menos. Con filas de ≥ 64 mil piezas, un conteo con 2¹⁴ casilleros en SRAM (64 KB) lo hace en una pasada | ~3× menos bytes en los 8 ordenamientos por capa; el tiempo pasa a ser O(N) con constante chica (la "N log N" del README es la de un ordenamiento por comparación; en GPU es radix) | No |
| 4 | **Escaneo con rejilla (filas × bloques) y fusionado:** fase 1 escanea cada bloque en paralelo, fase 2 escanea los acarreos (o look-back desacoplado), fase 3 corrige; y el mismo kernel lee `orden`, B y log α, calcula a y b, y escribe λ ya en el orden del texto | Ocupación con lote 1: de 5 programas a 5·L/1 024; ~10 operaciones y sus viajes a memoria menos por capa | No |
| 5 | **Registro empaquetado por posición:** B alta, B baja, log α, las 4 piezas anteriores y el casillero en 32 bytes contiguos | De ~4 sectores de 32 B a 1 por cada llave reunida (~3 KB por pieza) | No |
| 6 | **Autotune** de `num_warps` ∈ {4, 8}, `num_stages` ∈ {1, 2, 3}, `BD` ∈ {32, 64, 128}, con la vuelta en 8 warps | Evita derrames de registros en la vuelta | No |
| 7 | **Mezcla de tablas por logsumexp** (sección 1.1): el kernel ya tiene máximo y suma por fila; guardar LSE por (tabla, posición) y pesar las tablas por e^{LSE} | +4 B por pieza y tabla | **Sí**: hay que reentrenar y medir |
| 8 | **Escritura O(1) por pieza** (sección 2.4) | De O(t) a O(T·C) por pieza | No |

Descartado por datos propios del proyecto: que cada tabla copie solo d/T números (`partir_valores`) dio +2% al
entrenar con 1–32 mil piezas, porque la salida por tabla no era el cuello de botella con esos largos.

### 2.3 Lo que sí se implementó en el kernel en esta revisión

El modo `ESTABLE` (parámetro `tl.constexpr` de los dos kernels; apagado, el kernel compilado es el de siempre):

- El reloj llega en dos partes de 32 bits (alta y baja de un reloj de 64 bits). El término de tiempo usa
  `dt = (B_k − B_q)_alta + (B_k − B_q)_baja` **antes** de multiplicar por la tasa: entre piezas cercanas la resta de la
  parte alta es exacta (lema de Sterbenz) y la baja corrige el redondeo. Cuesta 4 bytes más leídos por pregunta y llave.
- Máscara exacta: el máximo del softmax se toma solo entre las llaves válidas y las no válidas pesan 0.

Comprobado con el intérprete de Triton: en modo `ESTABLE` el kernel da lo mismo que la versión de PyTorch de la capa
estable (ida y vuelta, fp32 y bf16), no tiene la fuga, y su salida no cambia (≤ 8·10⁻⁸) con el reloj desplazado hasta
10⁹. Sin `ESTABLE`, la prueba de siempre (`test_casilleros_triton_igual_que_pytorch`) sigue pasando.

### 2.4 Escritura en O(1) por pieza

Medido (modelo d = 128, CPU): 3.8 ms por pieza con 512 piezas de contexto, 5.1 con 2 048, 8.9 con 8 192 y 14.6 con
32 768; el costo marginal es ~0.23 µs por pieza de contexto, así que con un millón de piezas detrás serían ~0.23 s por
pieza nueva. La búsqueda solo usa las C más recientes de cada casillero, así que no hace falta mirar toda la memoria:

- **Por tabla, un anillo por casillero** con las posiciones de sus últimas C apariciones: T × 2¹⁴ × C enteros de 32
  bits = 16 MB por capa. Una pieza nueva lee sus 8 anillos (256 posiciones), reúne φ, Kc, V y el reloj de esas
  posiciones y actualiza los anillos: O(T·C·(P + d)), constante.
- **Por grupo de 1 a 4 piezas, una tabla hash** clave → (λ, B y α de su última aparición). Hawkes se actualiza en O(1):
  λ_nuevo = e^{−κ(B_t − B_último)}(λ_último + α_último).

Con eso, la memoria sigue siendo O(t) (como un caché de llaves), pero el tiempo por pieza queda constante como en
Mamba-2 y RWKV-7. Las posiciones que ya no están en ningún anillo no se vuelven a leer, así que se podrían descartar:
la memoria quedaría acotada por T·2¹⁴·C posiciones.

## 3. Protecciones de estabilidad

Cada protección responde a una falla medida. Las del **grupo A** no cambian nada en el régimen normal (la capa estable
da los mismos números que v89 salvo el redondeo: 1.3·10⁻⁷ en los logits) y están encendidas por omisión. Las del
**grupo B** cambian la función: apagadas por omisión (los modelos guardados dan lo mismo) y pensadas para entrenar desde
cero con textos largos.

| Protección | Grupo | Falla que evita (medida) | Costo |
|---|---|---|---|
| `mascara_exacta` | A | Fuga causal cuando los puntajes válidos bajan de −10⁹ (PyTorch, kernel y escritura) | Ninguno: en el régimen normal, los mismos bits |
| `reloj_64` | A | Precisión del reloj desde ~1 M de piezas; cancelación en el puntaje; reloj detenido desde 16 M; w·ĥ del reloj en 16 bits | 8 bytes por pieza para B (en vez de 4); +4 B leídos en el kernel; 2 columnas de un producto en 32 bits |
| `beta_max = 10⁴` | A | B infinito con pesos rotos (NaN en toda la capa) | Nada (tope muy por encima de lo normal) |
| `log_alfa_min = −30` | A | log α → −∞ (otra forma de bajar de −10⁹) | Nada |
| `mejor_max = 10⁴` | A | Un −10⁹ entrando a la puerta por la señal `mejor` | Nada |
| `tope_puerta` (10) | B | Puerta saturada (gradiente casi nulo) por señales fuera de lo visto | Cambia la puerta: logit → c·tanh(logit/c) |
| `kappa_min` (1/(4·L_entr)) | B | Con κ → 0, λ crece con el largo del texto: la puerta ve en inferencia valores que nunca vio | Cambia Hawkes: memoria máxima acotada |
| `RecorteDinamico` | entrenamiento | Con un solo recorte global, un pico en pocos números (reloj, γ) achica en ese paso el gradiente de todo el modelo | Una norma por grupo y paso; sin sincronizar con la GPU |

**Lo que no hizo falta.** Estabilizar el softmax por tabla (ya resta el máximo en 32 bits), proteger LayerNorm (32 bits
con ε), ni recortar el gradiente del reloj por el largo (se midió que no crece). No se agregó ningún `nan_to_num`
dentro de la capa: esconder un NaN impide que `entrenar()` salte el paso, que es lo correcto cuando algo se rompe.

**Recorte dinámico por grupos.** Para cada grupo (reloj y tasas; puerta; resto) se lleva una media móvil exponencial de la
norma y de su cuadrado; el umbral es min(tope, μ + z·σ) después de un calentamiento, y si la norma lo pasa, solo ese
grupo se escala. La media se actualiza con la norma ya recortada (un pico no sube el umbral siguiente) y no se
actualiza con NaN. Probado: con un pico de 10⁴ en el reloj, el reloj se recorta al umbral y los demás grupos quedan
intactos bit a bit.

## 4. Código

La capa está en [`asrn_estable.py`](../asrn_estable.py): `CapaASRNEstable` hereda de `CapaASRN` (mismos parámetros y
mismos nombres: los archivos guardados cargan tal cual) y reescribe la ida con la forma de cada tensor. Resumen del
recorrido:

```python
def forward(self, E, h, piezas=None):
    # E (B, L, d) vectores de pieza · h (B, L, d) estado · piezas (B, L) enteros
    sig = firmas_de_piezas(piezas)                    # (B, L)      firma exacta de cada pieza
    Qc, Kc, beta, log_alfa = self._contexto(h)        # (B, L, cf) ×2 · (B, L) beta en 64 bits · (B, L) log alfa
    Bt = beta.cumsum(1)                               # (B, L)      reloj acumulado, en 64 bits
    acc = self._acumular(E, Qc, Kc, Bt, log_alfa, sig)
    #   phi (B, L, 112) -> casilleros (B·T, L) -> orden (B·T, L) -> ventanas (W, C, 2C) puntajes
    #   -> softmax con máscara exacta -> (W, C, d) -> de vuelta al texto y sumado: salida (B, L, d)
    #   + señales de la puerta (B, L, 1): tablas con candidatos, mejor, pico, tablas de contexto
    acc.update(self._repeticion(sig, beta, Bt, log_alfa))
    #   vistos (B, L, 4) · hawkes (B, L, 4) · racha (B, L)
    return self._combinar(acc, h)                     # (B, L, d)   h + puerta · W_o c
```

**El reloj propio, con sus protecciones** (`_contexto`):

```python
hh32 = self.ln_ctx(h)                                 # (B, L, d) estado normalizado, en 32 bits
hh = _a_autocast(hh32)                                # en 16 bits si hay autocast
if p.reloj_64 and hh.dtype != hh32.dtype:             # con autocast: Qc, Kc en 16 bits; el reloj en 32
    y = F.linear(hh, torch.cat([self.cq.weight, self.ck.weight]))                     # (B, L, 2cf)
    with torch.autocast(device_type=h.device.type, enabled=False):
        u = F.linear(hh32.float(), self.w_reloj.float(), self.b_reloj.float())        # (B, L, 2)
else:                                                 # sin autocast: una multiplicación, como v89
    y = F.linear(hh, torch.cat([self.cq.weight, self.ck.weight, self.w_reloj]), F.pad(self.b_reloj, (2 * cf, 0)))
    u = y[..., 2 * cf:].float()
beta = F.softplus(u[..., 0]).clamp(max=p.beta_max)                     # (B, L) >= 0 y acotado
log_alfa = (F.logsigmoid(u[..., 1]) + math.log(2)).clamp(min=p.log_alfa_min)
beta = beta.double()                                  # reloj_64: B_t = cumsum(beta) se acumula en 64 bits
```

El término de tiempo resta en 64 bits antes de multiplicar (`_TiempoRelativo`, que para la vuelta guarda solo sus
entradas, igual que v89), y el softmax usa la máscara exacta:

```python
def _softmax_valido(sc, valido, exacta):              # sc, valido (W, C, 2C)
    hay = valido.any(-1, keepdim=True)                # (W, C, 1)
    maximo = sc.detach().masked_fill(~valido, float('-inf')).amax(-1, keepdim=True)
    ref = torch.where(hay, maximo, torch.zeros_like(maximo))
    att = torch.softmax((sc - ref).masked_fill(~valido, prohibido), dim=-1) * hay
    # la mejor válida queda en 0 exacto; una no válida (-1e9) nunca gana. En el régimen normal, los mismos bits:
    # el softmax ya restaba ese mismo máximo por dentro
```

**La puerta, con sus protecciones** (`_combinar`):

```python
salida = acc['salida'] / acc['peso_total'].clamp(min=1)                 # (B, L, d) promedio de tablas
mejor = torch.where(pt > 0, acc['mejor'], 0).clamp(-p.mejor_max, p.mejor_max)
senales = torch.cat([pt / T, mejor, acc['pico'] / pt.clamp(min=1), acc['peso_ctx'] / Tc], -1)   # (B, L, 4)
with torch.autocast(device_type=h.device.type, enabled=False):          # todo el logit en 32 bits
    logit = F.linear(h, self.g.weight.to(h.dtype), self.g.bias.to(h.dtype))                      # (B, L, 1)
logit = logit + self.g_conf(senales) + (acc['vistos'] * self.w_vistos).sum(-1, keepdim=True)
logit = logit + (torch.log1p(acc['hawkes']) * self.u_hawkes).sum(-1, keepdim=True)              # acotado: log1p
logit = logit + self._respuesta_racha(acc['racha']).unsqueeze(-1)       # constante pasado el último nodo
if p.tope_puerta is not None:                                           # grupo B
    logit = p.tope_puerta * torch.tanh(logit / p.tope_puerta)
return h + torch.sigmoid(logit) * self.drop(self.o(salida))
```

**En el kernel** (`asrn_v89._cas_puntajes` y `_cas_softmax`, modo `ESTABLE`):

```python
if ESTABLE:   # reloj en dos partes: la resta antes de multiplicar
    dt = (bk[None, :] - bq[:, None]) + (bk_bajo[None, :] - bq_bajo[:, None])
    sc = sc + peso + lak[None, :] + tasa * dt
...
if ESTABLE:   # máximo entre las válidas; las no válidas pesan 0 exacto
    m = tl.where(hay, tl.max(tl.where(valido, sc, float('-inf')), 1), 0.0)
    e = tl.where(valido, tl.exp(sc - m[:, None]), 0.0)
    att = e / tl.where(hay, tl.sum(e, 1), 1.0)[:, None]
```

**Uso:**

```python
import asrn_v89 as asrn, asrn_estable as estable
modelo = estable.convertir(asrn.crear_modelo(V=32000, d=512, n_capas=12))      # grupo A; mismos pesos
# para entrenar desde cero con textos largos: estable.Protecciones.textos_largos(largo_entrenamiento=4096)
asrn.entrenar(modelo, datos, recorte=estable.RecorteDinamico(modelo, tope=1.0, z=3.0))
```

Pruebas: [`pruebas/test_asrn_estable.py`](../pruebas/test_asrn_estable.py) (14): bit a bit igual a v89 sin
protecciones; igual salvo el redondeo con el grupo A; cada falla de la sección 3 reproducida en v89 y ausente en la
estable; el kernel en modo `ESTABLE` contra PyTorch con el intérprete de Triton; escritura paso a paso; guardar y cargar;
y el recorte dinámico (grupos, umbral, NaN, dentro de `entrenar()`).

## 5. Banco de pruebas

### 5.1 Protocolo

Todo con [`experimentos/banco_asrn.py`](../experimentos/banco_asrn.py) (los modelos en
[`banco_modelos.py`](../experimentos/banco_modelos.py)); cada número de esta sección está en
[`resultados/banco_cpu/resultados.json`](../resultados/banco_cpu/resultados.json) y las tablas salen de él con
`python experimentos/banco_asrn.py resumir`.

- **Modelos, mismo ancho (d = 128) y casi los mismos parámetros (0.63–0.74 M):** ASRN (receta: 4 bloques locales y una
  capa ASRN cada dos), Transformer (GPT con RoPE y `scaled_dot_product_attention`), Mamba-2 y RWKV-7 (las
  reimplementaciones de `rivales_lineales.py`; en CPU, Mamba-2 con el algoritmo SSD por bloques y RWKV-7 paso a paso).
  Vocabulario atado a la salida en todos.
- **Mismo entrenamiento:** AdamW (decaimiento 0.1, betas 0.9/0.95), calentamiento 2% y coseno hasta lr/10, recorte en 1,
  lotes de 16 × 256 piezas, **los mismos lotes** para todos los modelos en cada semilla. Para cada modelo y tarea, la
  mejor de dos tasas (10⁻³ y 3·10⁻³) con la semilla 0, y esa tasa con las semillas 1 y 2: se informa media ± desviación.
- **Tareas:**
  - *Copia:* textos de 256 piezas (vocabulario 128) cuya segunda mitad repite la primera; la pérdida cuenta solo la
    mitad copiable. Exactitud con 256, 1 024 y 4 096 piezas (copiar desde 128, 512 y 2 048 atrás). 400 pasos.
  - *MQAR* (recuerdo asociativo con muchas preguntas, de Zoology): L/16 pares llave → valor y después preguntas
    "llave valor" con llaves al azar de esos pares; cuenta solo el valor de cada pregunta. Exactitud con 256, 512 y
    1 024 piezas (16, 32 y 64 pares). 600 pasos.
  - *Texto:* bytes de la documentación de Vim (9.8 MB de prosa técnica en inglés; 95% para entrenar, 5% para validar).
    Bits por byte con 256 y 1 024 piezas, y en *Opticks* de Newton (otro texto, que no se usa para entrenar). 400 pasos.
- **Costo:** FLOPs de ida y vuelta (`FlopCounterMode`) y bytes guardados para la vuelta (`saved_tensors_hooks`, sin contar
  pesos), por pieza, con una capa de d = 512 y lote 1. `FlopCounterMode` no cuenta la atención SDPA de CPU: al
  Transformer se le suman 6·L·d FLOPs por pieza (ida y vuelta de la atención causal).

### 5.2 Costo por capa (exacto, independiente del hardware)

| Capa (d = 512) | MFLOP/pieza L=1024 | MFLOP/pieza L=4096 | MFLOP/pieza L=16384 | KB guardados/pieza |
|---|---|---|---|---|
| ASRN (v89) | 5.19 | 5.14 | 5.13 | 43.8 |
| ASRN (estable) | 5.19 | 5.14 | 5.13 | 43.9 |
| Transformer | 9.44 | 18.87 | 56.62 | 12.0 |
| Mamba-2 | 22.12 | 22.10 | 22.09 | 93.8 |
| RWKV-7 | 8.26 | — | — | 183.3 |
| ASRN (v89) + kernel | (igual) | (igual) | (igual) | 20.1 |
| ASRN (estable) + kernel | (igual) | (igual) | (igual) | 20.2 |

- **ASRN cuesta lo mismo por pieza con cualquier largo** (5.1 MFLOP); la atención crece lineal con el largo y con 16 mil
  piezas cuesta 11 veces más. Con d = 512, la capa ASRN cuesta menos FLOPs que una capa de atención incluso a largo
  cero (sus proyecciones son 2d² contra 4d²).
- **Memoria:** el kernel Triton de ASRN guarda 20 KB por pieza (solo sus entradas), contra 43 KB de la versión de
  PyTorch; las protecciones no agregan nada medible. La atención con SDPA guarda 12 KB (q, k, v, salida y logsumexp).
  Los números de Mamba-2 y RWKV-7 son de sus implementaciones de referencia en PyTorch (RWKV-7 paso a paso guarda el
  estado de cada paso) y **no** representan a sus kernels de GPU, que guardan sus entradas más un estado por bloque de
  64 piezas.

### 5.3 Latencia de una capa (CPU, 4 núcleos)

| Capa (d = 256) | L=512 | L=2048 | L=8192 | L=32768 | exponente |
|---|---|---|---|---|---|
| ASRN (v89) | 22.7 | 63.7 | 317.6 | 1853.8 | 1.22 |
| ASRN (estable) | 26.9 | 67.5 | 297.7 | 1608.8 | 1.14 |
| Transformer | 5.3 | 29.6 | 331.5 | 4796.0 | 1.83 |
| Mamba-2 | 18.2 | 83.6 | 417.7 | 9847.8 | 1.72 |
| RWKV-7 | 310.8 | 1896.0 | — | — | nan |

- ASRN crece casi lineal (exponente 1.14–1.22: el costo por pieza sube algo por los ordenamientos y la caché); la
  atención crece con exponente 1.83. **Se cruzan entre 2 y 8 mil piezas; con 32 768 ASRN es 2.6–3.0 veces más
  rápido.** La capa estable cuesta lo mismo que v89 (las diferencias, de ±13%, son ruido de la medición en CPU).
- Las latencias de Mamba-2 y RWKV-7 en CPU no sirven para compararlos: RWKV-7 va paso a paso en Python, y la vuelta de
  la versión SSD por bloques de Mamba-2 escala mal en CPU con 32 mil piezas (su exponente 1.72 es de la implementación,
  no del algoritmo, que es lineal). En GPU usan los kernels de flash-linear-attention.

### 5.4 Escritura

| Contexto | 512 | 2048 | 8192 | 32768 | exponente |
|---|---|---|---|---|---|
| ASRN | 3.83 | 5.09 | 8.93 | 14.55 | 0.33 |

Hoy cada pieza nueva cuesta más cuanto más texto hay detrás (sección 2.4): el exponente 0.33 en este rango esconde un
costo fijo de ~3.5 ms; lo que crece es ~0.23 µs por pieza de contexto, lineal. Mamba-2 y RWKV-7 escriben en tiempo
constante por diseño, y la atención con caché de llaves en tiempo lineal.

### 5.5 Calidad

**Copia** (CPU; 3 semillas con la mejor tasa de cada modelo):

| Modelo | lr | semillas | parámetros | exactitud L=256 | exactitud L=1024 | exactitud L=4096 | s/corrida | piezas/s |
|---|---|---|---|---|---|---|---|---|
| ASRN | 0.003 | 3 | 684,100 | 100.0% ± 0.0 | 99.8% ± 0.1 | 74.3% ± 9.4 | 112 | 14,633 |
| Transformer | 0.001 | 3 | 609,920 | 100.0% ± 0.0 | 0.7% ± 0.0 | 0.8% ± 0.1 | 35 | 46,739 |
| Mamba-2 | 0.001 | 3 | 721,608 | 0.9% ± 0.2 | 0.8% ± 0.0 | 0.8% ± 0.1 | 132 | 12,450 |

- **Solo ASRN copia en textos más largos que los de entrenamiento:** 99.8% con 4 veces el largo y 74% (64–83% según la
  semilla) con 16 veces. El Transformer copia perfecto en el largo de entrenamiento y cae al azar (0.7%) fuera de él:
  sus posiciones (RoPE) no generalizan. Mamba-2 no aprendió la tarea con este presupuesto (400 pasos) con ninguna de las
  dos tasas; RWKV-7 llegó a 5.3% con su única corrida (tasa 10⁻³, semilla 0; la batería se detuvo ahí, porque en CPU
  RWKV-7 corre paso a paso y cada corrida tarda 10 minutos).
- **MQAR** (piloto, una semilla, 600 pasos con 16 pares): ASRN 100% con el largo de entrenamiento y 99.9% con 4 veces
  el largo y el número de pares; el Transformer 7.8%. Es la operación que ASRN trae incorporada ("dónde apareció esta
  pieza y qué vino después"); los rivales tienen que aprenderla, y con este presupuesto chico no les alcanza.
- **Pendiente:** MQAR con 3 semillas, WikiText-103 y la comparación con Mamba-2 y RWKV-7 originales se corren en
  [`experimentos/banco_a100.ipynb`](../experimentos/banco_a100.ipynb), con la escala y los kernels de una A100. Este
  documento se completa con esos resultados.

### 5.6 Ablación

Pendiente de la corrida en A100 (`banco_a100.ipynb`, sección 10): ASRN quitando una pieza a la vez (puerta, señales de
la puerta, reloj, Hawkes y racha, sufijo exacto, confirmación, número de tablas, la capa entera), el grupo B de
protecciones y la propuesta de mezclar las tablas por logsumexp, en copia y MQAR. En CPU la batería se detuvo antes
de llegar a la ablación.

### 5.7 Comparación matemática

Por capa de mezcla (sin la capa densa que la acompaña; el bloque de Mamba-2 no lleva capa densa y por eso trae su
propia expansión), con largo N, ancho d, entrenamiento (ida y vuelta) y FLOPs = 2 × multiplicaciones. T, C, P de ASRN
como arriba; N_s el estado de Mamba-2 (64), D_h el ancho de cabeza de RWKV-7 (64).

| | Transformer (FlashAttention) | Mamba-2 (SSD) | RWKV-7 | ASRN |
|---|---|---|---|---|
| Cuentas por pieza | 6·(4d²) + **6·N·d** | ~6·(6d²) + O(d·N_s) | ~6·(4d²) + O(d·D_h) | 6·(2d² + hash) + 6·T·2C·(P + cf + d) |
| Crece con N | **sí (lineal)** | no | no | no (ordenar es radix: pasadas fijas) |
| Límite en GPU | cuentas (tensor cores) | cuentas y memoria | cuentas y memoria | **memoria** (~10 cuentas por byte) |
| Memoria de activaciones | O(N·d) | O(N·d) + estados por bloque | O(N·d) + estados por bloque | O(N·(d + P + T)) |
| Escritura: tiempo por pieza | O(N·d) | O(d·N_s), constante | O(d·D_h), constante | hoy O(N·(P + T)); con la sección 2.4, O(T·C·(P + d)) |
| Escritura: memoria | caché 2·N·d | estado fijo 2d·N_s | estado fijo d·D_h | O(N·(d + P)), acotable a T·2¹⁴·C posiciones |
| Recuperar algo exacto de muy atrás | sí (si la posición generaliza) | limitado por el tamaño del estado | limitado por el estado | sí, si cae en el mismo casillero entre las C más recientes |

**Dónde se cruzan en tiempo real (estimación para una A100).** La atención está limitada por cuentas: ~7·N·d FLOPs por
pieza (ida y vuelta, causal, con el recálculo de FlashAttention) a ~200 TFLOP/s efectivos. La capa ASRN está limitada
por memoria: con los 122 KB por pieza de sus kernels (sección 2.1) a 1.55 TB/s son ~80 ns, y con lo que los rodea, del
orden de 2–3 veces más. Igualando, con d = 512: **N* ≈ 4 mil piezas contando solo los kernels y 9–13 mil con todo**;
el proyecto midió antes, a nivel de modelo, que ASRN pasa al Transformer desde ~16 mil piezas. Las propuestas 1–4 de la
sección 2.2 bajarían ese cruce, a estimar en GPU.

### 5.8 Conclusión: dónde domina ASRN

Con lo medido hasta ahora (preliminar: falta la corrida en A100):

1. **Recuperación exacta a distancia y más allá del largo de entrenamiento** (copia, MQAR): es donde ASRN domina con
   claridad. Copia con 4 veces el largo de entrenamiento casi sin error y con 16 veces conserva ~74%, mientras el
   Transformer cae al azar fuera de su largo y los modelos de estado fijo no aprendieron la copia con el mismo
   presupuesto. Casos de uso: código, registros, documentos con citas textuales, preguntas sobre un contexto largo
   donde la respuesta está escrita tal cual.
2. **Entrenar con textos largos:** su costo por pieza no crece con el largo (5.1 MFLOP por capa a cualquier largo;
   exponente de tiempo 1.1–1.2 contra 1.8 de la atención). En CPU pasa a la atención entre 2 y 8 mil piezas; en una
   A100 el cruce estimado está entre 4 y 13 mil (sección 5.7), y por encima de eso la ventaja crece lineal con el largo.
3. **Donde no domina:** textos cortos (< 4 mil piezas: FlashAttention es más rápida), escribir con contextos muy largos
   (hoy O(t) por pieza; Mamba-2 y RWKV-7 son O(1); la sección 2.4 da el camino para igualarlos en tiempo, no en memoria)
   y, según las corridas anteriores del proyecto, la perplejidad en texto que se repite poco (RWKV-7 fue mejor en
   WikiText). La corrida en A100 lo vuelve a medir contra las versiones originales.
4. **Para textos de más de ~1 millón de piezas, la capa estable no es opcional:** el reloj de 32 bits de v89 pierde
   precisión de forma medible desde ahí y se detiene desde 16 millones.

## 6. Cómo reproducir

```bash
pip install -r requirements.txt
python pruebas/test_asrn_v89.py                 # 62 pruebas (~4 min en CPU, con los kernels en el intérprete)
python pruebas/test_asrn_estable.py             # 14 pruebas de la capa estable (~1 min)
python experimentos/banco_asrn.py costo latencia escritura      # ~5 min
TRITON_INTERPRET=1 python experimentos/banco_asrn.py costo_kernel
python experimentos/banco_asrn.py calidad ablacion              # horas en CPU; minutos en una GPU
python experimentos/banco_asrn.py resumir                       # tablas en resultados/banco_cpu/RESUMEN.md
```

**En una A100 (Colab):** [`experimentos/banco_a100.ipynb`](../experimentos/banco_a100.ipynb) corre todo lo anterior a
escala de GPU (`--perfil a100` de `banco_asrn.py`, más `banco_gpu.py`) contra los **originales** en su versión más
rápida ([`modelos_oficiales.py`](../experimentos/modelos_oficiales.py)): Transformer++ (receta de Llama con
FlashAttention-2), Mamba-2 de `mamba_ssm` y RWKV-7 de `flash-linear-attention`. Agrega la estabilidad en la GPU de
verdad (el `cumsum` de CUDA, el kernel `ESTABLE` compilado, una capa con un millón de piezas), la velocidad de
entrenar modelos de ~50 M y de escribir con hasta 64 mil piezas de contexto, copia de 1 024 piezas (evaluada con
16 mil), MQAR con 64 pares y WikiText-103. Unas 3 h 20 min en modo completo (~43 unidades de Colab) o 1 h 20 min en
modo rápido; guarda cada resultado en Drive y retoma solo si Colab se desconecta.
