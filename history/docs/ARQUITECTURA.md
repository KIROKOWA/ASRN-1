# Cómo funciona ASRN 1.0

ASRN (Adaptive Sparse Recurrence Network) es una capa para modelos de lenguaje con un solo trabajo: **encontrar dónde
apareció antes lo que el texto está diciendo ahora y copiar lo que vino después**, sin comparar cada pieza con todas las
anteriores. Este documento muestra la arquitectura de la última versión (`asrn_v89.py`) con diagramas y con las
fórmulas exactas que calcula el código. El razonamiento y los experimentos están en el
[reporte técnico](ASRN_v89_Whitepaper.md).

Una **pieza** es lo que produce el tokenizador (una palabra o un trozo de palabra), representada por un número
$x_t \in \{0, \dots, V-1\}$, donde $t$ es su posición y $V$ el tamaño del vocabulario.

## 1. El modelo completo

![El modelo completo](arquitectura_modelo.svg)

Cada pieza se convierte en un vector de $d$ números; el estado $h$ pasa por $n$ bloques locales y, después de cada
`largo_cada` bloques (sin contar el último), por una capa ASRN. Por omisión `largo_cada=2`: una capa ASRN cada dos
bloques, que aprende igual que una por bloque y entrena 13–18% más rápido ([RENDIMIENTO.md](RENDIMIENTO.md), sección
5f); `largo_cada=1` da la forma de antes:

```math
E_t = \mathrm{Emb}[x_t] \in \mathbb{R}^d, \qquad h^{(0)} = E
```

**Bloque local** (mira solo la pieza actual y las $k-1=3$ anteriores):

```math
h \leftarrow h + \mathrm{GELU}\big(\mathrm{Conv}^{\text{causal}}_k(\mathrm{LN}_1(h))\big), \qquad
h \leftarrow h + W_2\,\mathrm{GELU}\big(W_1\,\mathrm{LN}_2(h)\big)
```

Con `mezcla='memoria'` (opción, no la receta) la convolución es por canal y se le suma una memoria con olvido por
canal, $m_t = f_t\,m_{t-1} + (1-f_t)\,u_t$ con $f_t < 1 - 1/\text{memoria\_max}$, calculada con el mismo escaneo de la
capa ASRN. Mejora la perplejidad pero rompe la copia con textos más largos
([history/results/bloques_1](../results/README.md)), así que la convolución sigue por omisión.

**Salida** (la misma matriz del vocabulario, sin tabla de posiciones):

```math
p(x_{t+1} \mid x_{\le t}) = \mathrm{softmax}\big(\mathrm{Emb}\;\mathrm{LN}_f(h_t)\big)
```

## 2. Dentro de una capa ASRN

![Dentro de una capa ASRN](arquitectura_capa.svg)

La capa recibe el estado $h$, los vectores $E$ y los números de pieza $x$, y devuelve

```math
\boxed{\;h'_t = h_t + g_t \cdot W_o\,c_t\;}
```

donde $c_t$ es **lo copiado** (sección 2.2) y $g_t \in (0,1)$ es **la puerta** (sección 2.4). Valores por defecto:
$T = 8$ tablas, $b = 14$ bits, $C = 32$ candidatos, confirmación de $16$ dimensiones, sufijo de hasta $4$ piezas y
grupos de $1$ a $4$ piezas.

### 2.1 Estado normalizado y reloj propio

```math
\hat h_t = \mathrm{LN}(h_t), \qquad
\beta_t = \mathrm{softplus}(w_\beta \cdot \hat h_t + b_\beta) \ge 0, \qquad
\alpha_t = 2\,\sigma(w_\alpha \cdot \hat h_t) \in (0, 2), \qquad
B_t = \sum_{u \le t} \beta_u
```

$B_t$ es un **reloj propio**: cada pieza lo avanza lo que la red aprenda ($\beta_t$), y $\alpha_t$ dice cuán memorable
es esa aparición. Al empezar, $\beta_t = 1$ (el reloj cuenta piezas) y $\alpha_t = 1$.

### 2.2 La búsqueda: dónde copiar

**Hash aprendido.** Dos redes pequeñas dan $T \cdot b$ números por pieza; las últimas 4 tablas ven también la pieza
anterior:

```math
\varphi_t = \big[\,f_{\text{palabra}}(E_t)\;;\;f_{\text{contexto}}([E_t ; E_{t-1}])\,\big] \in \mathbb{R}^{T b}
```

El **casillero** de la pieza $t$ en la tabla $\tau$ son los signos de sus $b$ números leídos como un número binario:

```math
\kappa_\tau(t) = \sum_{j=0}^{b-1} 2^j\; \mathbf{1}\big[\varphi_{t,\tau,j} > 0\big]
```

**Candidatos.** En cada tabla, la pieza $t$ solo mira a sus compañeros de casillero **anteriores** más recientes, como
mucho $C$:

```math
\mathcal{N}_\tau(t) = \text{los } C \text{ valores de } s < t \text{ más cercanos a } t \text{ con } \kappa_\tau(s) = \kappa_\tau(t)
```

Se calculan ordenando las posiciones por casillero (orden estable: dentro de un casillero queda el orden del texto) y
mirando las $C$ posiciones anteriores en esa lista. Como $s < t$ siempre, ninguna pieza ve el futuro.

**Puntaje** de cada candidato $s$:

```math
\mathrm{score}_\tau(t, s) =
\underbrace{\frac{\langle \varphi_t, \varphi_s \rangle}{\sqrt{T b}}}_{\text{parecido del hash}}
+ \underbrace{\frac{\langle W_q \hat h_t,\, W_k \hat h_s \rangle}{\sqrt{16}}}_{\text{confirmación}}
+ \underbrace{w^{\text{suf}}_{\ell(t,s)}}_{\text{sufijo exacto}}
+ \underbrace{\log \alpha_s - \frac{\gamma_\tau}{C}\,(B_t - B_s)}_{\text{núcleo de tiempo}}
```

donde $\ell(t,s) \in \{0, \dots, 4\}$ cuenta cuántas piezas seguidas coinciden exactamente hacia atrás
($x_{t-1} = x_{s-1}$, $x_{t-2} = x_{s-2}$, …).

**Lo copiado.** De la posición $s$ se copia la pieza que vino **después**, $s+1$:

```math
a_\tau(t,s) = \mathrm{softmax}_{s \in \mathcal{N}_\tau(t)}\, \mathrm{score}_\tau(t,s), \qquad
o_\tau(t) = \sum_{s \in \mathcal{N}_\tau(t)} a_\tau(t,s)\; W_v E_{s+1}, \qquad
c_t = \frac{\sum_\tau o_\tau(t)}{\max(1,\, n_t)}
```

con $n_t$ el número de tablas en las que $t$ tiene al menos un candidato ($o_\tau(t) = 0$ si no tiene ninguno).

### 2.3 La memoria de lo repetido: si conviene copiar

Para cada largo de grupo $n = 1, \dots, 4$ se mira el grupo de piezas que termina en $t$,
$G_n(t) = (x_{t-n+1}, \dots, x_t)$:

**Vistos** — ¿ese grupo ya salió antes?

```math
v_n(t) = \mathbf{1}\big[\exists\, s < t : G_n(s) = G_n(t)\big]
```

**Intensidad de Hawkes** — cuántas veces salió, cuán recientemente y cuán memorables fueron esas apariciones:

```math
\lambda_n(t) = \sum_{s < t,\; G_n(s) = G_n(t)} \alpha_s\, e^{-\kappa_n (B_t - B_s)}
```

**Racha** — cuánto lleva el texto repitiéndose sin parar (el largo de la cita en curso):

```math
\ell_t = v_4(t)\,\big(e^{-\kappa_r \beta_t}\,\ell_{t-1} + 1\big), \qquad \ell_0 = 0
```

Las tasas $\kappa_n, \kappa_r > 0$ se aprenden; empiezan en $\kappa_n = 1/(C \cdot 4^{n-1})$ y $\kappa_r = 1/(8C)$.

### 2.4 La puerta

```math
g_t = \sigma\Big(
w_g \cdot h_t + w_{\text{conf}} \cdot \text{conf}_t + b
+ \sum_{n=1}^{4} w_n\, v_n(t)
+ \sum_{n=1}^{4} u_n \log\big(1 + \lambda_n(t)\big)
+ f(\ell_t)
\Big)
```

- $\text{conf}_t$ son cuatro señales de la búsqueda: la fracción de tablas con candidatos, el mejor puntaje, la
  atención más alta (promedio entre tablas) y la fracción de tablas de contexto con candidatos. $b$ es un término
  constante aprendido.
- $f$ es la **respuesta a la racha**: una línea quebrada sobre 16 nodos repartidos en escala logarítmica hasta una
  racha de 256, que puede subir mientras una cita es normal y caer en seco cuando ya es demasiado larga:

```math
z = \frac{\log(1 + \ell)}{\Delta},\quad \Delta = \frac{\log 257}{15},\quad i = \lfloor z \rfloor,\qquad
f(\ell) = U_i + (z - i)\,(U_{i+1} - U_i),\qquad U_i = \sum_{j \le i} \delta_j
```

  Los incrementos $\delta_j$ son los que se aprenden; pasado el último nodo, $f$ queda constante.

**Todo lo nuevo arranca sin efecto:** $w_\alpha$, $\gamma$, $w_n$, $u_n$, $\delta_j$, $w^{\text{suf}}$, $w_{\text{conf}}$ y
$W_q$ empiezan en cero. Así, al empezar, la capa calcula lo mismo que la versión base, y aprende a usar cada parte solo
si le sirve.

## 3. Cómo busca sin comparar todo contra todo

![Búsqueda por casilleros](arquitectura_busqueda.svg)

Cada pieza compara con a lo sumo $C$ candidatos por tabla, así que el trabajo por pieza es fijo. El costo total lo
domina ordenar por casillero: $O(N \log N)$ en tiempo y $O(N)$ en memoria, frente a $O(N^2)$ de un Transformer.

## 4. El escaneo asociativo

Vistos, Hawkes y racha son recurrencias de la forma

```math
S_i = a_i\, S_{i-1} + b_i, \qquad S_{-1} = 0, \qquad a_i \in [0, 1]
```

Las funciones $S \mapsto a S + b$ se componen como

```math
(a_1, b_1) \circ (a_2, b_2) = (a_1 a_2,\; a_2 b_1 + b_2)
```

y esa composición es asociativa, así que `escaneo()` resuelve todas las posiciones en paralelo: combina pares vecinos,
resuelve la mitad recursivamente y completa la otra mitad con un paso. Trabajo $O(N)$, profundidad $O(\log N)$ y unos
20 bytes guardados por elemento. Un $a_i = 0$ corta la recurrencia, lo que permite escanear muchos grupos a la vez.

La intensidad de Hawkes usa el mismo orden por grupo que ya da $v_n$: en ese orden la aparición anterior del mismo grupo
está justo antes, y

```math
S_i = a_i\,(S_{i-1} + \alpha_{i-1}), \qquad
a_i = \begin{cases} e^{-\kappa_n (B_i - B_{i-1})} & \text{si } i \text{ sigue en el mismo grupo} \\ 0 & \text{si empieza otro grupo} \end{cases}
```

## 5. Al escribir texto nuevo

`escribir()` guarda lo que cada capa necesita (casilleros, valores, reloj, claves de los grupos y la racha) y procesa
solo la pieza nueva contra esa memoria, con las mismas fórmulas. Por defecto usa **memoria de lo ajeno**: los
candidatos $s$ se limitan a los que copian del texto de entrada ($s + 1$ dentro del inicio), para que el modelo no
quede atrapado copiándose a sí mismo.
