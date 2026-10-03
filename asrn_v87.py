# Copyright 2026 Los autores de ASRN
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""ASRN v87 -- Adaptive Sparse Recurrence Network.

Modelo de lenguaje con la capa ASRN y lo necesario para entrenarlo y hacerlo escribir:
  - CapaASRN, ModeloASRN, crear_modelo: la capa y el modelo (firmas por numero de pieza: exactas en cualquier
    dispositivo y tamano de lote)
  - entrenar(): AdamW, calentamiento + coseno, bf16/fp16, acumulacion, recorte, salto de pasos con NaN, validacion,
    guardado del mejor, reanudar exacto, Ctrl+C guarda. evaluar(): perdida y perplejidad
  - escribir(): escritura rapida con "memoria de lo ajeno"; top_k, top_p, frenos opcionales
  - guardar() / cargar(): guardado atomico, carga segura; carga modelos de v83/v84/v85/v86 (dan los mismos numeros)
    y corridas de la receta final de v82
  - linea de comandos: python asrn_v87.py --datos piezas.pt --V 8000 --guardar modelo.pt

Lo de v86 (todo arranca neutro: con los pesos de v85, v87 calcula lo mismo):
  - reloj de tiempo propio por pieza (beta >= 0) y nucleo continuo alfa_s exp(-gamma (B_t - B_s)) en la busqueda
  - intensidad de Hawkes de cada grupo de 1..vistos palabras y racha de repeticion en la puerta, con un escaneo
    asociativo paralelo O(N) (escaneo()); sin escala_vistos ni ajuste_puerta al escribir
  - flujo de tensores de bajo consumo: ~45% menos memoria guardada para la vuelta que v85, O(N)

Lo nuevo de v87 (los modelos de v86 cargan y dan los mismos numeros):
  - la respuesta a la racha se aprende por incrementos entre nodos (d_racha): los nodos a los que los datos nunca
    llegan heredan el ultimo valor aprendido en vez de volver a 0, y el freno sigue frenando las rachas muy largas
  - escribir(conservar_cita=True): la temperatura y top_k/top_p no cambian la probabilidad de seguir una cita
  - torch.compile ve el modelo como un solo grafo (index_add_ en lugar de bincount) y compila tambien en CPU

Uso:
    import asrn_v87 as asrn
    modelo = asrn.crear_modelo(V=8000, d=64, n_capas=2)          # modelo de lenguaje con ASRN
    logits = modelo(x)                                            # x: (lote, largo) numeros de pieza
    asrn.entrenar(modelo, piezas, validacion=piezas_val, guardar_en='modelo.pt')
    texto, _ = asrn.escribir(modelo, inicio, n_nuevos=200)        # escribe con "memoria de lo ajeno"
    capa = asrn.CapaASRN(d)                                       # la capa sola: h = capa(E, h[, piezas])
    asrn.guardar(modelo, 'modelo.pt'); modelo = asrn.cargar('modelo.pt')
"""
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

dev = 'cuda' if torch.cuda.is_available() else 'cpu'

_PROHIBIDO = -1e9


def _prohibido(dtype):
    """Puntaje de 'no permitido'. -1e9 como en v83; en fp16 (que no llega a 1e9) el minimo que cabe."""
    return max(_PROHIBIDO, torch.finfo(dtype).min)


# ----------------------------------------------------------------------------------------------------------------
# Piezas chicas
# ----------------------------------------------------------------------------------------------------------------

def _largo_seguido(a, b):
    """Cuantas piezas seguidas coinciden, empezando por la primera (a y b: (..., K), se difunden). Recorre las K
    columnas (K = sufijo, 4) con un solo tensor booleano vivo: menos memoria pico que un cumprod de (..., K)."""
    sigue = a[..., 0] == b[..., 0]
    largo = sigue.long()
    for j in range(1, a.shape[-1]):
        sigue = sigue & (a[..., j] == b[..., j])
        largo = largo + sigue.long()
    return largo


class _PesoPorLargo(torch.autograd.Function):
    """w[largo], con la vuelta hecha por suma indexada (index_add_): rapida en GPU aunque haya millones de posiciones,
    y con forma fija (len(w)), asi torch.compile no corta el grafo como con bincount (forma que depende de los datos)."""

    @staticmethod
    def forward(ctx, largo, w):
        ctx.save_for_backward(largo)
        ctx.n, ctx.tipo = w.shape[0], w.dtype
        return w[largo]

    @staticmethod
    def backward(ctx, g):
        (largo,) = ctx.saved_tensors
        gw = torch.zeros(ctx.n, dtype=torch.float32, device=g.device).index_add_(0, largo.reshape(-1),
                                                                                  g.reshape(-1).float())
        return None, gw.to(ctx.tipo)


def firmas_de_piezas(piezas):
    """Firma de cada pieza para la coincidencia exacta y los 'vistos': su propio numero. Solo importa que piezas
    iguales den firmas iguales y distintas den distintas, y asi es exacto en cualquier dispositivo y tamano de lote."""
    return piezas.to(torch.float32)


def _anteriores(sig, n, desde=1):
    """(B, L, n): para cada posicion t, las firmas de t-desde, t-desde-1, ..., t-desde-n+1 (NaN antes del inicio).
    Una ventana deslizante (unfold) sobre el texto con relleno: sin bucles ni copias por desplazamiento."""
    L = sig.shape[1]
    previo = n + desde - 1
    return F.pad(sig, (previo, 0), value=float('nan')).unfold(1, n, 1)[:, :L].flip(-1)


def escaneo(a, b):
    """Escaneo asociativo paralelo de la recurrencia lineal S_i = a_i * S_{i-1} + b_i (S_{-1} = 0), sobre la ultima
    dimension. a, b: (..., N) -> S: (..., N).

    Los mapas afines x -> a x + b forman un monoide: (a1, b1) o (a2, b2) = (a1 a2, a2 b1 + b2). Par-impar: se combinan
    los pares vecinos (N/2 elementos), se resuelven recursivamente los impares y cada par sale de un paso desde el impar
    anterior. Trabajo N + N/2 + ... = O(N), profundidad O(log N), y autograd guarda O(N) (no O(N log N) como
    Hillis-Steele). Con a en [0, 1] solo hay productos de numeros en [0, 1] y sumas: estable en fp32 y bf16. a_i = 0
    reinicia la recurrencia: asi se escanean muchos segmentos independientes en una sola pasada."""
    N = a.shape[-1]
    if N == 1:
        return b
    if N % 2:                                                    # relleno con el neutro (a=1, b=0)
        return escaneo(F.pad(a, (0, 1), value=1.0), F.pad(b, (0, 1)))[..., :N]
    a_par, a_impar = a[..., 0::2], a[..., 1::2]                   # (..., N/2)
    b_par, b_impar = b[..., 0::2], b[..., 1::2]
    impar = escaneo(a_par * a_impar, a_impar * b_par + b_impar)   # S en 1, 3, 5, ...
    par = a_par * F.pad(impar[..., :-1], (1, 0)) + b_par          # S en 0, 2, 4, ...: un paso desde el impar anterior
    return torch.stack([par, impar], -1).flatten(-2)


# ----------------------------------------------------------------------------------------------------------------
# La capa ASRN
# ----------------------------------------------------------------------------------------------------------------

class CapaASRN(nn.Module):
    """Encuentra lo que ya aparecio antes en el texto y lo copia cuando conviene. Costo proporcional al largo.

    Piezas (receta final):
      - n_tablas tablas de casilleros (hash); las ultimas `tablas_contexto` usan tambien la palabra anterior
      - confirmacion con contexto sobre el estado interno NORMALIZADO
      - coincidencia exacta hacia atras (hasta `sufijo` palabras seguidas)
      - puerta con confianza + senales de si lo reciente ya salio antes (grupos de 1 a `vistos` palabras)
    Entrada: E (vectores de palabra) y h (estado), ambos (lote, largo, d); opcional piezas (lote, largo), los numeros
    de pieza (si no se dan, la firma sale de E . r como en v83). Salida: h + lo copiado."""

    def __init__(self, d, n_tablas=8, n_bits=14, afin_oculto=128, chunk=32, tablas_contexto=4, confirmar=16,
                 sufijo=4, vistos=4, dropout=0.0, nodos_racha=16, racha_max=256):
        super().__init__()
        assert 0 < tablas_contexto < n_tablas and nodos_racha >= 2
        self.n_tablas, self.n_bits, self.chunk = n_tablas, n_bits, chunk
        self.tablas_contexto, self.confirmar, self.sufijo, self.vistos = tablas_contexto, confirmar, sufijo, vistos
        mitad = max(8, afin_oculto // 2)
        self.afin_palabra = nn.Sequential(nn.Linear(d, mitad), nn.GELU(),
                                          nn.Linear(mitad, (n_tablas - tablas_contexto) * n_bits))
        self.afin_contexto = nn.Sequential(nn.Linear(2 * d, mitad), nn.GELU(),
                                           nn.Linear(mitad, tablas_contexto * n_bits))
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.g = nn.Linear(d, 1)
        self.temperatura = (n_tablas * n_bits) ** 0.5
        self.register_buffer('pot', 2 ** torch.arange(n_bits))
        self.g_conf = nn.Linear(4, 1)
        nn.init.zeros_(self.g_conf.weight)
        nn.init.zeros_(self.g_conf.bias)
        self.cq = nn.Linear(d, confirmar, bias=False)
        nn.init.zeros_(self.cq.weight)
        self.ck = nn.Linear(d, confirmar, bias=False)
        self.ln_ctx = nn.LayerNorm(d)
        self.w_vistos = nn.Parameter(torch.zeros(vistos))
        g_v = torch.Generator().manual_seed(12345)
        self.register_buffer('c_vistos', torch.rand(vistos, generator=g_v, dtype=torch.float64) + 0.5)
        self.w_sufijo = nn.Parameter(torch.zeros(sufijo + 1))
        self.register_buffer('r_firma', torch.randn(d))
        self.drop = nn.Dropout(dropout)
        # --- v86: tiempo propio y nucleo continuo. Todo neutro al inicio (y sin usar el azar): la capa calcula lo
        # mismo que v85, y los modelos de v85 cargan y dan los mismos numeros.
        self.w_reloj = nn.Parameter(torch.zeros(2, d))                       # [beta, alfa] desde el estado normalizado
        self.b_reloj = nn.Parameter(torch.tensor([math.log(math.e - 1), 0.0]))   # beta = 1: el reloj cuenta piezas
        self.gamma = nn.Parameter(torch.zeros(n_tablas))                      # tasa de olvido de cada tabla
        # memoria de lo repetido: Hawkes de cada grupo de 1..vistos palabras y racha. Tasas en escala log, en un
        # espectro geometrico (los grupos cortos olvidan rapido, los largos, que son raros, recuerdan mas)
        self.log_kappa = nn.Parameter(-torch.log(chunk * 4.0 ** torch.arange(vistos)))
        self.log_kappa_racha = nn.Parameter(torch.tensor([-math.log(8.0 * chunk)]))
        self.u_hawkes = nn.Parameter(torch.zeros(vistos))                     # cuanto empujan a la puerta (0: nada)
        # respuesta de la puerta a la racha: lineal por tramos sobre log1p(racha), en una grilla fija de nodos hasta
        # racha_max. No monotona: puede subir mientras una cita es normal y caer en seco cuando ya es demasiado larga.
        # Se aprende por INCREMENTOS entre nodos vecinos (valor en el nodo i = d_0 + ... + d_i): un nodo al que los
        # datos nunca llegan no recibe gradiente y su incremento queda en 0, asi que hereda el valor del ultimo nodo
        # con datos (extrapolacion plana) en vez de volver a 0. El freno aprendido sigue frenando pasado lo visto.
        self.racha_paso = math.log1p(racha_max) / (nodos_racha - 1)
        self.d_racha = nn.Parameter(torch.zeros(nodos_racha))                 # incremento en cada nodo (0: nada)

    # --- lo que entra a la busqueda ---------------------------------------------------------------------------

    def _firma(self, E):
        """Firma desde el vector (v83): un numero por palabra (E . r), en 32 bits. Solo si no hay numeros de pieza."""
        with torch.autocast(device_type=E.device.type, enabled=False):
            return E.float() @ self.r_firma.float()

    def _phi(self, E):
        """(B, L, T*n_bits) salida del hash de todas las tablas: primero las de palabra sola, despues las de contexto."""
        llave = torch.cat([E, F.pad(E, (0, 0, 1, 0))[:, :E.shape[1]]], dim=-1)   # (B, L, 2d) [palabra, anterior]
        return torch.cat([self.afin_palabra(E), self.afin_contexto(llave)], dim=-1)

    def _ids(self, phi):
        """(..., T) casillero de cada tabla: los signos de sus n_bits salidas leidos como un numero."""
        bits = phi.reshape(*phi.shape[:-1], self.n_tablas, self.n_bits) > 0
        return (bits.long() * self.pot).sum(-1)

    def _contexto(self, h):
        """Desde el estado normalizado ĥ: la confirmacion (Qc, Kc), cada uno (B, L, confirmar), y el reloj por pieza
        (32 bits aun con autocast), cada uno (B, L):
          beta = softplus(w_b . ĥ + b_b) >= 0   cuanto tiempo propio pasa en esta pieza (B_t = suma de beta hasta t)
          log alfa, alfa = 2 sigma(w_a . ĥ) en (0, 2)   cuan memorable es esta aparicion (1 al inicio)
        El nucleo de memoria es K(t, s) = alfa_s exp(-kappa (B_t - B_s)): W(n) = alfa e^(-beta n) con n medido en
        tiempo propio, que depende de los datos."""
        hh = self.ln_ctx(h)
        u = F.linear(hh, self.w_reloj, self.b_reloj).float()                    # (B, L, 2)
        return self.cq(hh), self.ck(hh), F.softplus(u[..., 0]), F.logsigmoid(u[..., 1]) + math.log(2)

    def _valores(self, E):
        """(B, L, d): lo que se copia desde la posicion s es la pieza que vino DESPUES (s+1); la ultima no tiene."""
        return self.v(F.pad(E, (0, 0, 0, 1))[:, 1:])

    def _peso_sufijo(self, largo):
        return _PesoPorLargo.apply(largo, self.w_sufijo)

    def _claves_vistos(self, sig):
        """(B, L, vistos) claves (64 bits) de los grupos de 1..vistos palabras que terminan en cada posicion. Las
        claves se comparan por igualdad exacta: se suman siempre en el mismo orden (un paso por palabra del grupo)."""
        with torch.autocast(device_type=sig.device.type, enabled=False):
            previas = _anteriores(sig.double(), self.vistos, desde=0)            # (B, L, vistos): t, t-1, ...
            clave, claves = torch.zeros_like(previas[..., 0]), []
            for n in range(self.vistos):
                clave = clave + previas[..., n] * self.c_vistos[n]
                claves.append(clave)
            return torch.stack(claves, -1)

    def _ordenar_claves(self, claves):
        """claves (B, L, n) -> orden (B, n, L) estable (por clave y, dentro de cada clave, por posicion) y repetido
        (B, n, L), en ese orden: la aparicion anterior de la misma clave esta justo antes."""
        k = claves.transpose(1, 2)
        orden = torch.argsort(k, dim=-1, stable=True)
        ks = torch.gather(k, -1, orden)
        # el relleno se hace en enteros: con la comparacion en 64 bits y un relleno booleano, Inductor (torch.compile
        # en CPU) genera C++ que no compila (mezcla mascaras de double y de float)
        return orden, F.pad((ks[..., 1:] == ks[..., :-1]).to(torch.uint8), (1, 0)).bool()

    def _vistos(self, sig):
        """(B, L, vistos): 1.0 si el grupo de 1, 2, ... palabras que termina en t ya salio antes."""
        with torch.no_grad():
            orden, repetido = self._ordenar_claves(self._claves_vistos(sig))
            return torch.zeros_like(repetido).scatter(-1, orden, repetido).transpose(1, 2).float()

    def _repeticion(self, sig, beta, Bt, log_alfa):
        """Memoria de lo repetido en el texto entero (sig, beta, Bt, log_alfa: (B, L)). Devuelve
          vistos (B, L, n): 1 si el grupo de n palabras que termina en t ya salio antes (la senal de v85)
          hawkes (B, L, n): intensidad de Hawkes de ese grupo, lambda_n(t) = suma sobre sus apariciones anteriores s de
                 alfa_s exp(-kappa_n (B_t - B_s)): cuantas veces, cuan recientes y cuan memorables. 1[lambda > 0] es
                 exactamente 'vistos'. Escaneo segmentado sobre el orden por clave que ya da 'vistos' (ningun
                 ordenamiento nuevo): en ese orden la aparicion anterior esta justo antes, y
                 S_i = a_i (S_{i-1} + alfa_{i-1}), a_i = exp(-kappa (B_i - B_{i-1})) si sigue la misma clave, 0 si no.
          racha (B, L): l_t = r_t (exp(-kappa_r beta_t) l_{t-1} + 1), con r_t = 'vistos' del grupo mas largo: cuanto
                 lleva el texto repitiendose. Escaneo sobre el texto; con kappa_r = 0 es el largo exacto de la racha.
        Rompen el aliasing de v85, donde 'vistos' en {0,1} y el sufijo <= 4 confunden una cita de 5 piezas con una
        de 50: la puerta puede aprender cuando termina una cita."""
        n = self.vistos
        with torch.no_grad():
            orden, repetido = self._ordenar_claves(self._claves_vistos(sig))           # (B, n, L)
            vistos = torch.zeros_like(repetido).scatter(-1, orden, repetido)         # (B, n, L) en orden del texto
        kappa = self.log_kappa.exp().unsqueeze(-1)                                   # (n, 1)
        B_o = torch.gather(Bt.unsqueeze(1).expand(-1, n, -1), -1, orden)            # (B, n, L) reloj, orden por clave
        alfa_o = torch.gather(log_alfa.exp().unsqueeze(1).expand(-1, n, -1), -1, orden)
        a = repetido * torch.exp(-kappa * F.pad((B_o[..., 1:] - B_o[..., :-1]).clamp(min=0), (1, 0)))
        lam = escaneo(a, a * F.pad(alfa_o[..., :-1], (1, 0)))                       # (B, n, L)
        hawkes = torch.zeros_like(lam).scatter(-1, orden, lam).transpose(1, 2)      # (B, L, n) en orden del texto
        r = vistos[:, -1].float()                                                    # (B, L)
        racha = escaneo(r * torch.exp(-self.log_kappa_racha.exp() * beta), r)       # (B, L)
        return {'vistos': vistos.transpose(1, 2).float(), 'hawkes': hawkes, 'racha': racha}

    def _repeticion_paso(self, claves_mem, claves_t, B_mem, B_t, log_alfa_mem, beta_t, racha_previa):
        """Lo mismo para una pieza nueva t contra la memoria 0..t-1: claves_mem (B, t, n), claves_t (B, n),
        B_mem y log_alfa_mem (B, t), B_t y beta_t (B,), racha_previa (B,). La racha es un estado de un numero."""
        igual = claves_mem == claves_t.unsqueeze(1)                                  # (B, t, n)
        nucleo = (log_alfa_mem.unsqueeze(-1)
                  - self.log_kappa.exp() * (B_t.unsqueeze(1) - B_mem).unsqueeze(-1)).exp()   # (B, t, n)
        vistos = igual.any(1).float()                                                # (B, n)
        r = vistos[:, -1]
        racha = r * (torch.exp(-self.log_kappa_racha.exp() * beta_t) * racha_previa + 1)
        return {'vistos': vistos.unsqueeze(1), 'hawkes': (igual * nucleo).sum(1).unsqueeze(1),
                'racha': racha.unsqueeze(1)}

    # --- entrenamiento y evaluacion: todas las tablas a la vez --------------------------------------------------

    def _acumular(self, E, Qc, Kc, Bt, log_alfa, sig):
        """Todas las tablas a la vez, en el espacio ordenado por casillero.

        Cada tabla ordena las posiciones por casillero (estable: dentro de un casillero, por posicion) y las corta en
        bloques de `chunk`. Cada pregunta mira las `chunk` posiciones ordenadas anteriores: sus companeros de casillero
        mas recientes. Las llaves (bloque anterior + actual) son una VISTA solapada (unfold) de una sola copia
        ordenada, con un bloque de ceros delante de cada fila: nada se duplica y autograd guarda una sola copia.
        Ventanas: W = BT*R - 1 (R = bloques por fila + 1); las que cruzan de una fila a la siguiente se descartan.

        Nucleo continuo: la tabla tau suma log alfa_s - (gamma_tau / chunk) (B_t - B_s) a la puntuacion. Se arma como
        (llave) - (pregunta), dos vectores que se difunden: nunca se guarda un tensor (C, 2C) para la vuelta. La forma
        relativa (B_t - B_s) deja estacionaria la senal 'mejor' de la puerta."""
        B, L, _ = E.shape
        T, C, cf = self.n_tablas, self.chunk, self.confirmar
        n_pad = (-L) % C
        R = (L + n_pad) // C + 1                       # bloques por fila, con el de ceros delante
        BT = B * T
        dv = E.device

        phi = self._phi(E)                                                       # (B, L, T*nb)
        ids = self._ids(phi.detach()).transpose(1, 2).reshape(BT, L)             # (BT, L) fila = b*T + tabla
        orden = ids.argsort(dim=-1, stable=True)                                 # (BT, L) posicion ordenada -> texto
        nulo = B * L                                                             # fila de ceros al final de la fuente
        fuente = F.pad(orden + torch.arange(0, nulo, L, device=dv).repeat_interleave(T).unsqueeze(1),
                       (C, n_pad), value=nulo)                                   # (BT, R*C) fila de la fuente
        real = fuente != nulo                                                    # (BT, R*C)
        ids_o = F.pad(torch.gather(ids, 1, orden), (C, n_pad), value=-1)         # (BT, R*C)

        def ordenar(x):            # (B, L, k) -> (BT, R*C, k): orden por casillero, ceros en los rellenos
            k = x.shape[-1]        # index_select: la vuelta solo guarda los indices, no x
            return torch.cat([x.reshape(nulo, k), x.new_zeros(1, k)]).index_select(0, fuente.view(-1)).view(BT, -1, k)

        def preguntas(x):          # (BT, R*C, ...) -> (W, C, ...): el bloque que pregunta en cada ventana
            return x.reshape(BT * R, C, *x.shape[2:])[1:]

        def llaves(x):             # (BT, R*C, ...) -> (W, 2C, ...): bloque anterior + actual, vista sin copiar
            return x.reshape(BT * R * C, *x.shape[2:]).unfold(0, 2 * C, C).movedim(-1, 1)

        def desordenar(x):         # (W, C, k) -> (B, T, L, k) en el orden del texto (scatter: la vuelta solo indices)
            k = x.shape[-1]
            x = F.pad(x.reshape(-1, k), (0, 0, C, 0)).view(BT, R * C, k)[:, C:C + L]   # (BT, L, k) ordenado
            return torch.zeros_like(x).scatter(1, orden.unsqueeze(-1).expand(-1, -1, k), x).view(B, T, L, k)

        phi_o, V_o = ordenar(phi), ordenar(self._valores(E))                    # (BT, R*C, T*nb), (BT, R*C, d)
        Qc_o, Kc_o, Pf_o = ordenar(Qc), ordenar(Kc), ordenar(_anteriores(sig, self.sufijo))

        sc = torch.bmm(preguntas(phi_o), llaves(phi_o).transpose(1, 2)) / self.temperatura      # (W, C, 2C)
        sc = sc + torch.bmm(preguntas(Qc_o), llaves(Kc_o).transpose(1, 2)) * cf ** -0.5
        sc = sc + self._peso_sufijo(_largo_seguido(preguntas(Pf_o).unsqueeze(2), llaves(Pf_o).unsqueeze(1)))
        tasa = (self.gamma / C).repeat(B).unsqueeze(1)                           # (BT, 1) la de la tabla de cada fila
        B_o = ordenar(Bt.unsqueeze(-1)).squeeze(-1)                              # (BT, R*C) reloj, ordenado
        llave = ordenar(log_alfa.unsqueeze(-1)).squeeze(-1) + tasa * B_o         # (BT, R*C)
        sc = sc + llaves(llave).unsqueeze(1) - preguntas(tasa * B_o).unsqueeze(2)                # (W, C, 2C)

        i = torch.arange(C, device=dv).unsqueeze(1)
        j = torch.arange(2 * C, device=dv)
        anteriores = (j >= i) & (j < C + i)                # (C, 2C): las C posiciones ordenadas antes de la pregunta
        valido = (preguntas(ids_o).unsqueeze(2) == llaves(ids_o).unsqueeze(1)) & llaves(real).unsqueeze(1) & anteriores
        sc = sc.masked_fill(~valido, _prohibido(sc.dtype))                       # (W, C, 2C)
        hay = valido.any(-1, keepdim=True)                                       # (W, C, 1)
        att = torch.softmax(sc, dim=-1) * hay
        out = torch.bmm(att, llaves(V_o))                                        # (W, C, d)

        out_t = desordenar(out)                                                  # (B, T, L, d)
        senal = desordenar(torch.cat([hay.float(), sc.detach().amax(-1, keepdim=True).float(),
                                      att.detach().amax(-1, keepdim=True).float()], dim=-1))   # (B, T, L, 3)
        hay_t, sc_max, pico_t = senal[..., 0:1], senal[..., 1:2], senal[..., 2:3]
        mejor = torch.where(hay_t > 0, sc_max, torch.full_like(sc_max, _PROHIBIDO)).amax(1).clamp(min=_PROHIBIDO)
        return {'salida': out_t.sum(1), 'peso_total': hay_t.sum(1), 'mejor': mejor,
                'pico': (pico_t * hay_t).sum(1), 'peso_ctx': hay_t[:, T - self.tablas_contexto:].sum(1)}

    def _combinar(self, acc, h):
        """Promedio entre tablas, puerta y aporte (igual para entrenar y para escribir)."""
        salida, pt = acc['salida'], acc['peso_total'].detach()
        salida = salida / acc['peso_total'].clamp(min=1)
        senales = torch.cat([pt / self.n_tablas,
                             torch.where(pt > 0, acc['mejor'], torch.zeros_like(pt)),
                             acc['pico'] / pt.clamp(min=1),
                             acc['peso_ctx'].detach() / self.tablas_contexto], dim=-1)          # (B, L, 4)
        logit = self.g(h) + self.g_conf(senales)
        logit = logit + (acc['vistos'].to(logit.dtype) * self.w_vistos.to(logit.dtype)).sum(-1, keepdim=True)
        # v86: cuanto y cuan recientemente se repitio lo que acaba de salir, y cuanto lleva repitiendose (log1p:
        # rendimientos decrecientes; 0 si nunca salio)
        logit = logit + (torch.log1p(acc['hawkes']).to(logit.dtype) * self.u_hawkes.to(logit.dtype)).sum(-1, keepdim=True)
        logit = logit + self._respuesta_racha(acc['racha']).unsqueeze(-1).to(logit.dtype)
        puerta = torch.sigmoid(logit)
        return h + puerta * self.drop(self.o(salida))

    @property
    def u_racha(self):
        """(nodos,) valor de la respuesta a la racha en cada nodo: la suma acumulada de los incrementos d_racha."""
        return self.d_racha.cumsum(0)

    def _respuesta_racha(self, racha):
        """(B, L) -> (B, L): interpolacion lineal de u_racha en x = log1p(racha) / paso (constante pasado el ultimo
        nodo). Equivale a una base de funciones sombrero, pero para la vuelta guarda solo el nodo y la fraccion de
        cada pieza, no la base (B, L, nodos). La pendiente del tramo i es d_racha[i+1]."""
        x = (torch.log1p(racha) / self.racha_paso).clamp(max=self.d_racha.shape[0] - 1)
        i = x.detach().floor().long().clamp(max=self.d_racha.shape[0] - 2)               # nodo de la izquierda
        return self.u_racha[i] + (x - i) * self.d_racha[1:][i]                             # un solo indice guardado

    def forward(self, E, h, piezas=None):
        sig = self._firma(E) if piezas is None else firmas_de_piezas(piezas)
        Qc, Kc, beta, log_alfa = self._contexto(h)
        Bt = beta.cumsum(1)                                                          # (B, L) reloj
        acc = self._acumular(E, Qc, Kc, Bt, log_alfa, sig)
        acc.update(self._repeticion(sig, beta, Bt, log_alfa))
        return self._combinar(acc, h)

    # --- escritura: una pregunta contra toda la memoria --------------------------------------------------------

    def _caracteristicas(self, E, h):
        phi = self._phi(E)
        Qc, Kc, beta, log_alfa = self._contexto(h)
        return phi, self._ids(phi), self._valores(E), Qc, Kc, beta, log_alfa

    def _atender(self, phi_q, ids_q, Qc_q, Pf_q, B_q, mem, perm_k):
        """La pregunta (B, 1, .) en la posicion t contra la memoria (B, t, .) de las posiciones 0..t-1. En cada
        casillero, las `chunk` apariciones anteriores mas recientes (lo mismo que ve el texto entero).
        perm_k: (B, t) llaves permitidas (None = todas). B_q: (B, 1) reloj de la pregunta. Todas las tablas a la vez:
        (B, 1, T, t)."""
        W = self.chunk
        base_sc = torch.einsum('bqp,bkp->bqk', phi_q, mem['phi']) / self.temperatura            # (B, 1, t)
        base_sc = base_sc + torch.einsum('bqp,bkp->bqk', Qc_q, mem['Kc']) * self.confirmar ** -0.5
        base_sc = base_sc + self._peso_sufijo(_largo_seguido(Pf_q.unsqueeze(2), mem['Pf'].unsqueeze(1)))
        valido = ids_q.unsqueeze(-1) == mem['ids'].transpose(1, 2).unsqueeze(1)                 # (B, 1, T, t)
        if perm_k is not None:
            valido = valido & perm_k[:, None, None, :]
        cs = valido.cumsum(-1)
        valido = valido & (cs[..., -1:] - cs + valido <= W)               # a lo sumo W llaves, las mas recientes
        nucleo = (mem['log_alfa'][:, None, None, :]                                              # (B, 1, T, t)
                  - (self.gamma / W)[None, None, :, None] * (B_q[:, :, None, None] - mem['B'][:, None, None, :]))
        sc = (base_sc.unsqueeze(2) + nucleo).masked_fill(~valido, _prohibido(base_sc.dtype))
        hay = valido.any(-1, keepdim=True)
        att = torch.softmax(sc, dim=-1) * hay
        hay = hay.to(mem['V'].dtype)
        out = torch.einsum('bqtk,bkd->bqtd', att, mem['V'])                                      # (B, 1, T, d)
        sc_max = sc.detach().amax(-1, keepdim=True)
        mejor = torch.where(hay > 0, sc_max, torch.full_like(sc_max, _PROHIBIDO)).amax(2).clamp(min=_PROHIBIDO)
        return {'salida': out.sum(2), 'peso_total': hay.sum(2), 'mejor': mejor.to(mem['V'].dtype),
                'pico': (att.detach().amax(-1, keepdim=True) * hay).sum(2),
                'peso_ctx': hay[:, :, self.n_tablas - self.tablas_contexto:].sum(2)}

# ----------------------------------------------------------------------------------------------------------------
# El modelo de lenguaje
# ----------------------------------------------------------------------------------------------------------------

class BloqueLocal(nn.Module):
    """Contexto local causal: convolucion sobre las k-1 palabras anteriores y la actual, mas una capa densa."""

    def __init__(self, d, k=4, ff=128, dropout=0.0):
        super().__init__()
        self.k = k
        self.ln1 = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, k)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        z = self.ln1(h).transpose(1, 2)
        z = self.conv(F.pad(z, (self.k - 1, 0))).transpose(1, 2)
        h = h + self.drop(F.gelu(z))
        return h + self.drop(self.ff(self.ln2(h)))


class ModeloASRN(nn.Module):
    """Palabras -> n_capas bloques locales, con una CapaASRN despues del bloque i cuando i % largo_cada == 0 (sin
    contar el ultimo) -> salida (atada a los vectores de palabra). No tiene tabla de posiciones.
    init_profundo=None: arranque para modelos profundos si n_capas >= 8. checkpoint=True: menos memoria al entrenar
    (mismas cuentas, algo mas de tiempo). dropout: solo al entrenar (0 = receta original)."""

    def __init__(self, V, d=64, n_capas=2, largo_cada=1, ff=None, k=4, init_profundo=None, checkpoint=False,
                 dropout=0.0, **opciones_capa):
        super().__init__()
        assert n_capas >= 2 and largo_cada >= 1
        assert V <= 2 ** 24, "las firmas por numero de pieza son exactas hasta 2**24 piezas"
        self.config = dict(V=V, d=d, n_capas=n_capas, largo_cada=largo_cada, ff=ff or 2 * d, k=k, dropout=dropout,
                           opciones_capa=dict(opciones_capa))
        self.n_capas, self.checkpoint = n_capas, checkpoint
        self.pos_largo = [i for i in range(n_capas - 1) if i % largo_cada == 0]
        self.emb = nn.Embedding(V, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.emb.weight
        self.bloques = nn.ModuleList([BloqueLocal(d, k, ff or 2 * d, dropout) for _ in range(n_capas)])
        self.largos = nn.ModuleList([CapaASRN(d, dropout=dropout, **opciones_capa) for _ in self.pos_largo])
        if init_profundo is None:
            init_profundo = n_capas >= 8
        if init_profundo:
            with torch.no_grad():
                f = 1.0 / (2 * n_capas) ** 0.5
                for b in self.bloques:
                    b.conv.weight.mul_(f)
                    b.ff[2].weight.mul_(f)
                for c in self.largos:
                    c.o.weight.mul_(f)

    def forward(self, x):
        E = self.emb(x)
        h, j = E, 0
        for i, blq in enumerate(self.bloques):
            h = blq(h)
            if i in self.pos_largo:
                if self.checkpoint and self.training:
                    h = torch.utils.checkpoint.checkpoint(self.largos[j], E, h, x, use_reentrant=False)
                else:
                    h = self.largos[j](E, h, x)
                j += 1
        return self.head(self.ln_f(h))

    def perdida(self, x, y, ignorar=-100):
        """Entropia cruzada media (en 32 bits) de predecir y a partir de x, ambos (lote, largo)."""
        logits = self(x)
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=ignorar)

    def num_parametros(self):
        return sum(p.numel() for p in self.parameters())


def crear_modelo(V, d=64, n_capas=2, largo_cada=1, semilla=None, **kw):
    """ModeloASRN con la receta final. semilla: fija el azar justo antes de construir (el mismo arranque que tuvo
    esa semilla en las pruebas). kw: ff, k, init_profundo, checkpoint, dropout u opciones de CapaASRN."""
    if semilla is not None:
        torch.manual_seed(semilla)
    return ModeloASRN(V, d, n_capas, largo_cada, **kw)


def _base(modelo):
    """El modelo de verdad aunque venga envuelto por torch.compile."""
    return getattr(modelo, '_orig_mod', modelo)


# ----------------------------------------------------------------------------------------------------------------
# Escribir
# ----------------------------------------------------------------------------------------------------------------

class _Escritor:
    """Escritura paso a paso: guarda lo necesario de cada capa y procesa solo la pieza nueva. La memoria se reserva
    de antemano (capacidad) y se escribe en su lugar: cada paso no copia todo lo anterior."""

    def __init__(self, modelo, memoria_de_lo_ajeno=True):
        self.m, self.ajeno = _base(modelo), memoria_de_lo_ajeno

    @staticmethod
    def _reservar(x, cap):
        buf = x.new_zeros((x.shape[0], cap) + tuple(x.shape[2:]))
        buf[:, :x.shape[1]] = x
        return buf

    def _crecer(self):
        cap = 2 * self.cap
        self.sig = self._reservar(self.sig, cap)
        for c in self.cache:
            for nombre in c:
                c[nombre] = self._reservar(c[nombre], cap)
        self.cap = cap

    @torch.no_grad()
    def inicio(self, x0, capacidad=0):
        m = self.m
        B, L0 = x0.shape
        self.L0, self.t, self.cap = L0, L0, max(L0 + 1, capacidad)
        E = m.emb(x0)
        sig = firmas_de_piezas(x0)
        self.sig = self._reservar(sig, self.cap)
        self.e_ult = E[:, -1:]
        h, j = E, 0
        self.buf, self.cache, self.racha = [], [], []
        for i, blq in enumerate(m.bloques):
            u = blq.ln1(h)
            self.buf.append(F.pad(u, (0, 0, blq.k - 1, 0))[:, u.shape[1]:])
            h = blq(h)
            if i in m.pos_largo:
                capa = m.largos[j]
                phi, ids, V, Qc, Kc, beta, log_alfa = capa._caracteristicas(E, h)
                self.cache.append({n: self._reservar(x, self.cap) for n, x in (
                    ('phi', phi), ('ids', ids), ('V', V), ('Kc', Kc), ('Pf', _anteriores(sig, capa.sufijo)),
                    ('claves', capa._claves_vistos(sig)), ('B', beta.cumsum(1)), ('log_alfa', log_alfa))})
                self.racha.append(capa._repeticion(sig, beta, beta.cumsum(1), log_alfa)['racha'][:, -1])
                h = capa(E, h, x0)
                j += 1
        return m.head(m.ln_f(h[:, -1:]))[:, -1]

    @torch.no_grad()
    def paso(self, pieza):
        m = self.m
        if self.t >= self.cap:
            self._crecer()
        t = self.t
        e_t = m.emb(pieza.view(-1, 1))                                           # (B, 1, d)
        B = e_t.shape[0]
        self.sig[:, t] = firmas_de_piezas(pieza.view(-1))
        perm = (torch.arange(t, device=e_t.device) + 1 < self.L0).unsqueeze(0).expand(B, -1) if self.ajeno else None
        h, j = e_t, 0
        for i, blq in enumerate(m.bloques):
            ventana = torch.cat([self.buf[i], blq.ln1(h)], 1)
            z = blq.conv(ventana.transpose(1, 2)).transpose(1, 2)
            self.buf[i] = ventana[:, 1:]
            h = h + F.gelu(z)
            h = h + blq.ff(blq.ln2(h))
            if i in m.pos_largo:
                capa, c = m.largos[j], self.cache[j]
                c['V'][:, t - 1] = capa.v(e_t[:, 0])
                phi_t = capa._phi(torch.cat([self.e_ult, e_t], 1))[:, -1:]                  # (B, 1, T*nb)
                ids_t = capa._ids(phi_t)                                                    # (B, 1, T)
                Qc_t, Kc_t, beta_t, log_alfa_t = capa._contexto(h)                         # (B, 1, .)
                c['B'][:, t] = c['B'][:, t - 1] + beta_t[:, 0]                              # el reloj avanza
                c['log_alfa'][:, t] = log_alfa_t[:, 0]
                # firmas previas y claves de 'vistos' de la posicion t: las mismas cuentas que para el texto entero
                reciente = self.sig[:, max(0, t + 1 - max(capa.sufijo + 1, capa.vistos)):t + 1]
                c['Pf'][:, t] = _anteriores(reciente, capa.sufijo)[:, -1]
                claves = capa._claves_vistos(reciente)[:, -1]                                # (B, vistos)
                c['claves'][:, t] = claves
                mem = {n: c[n][:, :t] for n in ('phi', 'ids', 'V', 'Kc', 'Pf', 'B', 'log_alfa')}
                acc = capa._atender(phi_t, ids_t, Qc_t, c['Pf'][:, t:t + 1], c['B'][:, t:t + 1], mem, perm)
                acc.update(capa._repeticion_paso(c['claves'][:, :t], claves, c['B'][:, :t], c['B'][:, t],
                                                 c['log_alfa'][:, :t], beta_t[:, 0], self.racha[j]))
                self.racha[j] = acc['racha'][:, 0]
                h = capa._combinar(acc, h)
                c['phi'][:, t], c['ids'][:, t], c['Kc'][:, t] = phi_t[:, 0], ids_t[:, 0], Kc_t[:, 0]
                j += 1
        self.e_ult = e_t
        self.t += 1
        return m.head(m.ln_f(h))[:, -1]


def _frenos(lg, x, L0, pena_repeticion, ventana_pena, no_repetir_ngramas):
    """Pena de repeticion sobre las ultimas `ventana_pena` piezas y prohibicion de repetir n-gramas ya escritos."""
    B = x.shape[0]
    if pena_repeticion != 1.0:
        vis = torch.zeros_like(lg, dtype=torch.bool).scatter_(1, x[:, -ventana_pena:], True)
        lg = torch.where(vis, torch.where(lg > 0, lg / pena_repeticion, lg * pena_repeticion), lg)
    n = no_repetir_ngramas
    if n and x.shape[1] - L0 >= n:
        gen = x[:, L0:]
        if n == 1:
            lg = lg.scatter(1, gen, -float('inf'))
        else:
            grupos = gen.unfold(1, n, 1)                                                     # (B, G, n)
            coincide = (grupos[..., :-1] == gen[:, -(n - 1):].unsqueeze(1)).all(-1)          # (B, G)
            prohibidas = torch.zeros(B, lg.shape[-1], device=lg.device).scatter_add_(
                1, grupos[..., -1], coincide.float()) > 0
            lg = lg.masked_fill(prohibidas, -float('inf'))
    return lg


def _continuaciones_de_cita(x, V, n=4):
    """(B, V) bool: las piezas que, escritas ahora, cierran un grupo de n piezas que ya salio en x (la senal
    'vistos' del grupo mas largo, la que alimenta la racha): seguir una cita (o un bucle) en vez de escribir algo nuevo."""
    cuenta = torch.zeros(x.shape[0], V, device=x.device)
    if x.shape[1] < n:
        return cuenta > 0
    grupos = x.unfold(1, n, 1)                                                       # (B, G, n)
    coincide = (grupos[..., :-1] == x[:, x.shape[1] - (n - 1):].unsqueeze(1)).all(-1)   # (B, G)
    return cuenta.scatter_add_(1, grupos[..., -1], coincide.float()) > 0


def _conservar_cita(q, p, cita):
    """Reparte q (lo que dejaron la temperatura y los recortes) de modo que la masa de seguir una cita sea la del
    modelo a temperatura 1, p[cita]. Dentro de cada parte (citar / escribir algo nuevo) queda la forma de q.
    Si q dejo en cero una de las partes (top_k o top_p las recortaron), q no se toca."""
    masa_p = (p * cita).sum(-1, keepdim=True)
    masa_q = (q * cita).sum(-1, keepdim=True)
    ok = (masa_q > 0) & (masa_q < 1)
    escala = torch.where(cita, masa_p / masa_q.clamp(min=1e-30), (1 - masa_p) / (1 - masa_q).clamp(min=1e-30))
    return torch.where(ok, q * escala, q)


def _muestrear(lg, temperatura, top_k, g, top_p=1.0, cita=None):
    """cita: (B, V) bool o None. Si se da, la temperatura y los recortes solo eligen DENTRO de 'seguir la cita' y
    DENTRO de 'escribir algo nuevo'; cuanto se cita queda como a temperatura 1 (ver _conservar_cita)."""
    p1 = torch.softmax(lg, -1) if cita is not None else None
    lg = lg / max(temperatura, 1e-6)
    if top_k and top_k < lg.shape[-1]:
        corte = lg.topk(top_k, dim=-1).values[:, -1:]
        lg = lg.masked_fill(lg < corte, -float('inf'))
    if top_p < 1.0:
        orden, idx = lg.sort(dim=-1, descending=True)
        acumulada = torch.softmax(orden, -1).cumsum(-1)
        fuera = acumulada - torch.softmax(orden, -1) >= top_p        # siempre queda al menos la mas probable
        lg = lg.scatter(1, idx, orden.masked_fill(fuera, -float('inf')))
    prob = torch.softmax(lg, -1)
    if cita is not None:
        prob = _conservar_cita(prob, p1, cita)
    return torch.multinomial(prob.cpu(), 1, generator=g).to(lg.device)


@torch.no_grad()
def escribir(modelo, inicio, n_nuevos=200, temperatura=0.8, top_k=40, semilla=0, memoria_de_lo_ajeno=True,
             pena_repeticion=1.0, ventana_pena=64, no_repetir_ngramas=0, parar_en=None, top_p=1.0,
             devolver_logits=True, conservar_cita=True):
    """Escribe n_nuevos piezas despues de `inicio` (lote, largo) o (largo,). Por defecto con "memoria de lo ajeno":
    ASRN copia solo del texto de entrada, no de lo que el mismo escribio. parar_en: pieza que termina cada texto (se
    rellena con ella). top_p < 1: muestreo por nucleo. Devuelve (secuencias completas, logits de cada paso); con
    devolver_logits=False, (secuencias, None) sin guardar (lote, pasos, V) numeros.
    El modelo escribe tal como fue entrenado: no hay perillas que cambien la puerta al escribir (v85 tenia
    escala_vistos y ajuste_puerta). Cuanto copiar lo deciden la intensidad de Hawkes y la racha que la puerta aprendio.
    conservar_cita=True: la temperatura y top_k/top_p no cambian la probabilidad de SEGUIR una cita (cerrar un grupo de
    4 piezas que ya salio), que queda la del modelo a temperatura 1; solo afinan la eleccion dentro de 'seguir la cita'
    y dentro de 'escribir algo nuevo'. Sin esto, T < 1 agudiza la moda, seguir una cita suele serla, y las citas se
    alargan mas alla de lo que el modelo aprendio. Con temperatura 1 y sin recortes no cambia nada."""
    modelo = _base(modelo)
    estaba = modelo.training
    try:
        return _escribir(modelo, inicio, n_nuevos, temperatura, top_k, semilla, memoria_de_lo_ajeno, pena_repeticion,
                         ventana_pena, no_repetir_ngramas, parar_en, top_p, devolver_logits, conservar_cita)
    finally:
        modelo.train(estaba)


@torch.no_grad()
def _escribir(modelo, inicio, n_nuevos, temperatura, top_k, semilla, memoria_de_lo_ajeno, pena_repeticion,
              ventana_pena, no_repetir_ngramas, parar_en, top_p, devolver_logits, conservar_cita=True):
    modelo.eval()
    disp = next(modelo.parameters()).device
    g = torch.Generator(device='cpu').manual_seed(semilla)
    esc = _Escritor(modelo, memoria_de_lo_ajeno)
    x = inicio.to(disp)
    if x.dim() == 1:
        x = x.unsqueeze(0)
    L0 = x.shape[1]
    assert L0 >= 1, "hace falta al menos una pieza de inicio"
    lg = esc.inicio(x, capacidad=L0 + n_nuevos)
    pasos = []
    terminado = torch.zeros(x.shape[0], dtype=torch.bool, device=disp)
    for k in range(n_nuevos):
        lg = lg.float().clone()
        if devolver_logits:
            pasos.append(lg.cpu().clone())
        lg = _frenos(lg, x, L0, pena_repeticion, ventana_pena, no_repetir_ngramas)
        cita = _continuaciones_de_cita(x, lg.shape[-1], modelo.largos[0].vistos) if conservar_cita else None
        sig = _muestrear(lg, temperatura, top_k, g, top_p, cita)
        if parar_en is not None:
            sig = torch.where(terminado.unsqueeze(1), torch.full_like(sig, parar_en), sig)
            terminado = terminado | (sig[:, 0] == parar_en)
        x = torch.cat([x, sig], dim=1)
        if parar_en is not None and bool(terminado.all()):
            break
        if k < n_nuevos - 1:
            lg = esc.paso(sig[:, 0])
    if not devolver_logits:
        return x.cpu(), None
    return x.cpu(), (torch.stack(pasos, 1) if pasos else torch.zeros(x.shape[0], 0, modelo.config['V']))


# ----------------------------------------------------------------------------------------------------------------
# Guardar y cargar
# ----------------------------------------------------------------------------------------------------------------

def _guardar_atomico(obj, archivo):
    """Escribe a un archivo temporal y lo renombra: si se corta a la mitad, el archivo anterior queda sano."""
    carpeta = os.path.dirname(os.path.abspath(archivo))
    os.makedirs(carpeta, exist_ok=True)
    tmp = archivo + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, archivo)


def guardar(modelo, archivo):
    modelo = _base(modelo)
    _guardar_atomico({'config': modelo.config, 'pesos': modelo.state_dict()}, archivo)


def _leer(archivo, confiar=False):
    try:
        return torch.load(archivo, map_location='cpu', weights_only=True)
    except Exception as e:
        if not confiar:
            raise ValueError(f"{archivo}: no se pudo leer en modo seguro ({type(e).__name__}). Si el archivo es tuyo, "
                             "usa confiar=True (ejecuta codigo guardado en el archivo).") from e
        return torch.load(archivo, map_location='cpu', weights_only=False)


_NUEVOS_V87 = ('w_reloj', 'b_reloj', 'gamma', 'log_kappa', 'log_kappa_racha', 'u_hawkes', 'd_racha')


def _migrar_racha(pesos):
    """Los archivos de v86 guardaban la respuesta a la racha como valores por nodo ('u_racha'); v87 guarda sus
    incrementos ('d_racha'). La conversion es exacta: el modelo calcula lo mismo. Devuelve (pesos, nombres
    convertidos)."""
    viejos = [n for n in pesos if n.rsplit('.', 1)[-1] == 'u_racha']
    if not viejos:
        return pesos, []
    pesos = dict(pesos)
    for n in viejos:
        u = pesos.pop(n)
        pesos[n[:-len('u_racha')] + 'd_racha'] = torch.cat([u[:1], u[1:] - u[:-1]])
    return pesos, [n[:-len('u_racha')] + 'd_racha' for n in viejos]


def _cargar_pesos(modelo, pesos):
    """Carga pesos de v87, de v86 (convertidos con _migrar_racha) o de v83/v84/v85: a esos les faltan solo los
    parametros nuevos desde v86, que quedan en su valor inicial (neutro), asi que el modelo calcula exactamente lo
    mismo que en su version."""
    pesos, _ = _migrar_racha(pesos)
    faltan, sobran = modelo.load_state_dict(pesos, strict=False)
    raros = [n for n in faltan if n.rsplit('.', 1)[-1] not in _NUEVOS_V87]
    if sobran or raros:
        raise ValueError(f"pesos que no son de ASRN v83-v87: faltan {raros}, sobran {list(sobran)}")
    return modelo


def cargar(archivo, dispositivo=None, confiar=False):
    """Carga un modelo guardado con guardar() o entrenar() (v83, v84, v85, v86 o v87), o una corrida de la receta final guardada por
    experimento_secuencia_v82 (comparar_recetas_v63 con 'asrn3_final' / 'asrn3_mixtas_ctx_vistos_suf_norma').
    Lee en modo seguro; confiar=True solo para archivos propios que no se puedan leer asi."""
    r = _leer(archivo, confiar)
    if 'config' in r:
        c = dict(r['config'])
        m = ModeloASRN(c['V'], c['d'], c['n_capas'], c['largo_cada'], c['ff'], c['k'], init_profundo=False,
                       dropout=c.get('dropout', 0.0), **c['opciones_capa'])
        pesos = r['pesos']
    elif '_pesos' in r:
        kw = r['_config']['kw_lm29']
        receta_final = (r['_config'].get('tipo') == 'asrn3' and kw.get('norma_contexto_asrn3')
                        and kw.get('puerta_vistos_asrn3') and kw.get('sufijo_exacto_asrn3')
                        and kw.get('confirmar_contexto_asrn3') and kw.get('tablas_contexto_asrn3')
                        and kw.get('puerta_confianza_asrn3') and kw.get('llave_contexto_asrn3') == 1
                        and not kw.get('ff_extra_asrn3') and kw.get('ventana_causal_asrn3', True)
                        and kw.get('mirar_atras_asrn3', 1) == 1 and not kw.get('sesgo_reciente_asrn3')
                        and not kw.get('coherencia_asrn3') and not kw.get('acuerdo_asrn3')
                        and not kw.get('dos_puertas_asrn3'))
        if not receta_final:
            raise ValueError("Esta corrida no es de la receta final de ASRN: cargala con experimento_secuencia_v82.")
        m = ModeloASRN(kw['V'], kw['d'], kw['n_capas'], kw['largo_cada'], kw['ff'], kw.get('k', 4), init_profundo=False,
                       n_tablas=kw['n_tablas_asrn3'], n_bits=kw['n_bits_asrn3'], afin_oculto=kw['afin_oculto_asrn3'],
                       chunk=kw['chunk_asrn3'], tablas_contexto=kw['tablas_contexto_asrn3'],
                       confirmar=kw['confirmar_contexto_asrn3'], sufijo=kw['sufijo_exacto_asrn3'],
                       vistos=kw['puerta_vistos_asrn3'])
        pesos = r['_pesos']
    else:
        raise ValueError("Archivo sin pesos.")
    _cargar_pesos(m, pesos)
    return m.to(dispositivo or dev).eval()


# ----------------------------------------------------------------------------------------------------------------
# Entrenar
# ----------------------------------------------------------------------------------------------------------------

def _elegir_precision(precision, disp):
    if precision != 'auto':
        assert precision in ('fp32', 'bf16', 'fp16'), precision
        return precision
    if disp.type == 'cuda':
        return 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'
    return 'fp32'


def _autocast(precision, disp):
    tipo = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(precision)
    return torch.autocast(device_type=disp.type, dtype=tipo, enabled=tipo is not None)


def _preparar_datos(datos, V, largo, disp):
    """Tensor 1D de numeros de pieza (se revisa que esten en [0, V)). Si cabe con holgura, va a la GPU."""
    datos = torch.as_tensor(datos)
    if datos.dim() != 1 or datos.is_floating_point() or datos.dtype == torch.bool:
        raise ValueError(f"datos: hace falta un tensor 1D de numeros de pieza (llego {datos.dtype} {tuple(datos.shape)})")
    if datos.numel() <= largo + 1:
        raise ValueError(f"hacen falta mas de {largo + 1} piezas (hay {datos.numel()})")
    if datos.dtype not in (torch.int32, torch.int64):
        datos = datos.to(torch.int64)
    lo, hi = int(datos.min()), int(datos.max())
    if lo < 0 or hi >= V:
        raise ValueError(f"piezas fuera de [0, {V}): minimo {lo}, maximo {hi}")
    datos = datos.to(torch.int32)
    if disp.type == 'cuda' and datos.numel() * 4 < 2 ** 31:
        datos = datos.to(disp)
    return datos


def _lote(datos, largo, lote, g, disp):
    """Ventanas al azar de largo+1 piezas: x = las primeras largo, y = las mismas corridas una."""
    ini = torch.randint(0, datos.numel() - largo - 1 + 1, (lote,), generator=g)
    idx = (ini.unsqueeze(1) + torch.arange(largo + 1)).to(datos.device)
    w = datos[idx].to(disp, non_blocking=True).long()
    return w[:, :-1], w[:, 1:]


def _nombres_en_optimizador(modelo):
    """Nombres de los parametros en el orden en que crear_optimizador() los numera (matrices, luego el resto)."""
    con, sin = [], []
    for n, p in _base(modelo).named_parameters():
        if p.requires_grad:
            (con if p.dim() >= 2 else sin).append(n)
    return con + sin


def crear_optimizador(modelo, lr=1e-3, decaimiento=0.1, betas=(0.9, 0.95)):
    """AdamW; decaimiento solo en matrices (no en sesgos, normas ni vectores de la puerta)."""
    modelo = _base(modelo)
    con, sin = [], []
    for p in modelo.parameters():
        if p.requires_grad:
            (con if p.dim() >= 2 else sin).append(p)
    grupos = [{'params': con, 'weight_decay': decaimiento}, {'params': sin, 'weight_decay': 0.0}]
    extra = {}
    if next(modelo.parameters()).device.type == 'cuda':
        extra['fused'] = True
    try:
        return torch.optim.AdamW(grupos, lr=lr, betas=betas, **extra)
    except (RuntimeError, TypeError):
        return torch.optim.AdamW(grupos, lr=lr, betas=betas)


def tasa_aprendizaje(paso, lr, pasos, calentamiento, lr_min):
    """Subida lineal durante `calentamiento` pasos y despues bajada en coseno hasta lr_min en `pasos`."""
    if paso < calentamiento:
        return lr * (paso + 1) / calentamiento
    avance = min(1.0, (paso - calentamiento) / max(1, pasos - calentamiento))
    return lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * avance))


@torch.no_grad()
def evaluar(modelo, datos, largo=512, lote=16, max_lotes=50, precision='auto'):
    """Perdida media y perplejidad sobre ventanas seguidas (sin solaparse) desde el inicio de `datos`."""
    base = _base(modelo)
    disp = next(base.parameters()).device
    datos = _preparar_datos(datos, base.config['V'], largo, disp)
    precision = _elegir_precision(precision, disp)
    estaba = base.training
    base.eval()
    inicios = torch.arange(0, datos.numel() - largo - 1 + 1, largo)[:lote * max_lotes]
    total, n = 0.0, 0
    for i in range(0, inicios.numel(), lote):
        idx = (inicios[i:i + lote].unsqueeze(1) + torch.arange(largo + 1)).to(datos.device)
        w = datos[idx].to(disp).long()
        with _autocast(precision, disp):
            logits = base(w[:, :-1])
        total += F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), w[:, 1:].reshape(-1),
                                 reduction='sum').item()
        n += w[:, 1:].numel()
    base.train(estaba)
    perdida = total / max(n, 1)
    return {'perdida': perdida, 'perplejidad': math.exp(min(perdida, 50)), 'piezas': n}


def _estado(base, opt, escalador, paso, mejor_val, g, historial):
    return {'config': base.config, 'pesos': base.state_dict(), 'optimizador': opt.state_dict(),
            'escalador': escalador.state_dict(), 'paso': paso, 'mejor_val': mejor_val, 'azar': g.get_state(),
            'historial': historial, 'version': 'asrn_v87'}


def entrenar(modelo, datos, validacion=None, largo=512, lote=16, pasos=10000, lr=1e-3, lr_min=None,
             calentamiento=None, decaimiento=0.1, betas=(0.9, 0.95), recorte=1.0, acumular=1, precision='auto',
             compilar=False, evaluar_cada=500, lotes_eval=50, guardar_en=None, guardar_cada=1000, reanudar=None,
             semilla=0, registrar_cada=50, registro=print, max_saltos=20):
    """Entrena `modelo` (en su dispositivo) con ventanas al azar de `datos` (tensor 1D de numeros de pieza).

    Por paso: `acumular` lotes de `lote` ventanas de `largo` piezas. lr: calentamiento lineal (por defecto 2% de los
    pasos, maximo 2000) y coseno hasta lr_min (por defecto lr/10). precision: 'auto' (bf16 en GPU que lo soporta, fp16
    con escalado si no, fp32 en CPU), 'fp32', 'bf16' o 'fp16'. Un paso con perdida NaN/inf se salta (mas de
    `max_saltos` seguidos detiene todo). validacion: tensor 1D aparte, evaluado cada `evaluar_cada` pasos.
    guardar_en='modelo.pt': guarda cada `guardar_cada` pasos y al final (archivo que carga cargar() y que sirve para
    reanudar=), y el mejor en validacion en 'modelo.mejor.pt'. Ctrl+C guarda y termina. Devuelve el historial."""
    base = _base(modelo)
    disp = next(base.parameters()).device
    V = base.config['V']
    datos = _preparar_datos(datos, V, largo, disp)
    if validacion is not None:
        validacion = _preparar_datos(validacion, V, largo, disp)
    precision = _elegir_precision(precision, disp)
    if disp.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    lr_min = lr / 10 if lr_min is None else lr_min
    calentamiento = min(2000, max(1, pasos // 50)) if calentamiento is None else max(1, calentamiento)
    opt = crear_optimizador(base, lr, decaimiento, betas)
    escalador = torch.amp.GradScaler(disp.type, enabled=(precision == 'fp16'))
    g = torch.Generator(device='cpu').manual_seed(semilla)
    paso0, mejor_val, historial = 0, float('inf'), []
    if reanudar:
        r = _leer(reanudar)
        pesos, migrados = _migrar_racha(r['pesos'])
        base.load_state_dict(pesos)
        estado_opt = r['optimizador']
        if migrados:            # los momentos de AdamW de los valores por nodo no valen para los incrementos
            numero = {n: i for i, n in enumerate(_nombres_en_optimizador(base))}
            estado_opt = {**estado_opt, 'state': {i: st for i, st in estado_opt['state'].items()
                                                  if i not in {numero[n] for n in migrados}}}
        opt.load_state_dict(estado_opt)
        escalador.load_state_dict(r['escalador'])
        paso0, mejor_val, historial = r['paso'], r['mejor_val'], list(r.get('historial', []))
        g.set_state(r['azar'])
        registro(f"reanudando desde el paso {paso0} ({reanudar})")
    adelante = torch.compile(base) if compilar else base
    registro(f"ASRN v87: {base.num_parametros():,} parametros | {datos.numel():,} piezas | precision {precision} | "
             f"{lote * acumular * largo:,} piezas por paso | {disp}")

    def guardar_estado(archivo, paso_):
        if archivo:
            _guardar_atomico(_estado(base, opt, escalador, paso_, mejor_val, g, historial), archivo)

    mejor_archivo = None
    if guardar_en:
        raiz, ext = os.path.splitext(guardar_en)
        mejor_archivo = raiz + '.mejor' + (ext or '.pt')

    base.train()
    saltos, t0, piezas_vistas, suma, cuenta = 0, time.time(), 0, 0.0, 0
    paso = paso0
    try:
        while paso < pasos:
            lr_t = tasa_aprendizaje(paso, lr, pasos, calentamiento, lr_min)
            for grupo in opt.param_groups:
                grupo['lr'] = lr_t
            perdida = torch.zeros((), device=disp)
            for _ in range(acumular):
                x, y = _lote(datos, largo, lote, g, disp)
                with _autocast(precision, disp):
                    logits = adelante(x)
                p = F.cross_entropy(logits.float().reshape(-1, V), y.reshape(-1))
                escalador.scale(p / acumular).backward()
                perdida += p.detach() / acumular
            perdida = perdida.item()
            norma = float('nan')
            if math.isfinite(perdida):
                escalador.unscale_(opt)
                norma = float(torch.nn.utils.clip_grad_norm_(base.parameters(), recorte if recorte else float('inf')))
            # con fp16 el escalador ya salta los pasos con gradiente inf; en fp32/bf16 lo hacemos aqui
            if not math.isfinite(perdida) or (precision != 'fp16' and not math.isfinite(norma)):
                opt.zero_grad(set_to_none=True)
                saltos += 1
                registro(f"paso {paso}: perdida {perdida}, norma {norma}: salto el paso ({saltos} seguidos)")
                if saltos > max_saltos:
                    raise RuntimeError("demasiados pasos con NaN/inf seguidos: baja lr o revisa los datos")
                paso += 1
                continue
            saltos = 0
            escalador.step(opt)
            escalador.update()
            opt.zero_grad(set_to_none=True)
            paso += 1
            piezas_vistas += lote * acumular * largo
            suma, cuenta = suma + perdida, cuenta + 1

            if paso % registrar_cada == 0 or paso == pasos:
                dt = time.time() - t0
                fila = {'paso': paso, 'perdida': suma / cuenta, 'lr': lr_t, 'norma': norma,
                        'piezas_s': piezas_vistas / max(dt, 1e-9)}
                historial.append(fila)
                registro(f"paso {paso:>7} | perdida {fila['perdida']:.4f} | lr {lr_t:.2e} | norma {fila['norma']:.2f}"
                         f" | {fila['piezas_s']:,.0f} piezas/s")
                t0, piezas_vistas, suma, cuenta = time.time(), 0, 0.0, 0
            if validacion is not None and (paso % evaluar_cada == 0 or paso == pasos):
                ev = evaluar(base, validacion, largo, lote, lotes_eval, precision)
                historial.append({'paso': paso, 'val_perdida': ev['perdida'], 'val_perplejidad': ev['perplejidad']})
                nuevo = ev['perdida'] < mejor_val
                if nuevo:
                    mejor_val = ev['perdida']
                    if mejor_archivo:
                        guardar(base, mejor_archivo)
                registro(f"   validacion: perdida {ev['perdida']:.4f} | perplejidad {ev['perplejidad']:.2f}"
                         + ("  (mejor)" if nuevo else ""))
            if guardar_en and paso % guardar_cada == 0:
                guardar_estado(guardar_en, paso)
    except KeyboardInterrupt:
        registro(f"interrumpido en el paso {paso}" + (f": guardado en {guardar_en}" if guardar_en else ""))
    guardar_estado(guardar_en, paso)
    base.eval()
    return historial


# ----------------------------------------------------------------------------------------------------------------
# Linea de comandos
# ----------------------------------------------------------------------------------------------------------------

def leer_piezas(archivo):
    """Numeros de pieza desde .pt (tensor 1D), .bin/.u16 (uint16 crudo) o .u32/.i32 (int32 crudo)."""
    ext = os.path.splitext(archivo)[1].lower()
    if ext == '.pt':
        t = torch.load(archivo, map_location='cpu', weights_only=True)
        return torch.as_tensor(t).reshape(-1)
    tipo, tam = {'.bin': (torch.uint16, 2), '.u16': (torch.uint16, 2),
                 '.u32': (torch.int32, 4), '.i32': (torch.int32, 4)}[ext]
    n = os.path.getsize(archivo) // tam
    return torch.from_file(archivo, shared=False, size=n, dtype=tipo).to(torch.int32)


def _principal(args=None):
    import argparse
    a = argparse.ArgumentParser(description="Entrenar un modelo ASRN v87 con numeros de pieza ya tokenizados.")
    a.add_argument('--datos', required=True, help='piezas de entrenamiento (.pt, .bin uint16, .i32)')
    a.add_argument('--validacion', help='piezas de validacion; si no se da, se aparta --fraccion_val del final')
    a.add_argument('--fraccion_val', type=float, default=0.01)
    a.add_argument('--V', type=int, required=True, help='tamano del vocabulario')
    a.add_argument('--d', type=int, default=256)
    a.add_argument('--capas', type=int, default=8)
    a.add_argument('--largo_cada', type=int, default=1)
    a.add_argument('--dropout', type=float, default=0.0)
    a.add_argument('--checkpoint', action='store_true', help='menos memoria, algo mas lento')
    a.add_argument('--largo', type=int, default=512)
    a.add_argument('--lote', type=int, default=16)
    a.add_argument('--acumular', type=int, default=1)
    a.add_argument('--pasos', type=int, default=20000)
    a.add_argument('--lr', type=float, default=1e-3)
    a.add_argument('--calentamiento', type=int)
    a.add_argument('--decaimiento', type=float, default=0.1)
    a.add_argument('--precision', default='auto', choices=['auto', 'fp32', 'bf16', 'fp16'])
    a.add_argument('--compilar', action='store_true')
    a.add_argument('--evaluar_cada', type=int, default=500)
    a.add_argument('--guardar', default='modelo.pt')
    a.add_argument('--guardar_cada', type=int, default=1000)
    a.add_argument('--reanudar', help='archivo guardado por entrenar() para seguir donde quedo')
    a.add_argument('--semilla', type=int, default=0)
    o = a.parse_args(args)

    datos = leer_piezas(o.datos)
    if o.validacion:
        val = leer_piezas(o.validacion)
    else:
        corte = int(datos.numel() * (1 - o.fraccion_val))
        datos, val = datos[:corte], datos[corte:]
        if val.numel() <= o.largo + 1:
            val = None
    if o.reanudar:
        modelo = cargar(o.reanudar)
    else:
        modelo = crear_modelo(o.V, d=o.d, n_capas=o.capas, largo_cada=o.largo_cada, semilla=o.semilla,
                              dropout=o.dropout)
    modelo.checkpoint = o.checkpoint
    modelo.to(dev)
    return entrenar(modelo, datos, validacion=val, largo=o.largo, lote=o.lote, pasos=o.pasos, lr=o.lr,
                    calentamiento=o.calentamiento, decaimiento=o.decaimiento, acumular=o.acumular,
                    precision=o.precision, compilar=o.compilar, evaluar_cada=o.evaluar_cada, guardar_en=o.guardar,
                    guardar_cada=o.guardar_cada, reanudar=o.reanudar, semilla=o.semilla)


if __name__ == '__main__':
    _principal()
