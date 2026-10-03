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
"""ASRN v85 -- Adaptive Sparse Recurrence Network.

Modelo de lenguaje con la capa ASRN (receta final) y lo necesario para entrenarlo y hacerlo escribir:
  - CapaASRN, ModeloASRN, crear_modelo: la capa y el modelo (firmas por numero de pieza: exactas en cualquier
    dispositivo y tamano de lote)
  - entrenar(): AdamW, calentamiento + coseno, bf16/fp16, acumulacion, recorte, salto de pasos con NaN, validacion,
    guardado del mejor, reanudar exacto, Ctrl+C guarda. evaluar(): perdida y perplejidad
  - escribir(): escritura rapida con "memoria de lo ajeno" y la senal "ya salio" a la mitad (escala_vistos=0.5), para
    que copie del texto de entrada lo mismo que el texto real; top_k, top_p, frenos opcionales
  - guardar() / cargar(): guardado atomico, carga segura; carga modelos de v83/v84 y corridas de la receta final de v82
  - linea de comandos: python asrn_v85.py --datos piezas.pt --V 8000 --guardar celeste.pt

Uso:
    import asrn_v85 as asrn
    modelo = asrn.crear_modelo(V=8000, d=64, n_capas=2)          # modelo de lenguaje con ASRN
    logits = modelo(x)                                            # x: (lote, largo) numeros de pieza
    asrn.entrenar(modelo, piezas, validacion=piezas_val, guardar_en='celeste.pt')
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
    """Cuantas piezas seguidas coinciden, empezando por la primera (a y b: (..., K), se difunden)."""
    sigue = a[..., 0] == b[..., 0]
    largo = sigue.long()
    for j in range(1, a.shape[-1]):
        sigue = sigue & (a[..., j] == b[..., j])
        largo = largo + sigue.long()
    return largo


class _PesoPorLargo(torch.autograd.Function):
    """w[largo], con la vuelta hecha por conteo (bincount): rapida en GPU aunque haya millones de posiciones."""

    @staticmethod
    def forward(ctx, largo, w):
        ctx.save_for_backward(largo)
        ctx.n, ctx.tipo = w.shape[0], w.dtype
        return w[largo]

    @staticmethod
    def backward(ctx, g):
        (largo,) = ctx.saved_tensors
        gw = torch.bincount(largo.reshape(-1), weights=g.reshape(-1).float(), minlength=ctx.n)
        return None, gw.to(ctx.tipo)


def _sumar_tablas(x, tablas):
    """Suma sobre la dimension 1 en el orden de `tablas` (igual que tabla por tabla). unbind: la vuelta es una sola
    pila, no un tensor de ceros del tamano completo por tabla como con x[:, t]."""
    partes = x.unbind(1)
    s = torch.zeros_like(partes[0])
    for t in tablas:
        s = s + partes[t]
    return s


def firmas_de_piezas(piezas):
    """Firma de cada pieza para la coincidencia exacta y los 'vistos': su propio numero. Solo importa que piezas
    iguales den firmas iguales y distintas den distintas, y asi es exacto en cualquier dispositivo y tamano de lote."""
    return piezas.to(torch.float32)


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
                 sufijo=4, vistos=4, dropout=0.0):
        super().__init__()
        assert 0 < tablas_contexto < n_tablas
        self.n_tablas, self.n_bits, self.chunk, self.mirar_atras = n_tablas, n_bits, chunk, 1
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
        self.escala_vistos, self.ajuste_puerta = 1.0, 0.0   # solo las cambia escribir(); al entrenar valen 1 y 0

    # --- lo que entra a la busqueda ---------------------------------------------------------------------------

    def _firma(self, E):
        """Firma desde el vector (v83): un numero por palabra (E . r), en 32 bits. Solo si no hay numeros de pieza."""
        with torch.autocast(device_type=E.device.type, enabled=False):
            return E.float() @ self.r_firma.float()

    def _firmas_previas(self, sig):
        """(B, L, sufijo) firmas de las palabras ANTERIORES de cada posicion (NaN antes del inicio)."""
        return torch.stack([F.pad(sig, (j, 0), value=float('nan'))[:, :sig.shape[1]]
                            for j in range(1, self.sufijo + 1)], dim=-1)

    def _phi(self, E, relleno=None):
        """Salida del hash de todas las tablas: primero las de palabra sola, despues las de contexto."""
        rel = relleno or (lambda t: t)
        llave = torch.cat([E, F.pad(E, (0, 0, 1, 0))[:, :E.shape[1]]], dim=-1)   # [palabra, palabra anterior]
        return torch.cat([self.afin_palabra(rel(E)), self.afin_contexto(rel(llave))], dim=-1)

    def _qk(self, h):
        """Confirmacion con contexto, desde el estado normalizado."""
        hh = self.ln_ctx(h)
        return self.cq(hh), self.ck(hh)

    def _peso_sufijo(self, largo):
        return _PesoPorLargo.apply(largo, self.w_sufijo)

    def _claves_vistos(self, sig):
        """Claves (64 bits) de los grupos de 1..vistos palabras que terminan en cada posicion."""
        with torch.autocast(device_type=sig.device.type, enabled=False):
            s = sig.double()
            L = s.shape[1]
            clave, claves = torch.zeros_like(s), []
            for n in range(self.vistos):
                clave = clave + F.pad(s, (n, 0), value=float('nan'))[:, :L] * self.c_vistos[n]
                claves.append(clave)
            return claves

    def _vistos(self, sig):
        """(B, L, vistos): 1.0 si el grupo de 1, 2, ... palabras que termina en t ya salio antes."""
        with torch.no_grad():
            out = []
            for clave in self._claves_vistos(sig):
                orden = torch.argsort(clave, dim=-1, stable=True)
                ks = torch.gather(clave, 1, orden)
                rep = F.pad(ks[:, 1:] == ks[:, :-1], (1, 0), value=False)
                out.append(torch.zeros_like(rep).scatter(1, orden, rep))
            return torch.stack(out, -1).float()

    # --- entrenamiento y evaluacion: todas las tablas a la vez --------------------------------------------------

    def _acumular(self, E, h, sig):
        B, L, d = h.shape
        T, nb, cf = self.n_tablas, self.n_bits, self.confirmar
        chunk, mirar_atras = self.chunk, self.mirar_atras
        n_pad = (-L) % chunk
        Lp = L + n_pad
        BT = B * T
        n_bloques = Lp // chunk
        dv = h.device
        idx_real = torch.arange(L, device=dv)
        idx_full = F.pad(idx_real, (0, n_pad), value=-1) if n_pad else idx_real

        def relleno(t):
            return F.pad(t, (0, 0, 0, n_pad)) if n_pad else t

        phi = self._phi(E, relleno)
        Qc, Kc = self._qk(h)
        Vh = relleno(self.v(F.pad(E, (0, 0, 0, 1))[:, 1:, :]))
        Qc, Kc = relleno(Qc), relleno(Kc)
        Pf = relleno(self._firmas_previas(sig))

        ids = ((phi.detach().view(B, Lp, T, nb) > 0).long() * self.pot).sum(-1).transpose(1, 2).reshape(BT, Lp)
        orden = ids.argsort(dim=-1, stable=True)
        inv = torch.empty_like(orden).scatter_(1, orden, torch.arange(Lp, device=dv).expand(BT, -1))

        def orden_por(x):
            k = x.size(-1)
            return torch.gather(x.unsqueeze(1).expand(B, T, Lp, k), 2,
                                orden.view(B, T, Lp, 1).expand(B, T, Lp, k)).view(BT, n_bloques, chunk, k)

        def desplazar4(x, despl):
            if despl == 0:
                return x
            return F.pad(x, (0, 0, 0, 0, despl, 0))[:, :n_bloques]

        def desplazar3(x, despl, valor):
            if despl == 0:
                return x
            return F.pad(x, (0, 0, despl, 0), value=valor)[:, :n_bloques]

        despls = range(mirar_atras, -1, -1)

        def llaves(x_b):          # el bloque de cada pregunta y los `mirar_atras` anteriores, uno detras del otro
            return torch.cat([desplazar4(x_b, dz) for dz in despls], dim=2)

        Phi_b, Pf_b = orden_por(phi), orden_por(Pf)
        Phi_cat, Pf_cat = llaves(Phi_b), llaves(Pf_b)
        V_cat, Kc_cat = llaves(orden_por(Vh)), llaves(orden_por(Kc))
        Qc_b = orden_por(Qc)

        ids_b = torch.gather(ids, 1, orden).view(BT, n_bloques, chunk)
        idx_b = torch.gather(idx_full.unsqueeze(0).expand(BT, -1), 1, orden).view(BT, n_bloques, chunk)
        ids_cat = torch.cat([desplazar3(ids_b, dz, -2) for dz in despls], dim=2)
        idx_cat = torch.cat([desplazar3(idx_b, dz, -1) for dz in despls], dim=2)
        pos_b = torch.arange(Lp, device=dv).view(1, n_bloques, chunk).expand(BT, -1, -1)
        pos_cat = torch.cat([desplazar3(pos_b, dz, -10 ** 9) for dz in despls], dim=2)

        sc = torch.einsum('bnqd,bnkd->bnqk', Phi_b, Phi_cat) / self.temperatura
        sc = sc + torch.einsum('bnqd,bnkd->bnqk', Qc_b, Kc_cat) * cf ** -0.5
        sc = sc + self._peso_sufijo(_largo_seguido(Pf_b.unsqueeze(3), Pf_cat.unsqueeze(2)))
        mismo = ids_b.unsqueeze(-1) == ids_cat.unsqueeze(-2)
        causal = idx_cat.unsqueeze(-2) < idx_b.unsqueeze(-1)
        real = idx_cat.unsqueeze(-2) >= 0
        valido = mismo & causal & real
        valido = valido & (pos_cat.unsqueeze(-2) >= pos_b.unsqueeze(-1) - chunk * mirar_atras)
        sc = sc.masked_fill(~valido, _prohibido(sc.dtype))
        hay_b = valido.any(-1, keepdim=True)
        att = torch.softmax(sc, dim=-1) * hay_b
        out_b = torch.einsum('bnqk,bnkd->bnqd', att, V_cat)

        def desordenar(x):          # (BT, n_bloques, chunk, k) por casillero -> (B, T, Lp, k) en orden original
            k = x.shape[-1]
            return torch.gather(x.reshape(BT, Lp, k), 1, inv.unsqueeze(-1).expand(-1, -1, k)).view(B, T, Lp, k)

        out_t = desordenar(out_b)
        senal = desordenar(torch.cat([hay_b.float(), sc.detach().amax(-1, keepdim=True).float(),
                                      att.detach().amax(-1, keepdim=True).float()], dim=-1))
        hay_t, sc_max, pico_t = senal[..., 0:1], senal[..., 1:2], senal[..., 2:3]

        todas, de_ctx = range(T), range(T - self.tablas_contexto, T)
        mejor = torch.where(hay_t > 0, sc_max, torch.full_like(sc_max, _PROHIBIDO)).amax(1).clamp(min=_PROHIBIDO)
        return {'salida': _sumar_tablas(out_t, todas), 'peso_total': _sumar_tablas(hay_t, todas), 'mejor': mejor,
                'pico': _sumar_tablas(pico_t * hay_t, todas), 'peso_ctx': _sumar_tablas(hay_t, de_ctx)}

    def _combinar(self, acc, h):
        """Promedio entre tablas, puerta y aporte (igual para entrenar y para escribir)."""
        L = h.shape[1]
        salida, peso_total = acc['salida'], acc['peso_total']
        salida = (salida / peso_total.clamp(min=1))[:, :L]
        pt = peso_total.detach()[:, :L]
        senales = torch.cat([pt / self.n_tablas,
                             torch.where(pt > 0, acc['mejor'][:, :L], torch.zeros_like(pt)),
                             acc['pico'][:, :L] / pt.clamp(min=1),
                             acc['peso_ctx'].detach()[:, :L] / self.tablas_contexto], dim=-1)
        logit = self.g(h) + self.g_conf(senales)
        if self.ajuste_puerta:
            logit = logit - self.ajuste_puerta
        w_vistos = self.w_vistos if self.escala_vistos == 1.0 else self.w_vistos * self.escala_vistos
        logit = logit + (acc['vistos'][:, :L].to(logit.dtype) * w_vistos.to(logit.dtype)).sum(-1, keepdim=True)
        puerta = torch.sigmoid(logit)
        return h + puerta * self.drop(self.o(salida))

    def forward(self, E, h, piezas=None):
        sig = self._firma(E) if piezas is None else firmas_de_piezas(piezas)
        acc = self._acumular(E, h, sig)
        acc['vistos'] = self._vistos(sig)
        return self._combinar(acc, h)

    # --- escritura: una pregunta contra toda la memoria --------------------------------------------------------

    def _ids(self, phi):
        return torch.stack([((phi[..., t * self.n_bits:(t + 1) * self.n_bits] > 0).long() * self.pot).sum(-1)
                            for t in range(self.n_tablas)], dim=-1)

    def _caracteristicas(self, E, h):
        phi = self._phi(E)
        V = self.v(F.pad(E, (0, 0, 0, 1))[:, 1:, :])
        Qc, Kc = self._qk(h)
        return phi, self._ids(phi), V, Qc, Kc

    def _atender(self, phi_q, ids_q, pos_q, Qc_q, phi_k, ids_k, V_k, pos_k, Kc_k, perm_k, Pf_q, Pf_k):
        """Preguntas (B, Q, .) en pos_q contra la memoria (B, K, .) en pos_k. En cada casillero, las W
        apariciones anteriores mas recientes. perm_k: (B, K) llaves permitidas (None = todas).
        Todas las tablas a la vez: (B, Q, tablas, K)."""
        W = self.chunk * self.mirar_atras
        base_sc = torch.einsum('bqp,bkp->bqk', phi_q, phi_k) / self.temperatura
        base_sc = base_sc + torch.einsum('bqp,bkp->bqk', Qc_q, Kc_k) * self.confirmar ** -0.5
        base_sc = base_sc + self._peso_sufijo(_largo_seguido(Pf_q.unsqueeze(2), Pf_k.unsqueeze(1)))
        valido = ids_q.unsqueeze(-1) == ids_k.transpose(1, 2).unsqueeze(1)                     # (B, Q, T, K)
        valido = valido & (pos_k.view(1, 1, 1, -1) < pos_q.view(1, -1, 1, 1))
        if perm_k is not None:
            valido = valido & perm_k[:, None, None, :]
        cs = valido.cumsum(-1)
        valido = valido & (cs[..., -1:] - cs + valido <= W)               # a lo sumo W llaves, las mas recientes
        sc = base_sc.unsqueeze(2).masked_fill(~valido, _prohibido(base_sc.dtype))
        hay = valido.any(-1, keepdim=True)
        att = torch.softmax(sc, dim=-1) * hay
        hay = hay.to(V_k.dtype)
        out = torch.einsum('bqtk,bkd->bqtd', att, V_k)
        sc_max = sc.detach().amax(-1, keepdim=True)
        mejor = torch.where(hay > 0, sc_max, torch.full_like(sc_max, _PROHIBIDO)).amax(2).clamp(min=_PROHIBIDO)
        todas, de_ctx = range(self.n_tablas), range(self.n_tablas - self.tablas_contexto, self.n_tablas)
        return {'salida': _sumar_tablas(out.transpose(1, 2), todas),
                'peso_total': _sumar_tablas(hay.transpose(1, 2), todas),
                'mejor': mejor.to(V_k.dtype),
                'pico': _sumar_tablas((att.detach().amax(-1, keepdim=True) * hay).transpose(1, 2), todas),
                'peso_ctx': _sumar_tablas(hay.transpose(1, 2), de_ctx)}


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
        self.buf, self.cache = [], []
        for i, blq in enumerate(m.bloques):
            u = blq.ln1(h)
            self.buf.append(F.pad(u, (0, 0, blq.k - 1, 0))[:, u.shape[1]:])
            h = blq(h)
            if i in m.pos_largo:
                capa = m.largos[j]
                phi, ids, V, Qc, Kc = capa._caracteristicas(E, h)
                self.cache.append({n: self._reservar(x, self.cap) for n, x in (
                    ('phi', phi), ('ids', ids), ('V', V), ('Kc', Kc), ('Pf', capa._firmas_previas(sig)),
                    ('claves', torch.stack(capa._claves_vistos(sig), -1)))})
                h = capa(E, h, x0)
                j += 1
        return m.head(m.ln_f(h[:, -1:]))[:, -1]

    @torch.no_grad()
    def paso(self, pieza):
        m = self.m
        if self.t >= self.cap:
            self._crecer()
        t = self.t
        e_t = m.emb(pieza.view(-1, 1))
        B = e_t.shape[0]
        self.sig[:, t] = firmas_de_piezas(pieza.view(-1))
        dv = e_t.device
        pos_q, pos_k = torch.tensor([t], device=dv), torch.arange(t, device=dv)
        perm = (pos_k + 1 < self.L0).unsqueeze(0).expand(B, -1) if self.ajeno else None
        nan = torch.full((B,), float('nan'), device=dv)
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
                phi_t = capa._phi(torch.cat([self.e_ult, e_t], 1))[:, -1:]
                ids_t = capa._ids(phi_t)
                Qc_t, Kc_t = capa._qk(h)
                # firmas previas y claves de 'vistos' de la posicion t: las mismas cuentas que para el texto entero
                c['Pf'][:, t] = torch.stack([self.sig[:, t - k] if t - k >= 0 else nan
                                             for k in range(1, capa.sufijo + 1)], -1)
                clave, claves = torch.zeros(B, dtype=torch.float64, device=dv), []
                for n in range(capa.vistos):
                    s = self.sig[:, t - n] if t - n >= 0 else nan
                    clave = clave + s.double() * capa.c_vistos[n]
                    claves.append(clave)
                claves = torch.stack(claves, -1)
                c['claves'][:, t] = claves
                acc = capa._atender(phi_t, ids_t, pos_q, Qc_t, c['phi'][:, :t], c['ids'][:, :t], c['V'][:, :t],
                                    pos_k, c['Kc'][:, :t], perm, c['Pf'][:, t:t + 1], c['Pf'][:, :t])
                acc['vistos'] = (c['claves'][:, :t] == claves.unsqueeze(1)).any(1).float().unsqueeze(1)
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


def _muestrear(lg, temperatura, top_k, g, top_p=1.0):
    lg = lg / max(temperatura, 1e-6)
    if top_k and top_k < lg.shape[-1]:
        corte = lg.topk(top_k, dim=-1).values[:, -1:]
        lg = lg.masked_fill(lg < corte, -float('inf'))
    if top_p < 1.0:
        orden, idx = lg.sort(dim=-1, descending=True)
        acumulada = torch.softmax(orden, -1).cumsum(-1)
        fuera = acumulada - torch.softmax(orden, -1) >= top_p        # siempre queda al menos la mas probable
        lg = lg.scatter(1, idx, orden.masked_fill(fuera, -float('inf')))
    prob = torch.softmax(lg, -1).cpu()
    return torch.multinomial(prob, 1, generator=g).to(lg.device)


@torch.no_grad()
def escribir(modelo, inicio, n_nuevos=200, temperatura=0.8, top_k=40, semilla=0, memoria_de_lo_ajeno=True,
             pena_repeticion=1.0, ventana_pena=64, no_repetir_ngramas=0, parar_en=None, top_p=1.0,
             devolver_logits=True, escala_vistos=0.5, ajuste_puerta=0.0):
    """Escribe n_nuevos piezas despues de `inicio` (lote, largo) o (largo,). Por defecto con "memoria de lo ajeno":
    ASRN copia solo del texto de entrada, no de lo que el mismo escribio (sin eso cae en ciclos). parar_en: pieza que
    termina cada texto (se rellena con ella). top_p < 1: muestreo por nucleo. Devuelve (secuencias completas, logits
    de cada paso); con devolver_logits=False, (secuencias, None) sin guardar (lote, pasos, V) numeros.
    escala_vistos: cuanto empuja la senal "ya salio" a la puerta mientras escribe (0.5 por defecto: con 1.0 el modelo
    cita el texto de entrada ~3 veces mas que el texto real; con 0.5, igual que el texto real, tambien en citas largas).
    ajuste_puerta: se le resta a la puerta mientras escribe (otra forma de copiar menos; 0 por defecto). Al terminar,
    el modelo queda como estaba."""
    modelo = _base(modelo)
    estaba = modelo.training
    capas = list(modelo.largos)
    for c in capas:
        c.escala_vistos, c.ajuste_puerta = escala_vistos, ajuste_puerta
    try:
        return _escribir(modelo, inicio, n_nuevos, temperatura, top_k, semilla, memoria_de_lo_ajeno, pena_repeticion,
                         ventana_pena, no_repetir_ngramas, parar_en, top_p, devolver_logits)
    finally:
        for c in capas:
            c.escala_vistos, c.ajuste_puerta = 1.0, 0.0
        modelo.train(estaba)


@torch.no_grad()
def _escribir(modelo, inicio, n_nuevos, temperatura, top_k, semilla, memoria_de_lo_ajeno, pena_repeticion,
              ventana_pena, no_repetir_ngramas, parar_en, top_p, devolver_logits):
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
        sig = _muestrear(lg, temperatura, top_k, g, top_p)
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


def cargar(archivo, dispositivo=None, confiar=False):
    """Carga un modelo guardado con guardar() o entrenar() (v83, v84 o v85), o una corrida de la receta final guardada por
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
    m.load_state_dict(pesos)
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
            'historial': historial, 'version': 'asrn_v85'}


def entrenar(modelo, datos, validacion=None, largo=512, lote=16, pasos=10000, lr=1e-3, lr_min=None,
             calentamiento=None, decaimiento=0.1, betas=(0.9, 0.95), recorte=1.0, acumular=1, precision='auto',
             compilar=False, evaluar_cada=500, lotes_eval=50, guardar_en=None, guardar_cada=1000, reanudar=None,
             semilla=0, registrar_cada=50, registro=print, max_saltos=20):
    """Entrena `modelo` (en su dispositivo) con ventanas al azar de `datos` (tensor 1D de numeros de pieza).

    Por paso: `acumular` lotes de `lote` ventanas de `largo` piezas. lr: calentamiento lineal (por defecto 2% de los
    pasos, maximo 2000) y coseno hasta lr_min (por defecto lr/10). precision: 'auto' (bf16 en GPU que lo soporta, fp16
    con escalado si no, fp32 en CPU), 'fp32', 'bf16' o 'fp16'. Un paso con perdida NaN/inf se salta (mas de
    `max_saltos` seguidos detiene todo). validacion: tensor 1D aparte, evaluado cada `evaluar_cada` pasos.
    guardar_en='celeste.pt': guarda cada `guardar_cada` pasos y al final (archivo que carga cargar() y que sirve para
    reanudar=), y el mejor en validacion en 'celeste.mejor.pt'. Ctrl+C guarda y termina. Devuelve el historial."""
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
        base.load_state_dict(r['pesos'])
        opt.load_state_dict(r['optimizador'])
        escalador.load_state_dict(r['escalador'])
        paso0, mejor_val, historial = r['paso'], r['mejor_val'], list(r.get('historial', []))
        g.set_state(r['azar'])
        registro(f"reanudando desde el paso {paso0} ({reanudar})")
    adelante = torch.compile(base) if compilar else base
    registro(f"ASRN v85: {base.num_parametros():,} parametros | {datos.numel():,} piezas | precision {precision} | "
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
    a = argparse.ArgumentParser(description="Entrenar un modelo ASRN v85 con numeros de pieza ya tokenizados.")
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
    a.add_argument('--guardar', default='celeste.pt')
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
