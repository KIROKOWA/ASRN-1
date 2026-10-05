# Copyright 2026 Alexis Calvario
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
"""Velocidad de la capa ASRN en GPU: antes y ahora, en la misma maquina y la misma sesion. Correr con:
    python medir_velocidad_v89.py [--rapido] [--json velocidad.json]

  1. Mismas cuentas: la version anterior (copiada abajo) y la de ahora dan la misma salida en la GPU (salvo el
     redondeo)
  2. Una capa (d = 512, lote 1): tiempo de ida y vuelta segun el largo, antes y ahora
  3. Modelo de ~50 millones (32 768 piezas por paso, bf16): piezas por segundo, antes y ahora
  4. Donde se va el tiempo: cada parte de la capa por separado, cuantos kernels (programas de GPU) lanza una ida y
     vuelta, si la CPU tiene que esperar a la GPU (sincronizaciones) y los kernels que mas tardan
  5. El paso de entrenamiento entero por partes, con el lote completo (vocabulario y perdida, bloques locales, capas
     ASRN y cada parte de ellas, AdamW) y el del Transformer; con PyTorch >= 2.14, tambien con torch.compile en las
     partes chicas de la capa
Con CUDA Graph (asrn.PasoGrafado): el paso entero grabado, sin que Python lance kernel por kernel. Se mide tambien
para el Transformer de referencia (el mismo de pruebas_gpu_a100.ipynb), para comparar en igualdad.
Sin GPU corre en CPU con tamanos chicos (solo para revisar el script; sus numeros no sirven)."""
import contextlib
import json
import os
import statistics
import sys
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asrn_v89 as asrn
import rivales_lineales as rivales

RAPIDO = '--rapido' in sys.argv
GPU = torch.cuda.is_available()
disp = torch.device('cuda' if GPU else 'cpu')
resultado = {}


# ----------------------------------------------------------------------------------------------------------------
# La version anterior (commit d809249), solo para comparar: las piezas que cambiaron, tal como estaban
# ----------------------------------------------------------------------------------------------------------------

def _largo_seguido_antes(a, b):
    sigue = a[..., 0] == b[..., 0]
    largo = sigue.long()
    for j in range(1, a.shape[-1]):
        sigue = sigue & (a[..., j] == b[..., j])
        largo = largo + sigue.long()
    return largo


class _PesoPorLargoAntes(torch.autograd.Function):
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


class CapaAntes(asrn.CapaASRN):
    """La capa con el codigo anterior: casilleros en 64 bits, desordenar con scatter, el escaneo derivado paso a
    paso por autograd y la vuelta de w[i] con sumas atomicas. Mismos parametros y mismas cuentas."""

    def _peso_sufijo(self, largo):
        return _PesoPorLargoAntes.apply(largo, self.w_sufijo)

    def _respuesta_racha(self, racha):
        x = (torch.log1p(racha) / self.racha_paso).clamp(max=self.d_racha.shape[0] - 1)
        i = x.detach().floor().long().clamp(max=self.d_racha.shape[0] - 2)
        return self.u_racha[i] + (x - i) * self.d_racha[1:][i]

    def _ids(self, phi):
        bits = phi.reshape(*phi.shape[:-1], self.n_tablas, self.n_bits) > 0
        return (bits.long() * self.pot).sum(-1)

    def _repeticion(self, sig, beta, Bt, log_alfa):
        with _escaneo_antes():
            return super()._repeticion(sig, beta, Bt, log_alfa)

    def _acumular(self, E, Qc, Kc, Bt, log_alfa, sig):
        B, L, _ = E.shape
        T, C, cf = self.n_tablas, self.chunk, self.confirmar
        n_pad = (-L) % C
        R = (L + n_pad) // C + 1
        BT = B * T
        dv = E.device
        phi = self._phi(E)
        ids = self._ids(phi.detach()).transpose(1, 2).reshape(BT, L)
        orden = ids.argsort(dim=-1, stable=True)
        nulo = B * L
        fuente = F.pad(orden + torch.arange(0, nulo, L, device=dv).repeat_interleave(T).unsqueeze(1),
                       (C, n_pad), value=nulo)
        real = fuente != nulo
        ids_o = F.pad(torch.gather(ids, 1, orden), (C, n_pad), value=-1)

        def ordenar(x):
            k = x.shape[-1]
            return torch.cat([x.reshape(nulo, k), x.new_zeros(1, k)]).index_select(0, fuente.view(-1)).view(BT, -1, k)

        def preguntas(x):
            return x.reshape(BT * R, C, *x.shape[2:])[1:]

        def llaves(x):
            return x.reshape(BT * R * C, *x.shape[2:]).unfold(0, 2 * C, C).movedim(-1, 1)

        def desordenar(x):
            k = x.shape[-1]
            x = F.pad(x.reshape(-1, k), (0, 0, C, 0)).view(BT, R * C, k)[:, C:C + L]
            return torch.zeros_like(x).scatter(1, orden.unsqueeze(-1).expand(-1, -1, k), x).view(B, T, L, k)

        phi_o, V_o = ordenar(phi), ordenar(self._valores(E))
        Qc_o, Kc_o, Pf_o = ordenar(Qc), ordenar(Kc), ordenar(asrn._anteriores(sig, self.sufijo))
        sc = torch.bmm(preguntas(phi_o), llaves(phi_o).transpose(1, 2)) / self.temperatura
        sc = sc + torch.bmm(preguntas(Qc_o), llaves(Kc_o).transpose(1, 2)) * cf ** -0.5
        sc = sc + self._peso_sufijo(_largo_seguido_antes(preguntas(Pf_o).unsqueeze(2), llaves(Pf_o).unsqueeze(1)))
        tasa = (self.gamma / C).repeat(B).unsqueeze(1)
        B_o = ordenar(Bt.unsqueeze(-1)).squeeze(-1)
        llave = ordenar(log_alfa.unsqueeze(-1)).squeeze(-1) + tasa * B_o
        sc = sc + llaves(llave).unsqueeze(1) - preguntas(tasa * B_o).unsqueeze(2)
        i = torch.arange(C, device=dv).unsqueeze(1)
        j = torch.arange(2 * C, device=dv)
        anteriores = (j >= i) & (j < C + i)
        valido = (preguntas(ids_o).unsqueeze(2) == llaves(ids_o).unsqueeze(1)) & llaves(real).unsqueeze(1) & anteriores
        sc = sc.masked_fill(~valido, asrn._prohibido(sc.dtype))
        hay = valido.any(-1, keepdim=True)
        att = torch.softmax(sc, dim=-1) * hay
        out = torch.bmm(att, llaves(V_o))
        out_t = desordenar(out)
        senal = desordenar(torch.cat([hay.float(), sc.detach().amax(-1, keepdim=True).float(),
                                      att.detach().amax(-1, keepdim=True).float()], dim=-1))
        hay_t, sc_max, pico_t = senal[..., 0:1], senal[..., 1:2], senal[..., 2:3]
        mejor = torch.where(hay_t > 0, sc_max, torch.full_like(sc_max, asrn._PROHIBIDO)).amax(1).clamp(
            min=asrn._PROHIBIDO)
        return {'salida': out_t.sum(1), 'peso_total': hay_t.sum(1), 'mejor': mejor,
                'pico': (pico_t * hay_t).sum(1), 'peso_ctx': hay_t[:, T - self.tablas_contexto:].sum(1)}


@contextlib.contextmanager
def _escaneo_antes():
    """El escaneo de antes: la misma ida, derivada por autograd operacion por operacion."""
    nuevo, asrn.escaneo = asrn.escaneo, asrn._escaneo_ida
    try:
        yield
    finally:
        asrn.escaneo = nuevo


@contextlib.contextmanager
def _variable(nombre, valor):
    previo = os.environ.get(nombre)
    os.environ[nombre] = valor
    try:
        yield
    finally:
        if previo is None:
            del os.environ[nombre]
        else:
            os.environ[nombre] = previo


def sin_triton():
    """La version de ahora sin los kernels Triton (PyTorch puro), para ver cuanto aporta cada cosa."""
    return _variable('ASRN_TRITON', '0')


def solo_escaneo():
    """Con el kernel Triton del escaneo pero la atencion por casilleros en PyTorch."""
    return _variable('ASRN_TRITON_CASILLEROS', '0')


def a_antes(modelo_o_capa):
    """Cambia cada CapaASRN al codigo anterior (mismos pesos)."""
    for m in modelo_o_capa.modules():
        if type(m) is asrn.CapaASRN:
            m.__class__ = CapaAntes
    return modelo_o_capa


# ----------------------------------------------------------------------------------------------------------------
# Herramientas
# ----------------------------------------------------------------------------------------------------------------

def sincronizar():
    if GPU:
        torch.cuda.synchronize()


def autocast():
    return torch.autocast(disp.type, dtype=torch.bfloat16) if GPU else contextlib.nullcontext()


def medir(paso, repeticiones=5, calentamiento=2):
    """Mediana de los segundos por llamada (esperando a que la GPU termine)."""
    for _ in range(calentamiento):
        paso()
    sincronizar()
    tiempos = []
    for _ in range(repeticiones):
        t = time.perf_counter()
        paso()
        sincronizar()
        tiempos.append(time.perf_counter() - t)
    return statistics.median(tiempos)


def grabar(f, tensores_con_gradiente=(), calentar=3):
    """f() grabada como CUDA Graph: la llama `calentar` veces sin grabar (en otra cola), la graba y devuelve la
    funcion que la repite. Antes de grabar pone en None los gradientes de `tensores_con_gradiente`: dentro del grafo
    la vuelta los asigna en vez de sumarlos."""
    cola = torch.cuda.Stream()
    cola.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cola):
        for _ in range(calentar):
            f()
    torch.cuda.current_stream().wait_stream(cola)
    for t in tensores_con_gradiente:
        t.grad = None
    grafo = torch.cuda.CUDAGraph()
    with torch.cuda.graph(grafo):
        f()
    return grafo.replay


def ocupacion(paso, segundos):
    """Fraccion del paso en que la GPU esta trabajando: tiempo de sus kernels (una llamada, con el perfilador) entre
    el tiempo del paso. Cerca de 1: el limite es la GPU. Bajo: la GPU espera a Python."""
    if not GPU:
        return float('nan')
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        paso()
        sincronizar()
    kernels = sum((getattr(e, 'device_time', None) or getattr(e, 'cuda_time', 0) or 0) for e in prof.events()
                  if e.device_type == torch.autograd.DeviceType.CUDA)
    return kernels / 1e6 / segundos


def _rope_tablas(L, dh, disp_, base=10000.0):
    inv = 1.0 / base ** (torch.arange(0, dh, 2, device=disp_, dtype=torch.float32) / dh)
    ang = torch.outer(torch.arange(L, device=disp_, dtype=torch.float32), inv)
    return ang.cos()[None, None], ang.sin()[None, None]


def _rope(x, cos, sin):
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2).type_as(x)


class BloqueTransformer(nn.Module):
    """El mismo bloque que el Transformer de pruebas_gpu_a100.ipynb: pre-norma, atencion causal con RoPE
    (F.scaled_dot_product_attention: FlashAttention en A100) y capa densa de 4d."""

    def __init__(self, d, cabezas):
        super().__init__()
        self.cabezas = cabezas
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proy = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, h):
        B, L, d = h.shape
        q, k, v = self.qkv(self.ln1(h)).view(B, L, 3, self.cabezas, d // self.cabezas).permute(2, 0, 3, 1, 4)
        cos, sin = _rope_tablas(L, d // self.cabezas, h.device)
        y = F.scaled_dot_product_attention(_rope(q, cos, sin), _rope(k, cos, sin), v, is_causal=True)
        h = h + self.proy(y.transpose(1, 2).reshape(B, L, d))
        return h + self.ff(self.ln2(h))


class Transformer(nn.Module):
    def __init__(self, V, d, n_capas, cabezas):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.bloques = nn.ModuleList([BloqueTransformer(d, cabezas) for _ in range(n_capas)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.emb.weight
        for n, p in self.named_parameters():
            if p.dim() >= 2:
                residual = n.endswith(('proy.weight', 'ff.2.weight'))
                nn.init.normal_(p, std=0.02 / (2 * n_capas) ** 0.5 if residual else 0.02)
            elif n.endswith('bias'):
                nn.init.zeros_(p)

    def forward(self, x):
        h = self.emb(x)
        for b in self.bloques:
            h = b(h)
        return self.head(self.ln_f(h))


def transformer_parecido(parametros, V, d, cabezas):
    """El Transformer de ancho d con el numero de capas que mas se acerca a `parametros` (como el del cuaderno)."""
    with torch.device('meta'):
        por_capa = sum(p.numel() for p in BloqueTransformer(d, cabezas).parameters())
    torch.manual_seed(0)
    return Transformer(V, d, max(1, round((parametros - V * d - 2 * d) / por_capa)), cabezas)


def texto_con_repeticiones(B, L, V, semilla=0):
    g = torch.Generator().manual_seed(semilla)
    x = torch.randint(0, V, (B, L), generator=g)
    for _ in range(max(1, L // 128)):
        n = int(torch.randint(8, 64, (1,), generator=g))
        if L > 2 * n:
            i, j = (int(v) for v in torch.randint(0, L - n, (2,), generator=g))
            x[:, j:j + n] = x[:, i:i + n].clone()
    return x


def capa_movida(d, semilla=0, **kw):
    """Una capa con todos sus parametros fuera del valor inicial (como despues de entrenar)."""
    torch.manual_seed(semilla)
    capa = asrn.CapaASRN(d, **kw)
    with torch.no_grad():
        for n, p in capa.named_parameters():
            p.add_(torch.randn_like(p) * (0.5 if n in asrn._NUEVOS_V87 else 0.02))
    return capa.to(disp)


def entradas_capa(d, L, V=32000, semilla=0):
    x = texto_con_repeticiones(1, L, V, semilla).to(disp)
    g = torch.Generator().manual_seed(semilla)
    E = (torch.randn(V, d, generator=g) * 0.02).to(disp)[x]
    h = torch.randn(1, L, d, generator=g).to(disp)
    return x, E, h


def ida_y_vuelta_capa(capa, x, E, h):
    E, h = E.detach().requires_grad_(), h.detach().requires_grad_()
    with autocast():
        y = capa(E, h, x)
    y.float().square().mean().backward()
    for t in [E, h, *capa.parameters()]:
        t.grad = None
    return y.detach()


# ----------------------------------------------------------------------------------------------------------------
# 1. Mismas cuentas
# ----------------------------------------------------------------------------------------------------------------

def mismas_cuentas():
    """Sin Triton, la ida de ahora es la de antes salvo el redondeo (algunas multiplicaciones se juntan en una y suman
    en otro orden). Con Triton, el escaneo tambien suma en otro orden: la diferencia debe ser de redondeo. Los gradientes se comparan con el ruido de la version anterior consigo misma: en la GPU sus
    sumas atomicas no siguen siempre el mismo orden, asi que dos corridas iguales ya difieren. En bf16, ademas, antes
    y ahora se comparan con la cuenta en 32 bits (la "verdad"): ahora no debe quedar mas lejos que antes."""
    d, L = (512, 4096) if GPU else (64, 300)
    filas = []
    verdad = None
    for bf16 in ([False, True] if GPU else [False]):
        x, E, h = entradas_capa(d, L)
        salidas, grads = [], []
        for capa, triton in ((a_antes(capa_movida(d)), False), (a_antes(capa_movida(d)), False),
                             (capa_movida(d), False), (capa_movida(d), True)):   # antes, antes, sin Triton, ahora
            Ei, hi = E.clone().requires_grad_(), h.clone().requires_grad_()
            with (autocast() if bf16 else contextlib.nullcontext()), (contextlib.nullcontext() if triton
                                                                       else sin_triton()):
                y = capa(Ei, hi, x)
            y.float().square().mean().backward()
            salidas.append(y.detach())
            grads.append({'E': Ei.grad, 'h': hi.grad, **{n: p.grad for n, p in capa.named_parameters()}})

        def peor(g1, g2):
            difs = {n: ((g1[n] - g2[n]).abs().max() / (g1[n].abs().max() + 1e-30)).item()
                    for n in g1 if g1[n] is not None}
            n = max(difs, key=difs.get)
            return difs[n], n
        if not bf16:
            verdad = grads[0]
        ruido, n_ruido = peor(grads[0], grads[1])
        dif, n_dif = peor(grads[0], grads[3])
        sin_tri = ((salidas[0].float() - salidas[2].float()).abs().max() / salidas[0].float().abs().max()).item()
        dif_ida = ((salidas[0].float() - salidas[3].float()).abs().max() / salidas[0].float().abs().max()).item()
        filas.append({'precision': 'bf16' if bf16 else 'fp32', 'sin_triton_dif_relativa_max': sin_tri,
                      'salida_dif_relativa_max': dif_ida,
                      'gradiente_dif_relativa_max': dif, 'gradiente_peor_parametro': n_dif,
                      'ruido_de_antes_consigo_misma': ruido, 'ruido_peor_parametro': n_ruido})
        print(f"  {'bf16' if bf16 else 'fp32'}: sin Triton, salida dif relativa max {sin_tri:.1e}; "
              f"con Triton, salida dif relativa max {dif_ida:.1e}; gradientes: dif relativa max {dif:.1e} ({n_dif}); "
              f"ruido de antes consigo misma {ruido:.1e} ({n_ruido})")
        if bf16 and verdad is not None:
            def lejos(g):                   # error relativo contra fp32, con un piso para gradientes casi nulos
                return {n: ((g[n] - verdad[n]).abs().max() / (verdad[n].abs().max() + 1e-3)).item()
                        for n in verdad if verdad[n] is not None}
            e_antes, e_ahora = lejos(grads[0]), lejos(grads[3])
            n_a, n_b = max(e_antes, key=e_antes.get), max(e_ahora, key=e_ahora.get)
            filas[-1].update({'antes_contra_fp32': e_antes[n_a], 'antes_contra_fp32_parametro': n_a,
                              'ahora_contra_fp32': e_ahora[n_b], 'ahora_contra_fp32_parametro': n_b})
            print(f"        contra fp32 (la verdad): antes {e_antes[n_a]:.1e} ({n_a}), ahora {e_ahora[n_b]:.1e} ({n_b})")
    resultado['mismas_cuentas'] = filas


# ----------------------------------------------------------------------------------------------------------------
# 2. Una capa
# ----------------------------------------------------------------------------------------------------------------

def una_capa():
    d = 512 if GPU else 64
    largos = ([1024, 4096, 16384] if RAPIDO else [1024, 4096, 16384, 65536, 262144]) if GPU else [256, 1024]
    filas = []
    print(f"  {'largo':>8} {'antes':>10} {'sin Triton':>11} {'solo escaneo':>13} {'ahora':>10} {'partida':>10} "
          f"{'con grafo':>10} {'mas rapido':>11}   memoria antes / ahora / partida")
    for L in largos:
        x, E, h = entradas_capa(d, L)
        fila = {'largo': L}
        for nombre, capa, modo in (('antes', a_antes(capa_movida(d)), sin_triton()),
                                   ('sin_triton', capa_movida(d), sin_triton()),
                                   ('solo_escaneo', capa_movida(d), solo_escaneo()),
                                   ('ahora', capa_movida(d), contextlib.nullcontext()),
                                   ('partida', capa_movida(d, partir_valores=True), contextlib.nullcontext())):
            if GPU:
                torch.cuda.reset_peak_memory_stats()
            with modo:
                fila[nombre + '_ms'] = 1000 * medir(lambda: ida_y_vuelta_capa(capa, x, E, h))
            fila[nombre + '_gb'] = torch.cuda.max_memory_allocated() / 1e9 if GPU else float('nan')
            del capa
        fila['grafo_ms'] = float('nan')
        if GPU:                         # la misma ida y vuelta de 'ahora', grabada como CUDA Graph
            capa = capa_movida(d)
            Eg, hg = E.detach().clone().requires_grad_(), h.detach().clone().requires_grad_()

            def f():
                with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                    y = capa(Eg, hg, x)
                y.float().square().mean().backward()
            try:
                fila['grafo_ms'] = 1000 * medir(grabar(f, [Eg, hg, *capa.parameters()]))
            except Exception as e:      # si no se puede grabar, se anota por que y se sigue
                fila['grafo_error'] = f'{type(e).__name__}: {e}'[:400]
                print(f"  (CUDA Graph de la capa fallo: {fila['grafo_error']})")
            del capa, f
            torch.cuda.empty_cache()
        fila['veces'] = fila['antes_ms'] / min(fila['ahora_ms'], fila['grafo_ms'] if fila['grafo_ms'] == fila['grafo_ms']
                                               else float('inf'))
        filas.append(fila)
        print(f"  {L:>8} {fila['antes_ms']:8.1f}ms {fila['sin_triton_ms']:9.1f}ms {fila['solo_escaneo_ms']:11.1f}ms "
              f"{fila['ahora_ms']:8.1f}ms {fila['partida_ms']:8.1f}ms {fila['grafo_ms']:8.1f}ms "
              f"{fila['veces']:10.2f}x   {fila['antes_gb']:.2f} / {fila['ahora_gb']:.2f} / {fila['partida_gb']:.2f} GB")
    resultado['capa'] = {'d': d, 'lote': 1, 'filas': filas}


# ----------------------------------------------------------------------------------------------------------------
# 3. Modelo de ~50 millones
# ----------------------------------------------------------------------------------------------------------------

def modelo_50m():
    """Piezas por segundo de un paso de entrenamiento entero (ida, vuelta, recorte y AdamW), con 32 768 piezas por paso:
    ASRN antes, ahora y compilado por partes, 'cada2' (una capa ASRN cada dos bloques, mismos parametros) y
    'partido' (cada2 y cada tabla copia solo su parte del vector) sin y con compilar, el Transformer de referencia
    y Mamba-2 y RWKV-7 (rivales_lineales.py, mismo ancho y casi los mismos parametros), sin y con torch.compile, todo en
    esta sesion (compilar necesita PyTorch >= 2.14; con una version anterior esas columnas no aparecen).
    'GPU ocupada': la fraccion del paso en que la GPU trabaja (baja = espera a Python)."""
    V = 32768 if GPU else 500
    cfg = asrn.ConfigASRN.para_parametros('50m', V=V) if GPU else asrn.ConfigASRN(V=V, d=32, n_capas=3)
    piezas = 32768 if GPU else 512
    largos = ([1024, 4096] if RAPIDO else [1024, 4096, 16384, 32768]) if GPU else [128]
    cabezas = 9 if GPU else 4
    # 'cada2': una capa ASRN cada dos bloques (largo_cada=2) con los mismos parametros y el mismo ancho
    cfg2 = (asrn.ConfigASRN.para_parametros(cfg.contar_parametros(), V=V, d=cfg.d, largo_cada=2) if GPU
            else cfg.con(largo_cada=2))
    # 'partido': 'cada2' y ademas cada tabla copia solo su parte del vector (partir_valores=True)
    cfg_p = cfg2.con(partir_valores=True)
    configs = {'cada2': cfg2, 'partido': cfg_p}
    variantes = ['antes', 'ahora'] + (['ahora_compilado'] if PUEDE_COMPILAR else []) + ['cada2'] + (
        ['cada2_compilado'] if PUEDE_COMPILAR else []) + ['partido'] + (
        ['partido_compilado'] if PUEDE_COMPILAR else []) + ['transformer'] + (
        ['transformer_compilado'] if PUEDE_COMPILAR else [])
    for tipo in ('mamba2', 'rwkv7'):            # los otros modelos de costo lineal (rivales_lineales.py)
        variantes += [tipo] + ([tipo + '_compilado'] if PUEDE_COMPILAR else [])
    filas = []
    print(f"  {'largo x lote':>14} " + ' '.join(f'{v:>18}' for v in variantes) + "   (piezas/s; GPU ocupada)")
    for L in largos:
        lote = piezas // L
        x = texto_con_repeticiones(lote, L + 1, V).to(disp)
        entrada, salida = x[:, :-1].contiguous(), x[:, 1:].contiguous()
        fila = {'largo': L, 'lote': lote}
        for nombre in variantes:
            grafo = nombre.endswith('_grafo') and GPU
            if nombre.startswith('transformer'):
                m = transformer_parecido(asrn.crear_desde_config(cfg).num_parametros(), V, cfg.d, cabezas).to(disp)
                if nombre.endswith('_compilado'):
                    compilar_transformer(m)
            elif nombre.startswith(('mamba2', 'rwkv7')):
                m = rivales.rival_parecido(nombre.split('_')[0], asrn.crear_desde_config(cfg).num_parametros(), V,
                                           cfg.d).to(disp)
                if nombre.endswith('_compilado'):
                    compilar_transformer(m)             # torch.compile en cada bloque (los kernels Triton quedan)
            else:
                m = asrn.crear_desde_config(configs.get(nombre.split('_')[0], cfg), semilla=0).to(disp)
                if nombre == 'antes':
                    a_antes(m)
                elif nombre.endswith('_compilado'):
                    asrn.compilar_partes(m)
            m.train()
            try:
                if grafo:
                    opt = asrn.crear_optimizador(m, 3e-4, capturable=True)
                    paso_g = asrn.PasoGrafado(m, opt, lote, L, precision='bf16', recorte=1.0)

                    def paso():
                        paso_g(entrada, salida)
                else:
                    opt = asrn.crear_optimizador(m, 3e-4)

                    def paso():
                        with autocast():
                            lg = m(entrada)
                        F.cross_entropy(lg.float().reshape(-1, V), salida.reshape(-1)).backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                if nombre.endswith('_compilado'):
                    print(f"  (compilando {nombre} para {L} x {lote}: la primera vez tarda unos minutos)", flush=True)
                seg = medir(paso, repeticiones=3, calentamiento=5 if grafo or nombre.endswith('_compilado') else 2)
                fila[nombre + '_piezas_s'] = piezas / seg
                fila[nombre + '_gpu_ocupada'] = ocupacion(paso, seg)
            except Exception as e:      # si no se puede grabar, se anota por que y se sigue
                fila[nombre + '_piezas_s'] = fila[nombre + '_gpu_ocupada'] = float('nan')
                fila[nombre + '_error'] = f'{type(e).__name__}: {e}'[:400]
                print(f"  ({nombre} fallo: {fila[nombre + '_error']})")
            del m, opt
            paso = paso_g = None
            if GPU:
                torch.cuda.empty_cache()
        filas.append(fila)
        print(f"  {f'{L} x {lote}':>14} " + ' '.join(
            f"{fila[v + '_piezas_s']:9,.0f} ({100 * fila[v + '_gpu_ocupada']:3.0f}%)" for v in variantes))
    resultado['modelo'] = {'parametros': asrn.crear_desde_config(cfg).num_parametros(), 'piezas_por_paso': piezas,
                           'cada2': {'parametros': asrn.crear_desde_config(cfg2).num_parametros(),
                                     'n_capas': cfg2.n_capas, 'largo_cada': cfg2.largo_cada},
                           'partido': {'parametros': asrn.crear_desde_config(cfg_p).num_parametros(),
                                       'd': cfg_p.d, 'por_tabla': cfg_p.d // cfg_p.n_tablas},
                           'filas': filas}
    resultado['modelo']['rivales'] = {t: rivales.rival_parecido(t, asrn.crear_desde_config(cfg).num_parametros(), V,
                                                                 cfg.d).num_parametros() for t in ('mamba2', 'rwkv7')}
    # Contra el Transformer (compilado si se puede), con cada largo: 'partido' frente a 'cada2'
    sufijo = '_compilado' if PUEDE_COMPILAR else ''
    comparacion = []
    for f in filas:
        tr = f.get('transformer' + sufijo + '_piezas_s', float('nan'))
        c2, pa = f.get('cada2' + sufijo + '_piezas_s', float('nan')), f.get('partido' + sufijo + '_piezas_s', float('nan'))
        comparacion.append({'largo': f['largo'], 'transformer': tr, 'cada2': c2, 'partido': pa,
                            'partido_contra_cada2': pa / c2, 'partido_contra_transformer': pa / tr})
        print(f"  {f['largo']:>6} piezas: partido{sufijo} {pa:9,.0f} | cada2{sufijo} {c2:9,.0f} ({pa / c2:.2f}x) | "
              f"transformer{sufijo} {tr:9,.0f} (partido = {pa / tr:.2f}x el Transformer)")
        for tipo in ('mamba2', 'rwkv7'):
            rv = f.get(tipo + sufijo + '_piezas_s', float('nan'))
            comparacion[-1][tipo] = rv
            print(f"  {'':>6}         {tipo}{sufijo} {rv:9,.0f} (cada2 = {c2 / rv:.2f}x {tipo})")
    resultado['modelo']['comparacion'] = comparacion
    if not PUEDE_COMPILAR:
        print('  (sin compilar: usa PyTorch >= 2.14 para la medicion de verdad)')


# ----------------------------------------------------------------------------------------------------------------
# 4. Donde se va el tiempo
# ----------------------------------------------------------------------------------------------------------------

def partes_de_la_capa(capa, x, E, h):
    """Cada parte de la capa con sus propias entradas, para medir su ida y vuelta por separado."""
    sig = asrn.firmas_de_piezas(x)

    def hoja(t):
        return t.detach().requires_grad_()

    def ida_vuelta(f):
        def paso():
            with autocast():
                salida = f()
            vals = salida.values() if isinstance(salida, dict) else (
                salida if isinstance(salida, (tuple, list)) else [salida])
            perdida = sum(v.float().square().mean() for v in vals if v.requires_grad)
            perdida.backward()
        return paso

    with torch.no_grad(), autocast():
        Qc, Kc, beta, log_alfa = capa._contexto(h)
        Bt = beta.cumsum(1)
        acc = capa._acumular(E, Qc, Kc, Bt, log_alfa, sig)
        acc.update(capa._repeticion(sig, beta, Bt, log_alfa))
    Eh, hh = hoja(E), hoja(h)
    Qch, Kch, Bth, lah, betah = hoja(Qc), hoja(Kc), hoja(Bt), hoja(log_alfa), hoja(beta)
    acch = {k: hoja(v) if v.is_floating_point() else v for k, v in acc.items()}
    return {
        'contexto (reloj y confirmacion)': ida_vuelta(lambda: capa._contexto(hh)),
        'acumular (atencion por casilleros)': ida_vuelta(lambda: capa._acumular(Eh, Qch, Kch, Bth, lah, sig)),
        'repeticion (Hawkes y racha)': ida_vuelta(lambda: capa._repeticion(sig, betah, Bth, lah)),
        'combinar (puerta)': ida_vuelta(lambda: capa._combinar(acch, hh)),
        'capa entera': ida_vuelta(lambda: capa(Eh, hh, x)),
    }


def donde_se_va_el_tiempo():
    d = 512 if GPU else 64
    largos = [1024, 16384] if GPU else [256]
    capa = capa_movida(d)
    salida = []
    for L in largos:
        x, E, h = entradas_capa(d, L)
        partes = partes_de_la_capa(capa, x, E, h)
        tiempos = {n: 1000 * medir(p) for n, p in partes.items()}
        # kernels lanzados en una ida y vuelta de la capa entera
        from torch.profiler import ProfilerActivity, profile
        actividades = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if GPU else [])
        with profile(activities=actividades) as prof:
            partes['capa entera']()
            sincronizar()
        if GPU:
            kernels = sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
            tabla = prof.key_averages().table(sort_by='cuda_time_total', row_limit=15)
        else:
            kernels = sum(1 for e in prof.events() if e.name.startswith('aten::'))
            tabla = prof.key_averages().table(sort_by='cpu_time_total', row_limit=10)
        # sincronizaciones: la CPU se detiene a esperar a la GPU
        esperas = 0
        if GPU:
            with warnings.catch_warnings(record=True) as avisos:
                warnings.simplefilter('always')
                torch.cuda.set_sync_debug_mode('warn')
                try:
                    partes['capa entera']()
                    sincronizar()
                finally:
                    torch.cuda.set_sync_debug_mode('default')
            esperas = sum('synchroniz' in str(a.message).lower() for a in avisos)
        entera = tiempos['capa entera']
        print(f"\n  largo {L} (d = {d}, lote 1): {kernels} {'kernels' if GPU else 'operaciones'} por ida y vuelta, "
              f"{esperas} sincronizaciones")
        for n, t in tiempos.items():
            print(f"    {n:38} {t:8.2f} ms" + ('' if n == 'capa entera' else f"  ({100 * t / entera:4.0f}%)"))
        print('\n  Los kernels que mas tardan:\n' + '\n'.join('    ' + r for r in tabla.splitlines()))
        salida.append({'largo': L, 'd': d, 'kernels': kernels, 'sincronizaciones': esperas,
                       'ms_por_parte': tiempos, 'kernels_que_mas_tardan': tabla})
    resultado['donde_se_va_el_tiempo'] = salida


# ----------------------------------------------------------------------------------------------------------------
# 5. El paso de entrenamiento entero, por partes (con el lote completo: el caso de entrenar de verdad)
# ----------------------------------------------------------------------------------------------------------------

def compilar_transformer(modelo):
    """Lo mismo que asrn.compilar_partes para el Transformer de referencia: torch.compile en cada bloque, para
    comparar en igualdad (compilar tambien lo acelera a el)."""
    for b in modelo.bloques:
        b.forward = torch.compile(b.forward, dynamic=False)
    return modelo


PUEDE_COMPILAR = torch.__version__ >= asrn._TORCH_COMPILE_MINIMO


def _tiempo_ida_vuelta(f, entradas):
    """Mediana de una ida y vuelta de f(*entradas) (las entradas con gradiente son hojas)."""
    def paso():
        with autocast():
            y = f(*entradas)
        y.float().square().mean().backward()
        for t in entradas:
            if isinstance(t, torch.Tensor) and t.requires_grad:
                t.grad = None
    return medir(paso, repeticiones=3, calentamiento=2)


def paso_por_partes():
    """Donde se va el tiempo de un paso de entrenamiento del modelo de 50 M con 32 768 piezas por paso (lo que mide
    la parte 3), y lo mismo para el Transformer. Cada parte se mide sola, con las entradas del tamano real; la suma
    debe dar cerca del paso entero. Con PyTorch >= 2.14, tambien el modelo ASRN con sus partes chicas compiladas."""
    V = 32768 if GPU else 500
    cfg = asrn.ConfigASRN.para_parametros('50m', V=V) if GPU else asrn.ConfigASRN(V=V, d=32, n_capas=3)
    piezas = 32768 if GPU else 512
    largos = [1024, 4096] if GPU else [128]
    salida = []
    for L in largos:
        lote = piezas // L
        x = texto_con_repeticiones(lote, L, V).to(disp)
        fila = {'largo': L, 'lote': lote, 'ms': {}}
        m = asrn.crear_desde_config(cfg, semilla=0).to(disp).train()
        opt = asrn.crear_optimizador(m, 3e-4)

        def paso():
            with autocast():
                lg = m(x)
            F.cross_entropy(lg.float().reshape(-1, V), x.reshape(-1)).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        ms = fila['ms']
        ms['paso entero'] = 1000 * medir(paso, repeticiones=3, calentamiento=2)

        def vocabulario(xx):
            return m.head(m.ln_f(m.emb(xx)))

        def perdida_vocabulario():
            with autocast():
                lg = vocabulario(x)
            F.cross_entropy(lg.float().reshape(-1, V), x.reshape(-1)).backward()
            m.zero_grad(set_to_none=True)
        ms['vocabulario, salida y perdida'] = 1000 * medir(perdida_vocabulario, repeticiones=3, calentamiento=2)
        h = (m.emb(x).detach() * 1.0).requires_grad_()
        E = m.emb(x).detach().requires_grad_()
        ms[f'{len(m.bloques)} bloques locales'] = len(m.bloques) * 1000 * _tiempo_ida_vuelta(m.bloques[0], [h])
        capa = m.largos[0]
        ms[f'{len(m.largos)} capas ASRN'] = len(m.largos) * 1000 * _tiempo_ida_vuelta(capa, [E, h, x])
        for nombre, t in partes_de_la_capa(capa, x, E.detach(), h.detach()).items():
            if nombre != 'capa entera':
                ms[f'   {nombre} (x{len(m.largos)})'] = len(m.largos) * 1000 * medir(t, repeticiones=3, calentamiento=2)
        params = [p for p in m.parameters()]
        with autocast():
            lg = m(x)
        F.cross_entropy(lg.float().reshape(-1, V), x.reshape(-1)).backward()
        del lg

        def optimizador():
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        ms['recorte y AdamW'] = 1000 * medir(optimizador, repeticiones=3, calentamiento=2)
        opt.zero_grad(set_to_none=True)
        if GPU:
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                paso()
                sincronizar()
            fila['kernels_que_mas_tardan'] = prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=20)
        # el Transformer con el mismo lote
        tr = transformer_parecido(m.num_parametros(), V, cfg.d, 9 if GPU else 4).to(disp).train()
        opt_t = asrn.crear_optimizador(tr, 3e-4)

        def paso_t():
            with autocast():
                lg = tr(x)
            F.cross_entropy(lg.float().reshape(-1, V), x.reshape(-1)).backward()
            torch.nn.utils.clip_grad_norm_(tr.parameters(), 1.0)
            opt_t.step()
            opt_t.zero_grad(set_to_none=True)
        ms['Transformer: paso entero'] = 1000 * medir(paso_t, repeticiones=3, calentamiento=2)
        ht = h.detach().requires_grad_()
        ms[f'Transformer: {len(tr.bloques)} bloques (atencion + densa)'] = (
            len(tr.bloques) * 1000 * _tiempo_ida_vuelta(tr.bloques[0], [ht]))
        if PUEDE_COMPILAR:
            try:
                compilar_transformer(tr)
                ms['Transformer compilado: paso entero'] = 1000 * medir(paso_t, repeticiones=3, calentamiento=3)
            except Exception as e:
                fila['compilar_transformer_error'] = f'{type(e).__name__}: {e}'[:400]
        del tr, opt_t
        # ASRN con las partes chicas compiladas
        if PUEDE_COMPILAR:
            try:
                asrn.compilar_partes(m)
                ms['ASRN compilado por partes: paso entero'] = 1000 * medir(paso, repeticiones=3, calentamiento=3)
            except Exception as e:
                fila['compilar_error'] = f'{type(e).__name__}: {e}'[:400]
        else:
            fila['compilar_error'] = (f'PyTorch {torch.__version__}: compilar necesita {asrn._TORCH_COMPILE_MINIMO} o '
                                      'mas nuevo (en el cuaderno: TORCH_NUEVO = True)')
        del m, opt
        if GPU:
            torch.cuda.empty_cache()
        total = ms['paso entero']
        print(f"\n  {L} x {lote} piezas por paso:")
        for nombre, t in ms.items():
            print(f"    {nombre:52} {t:8.1f} ms" + (f"  ({100 * t / total:4.0f}%)" if 'Transformer' not in nombre
                                                    and 'compilado' not in nombre and nombre != 'paso entero' else ''))
        if 'compilar_error' in fila:
            print(f"    (sin partes compiladas: {fila['compilar_error']})")
        if 'kernels_que_mas_tardan' in fila:
            print('\n  Los kernels que mas tardan en el paso entero:\n' +
                  '\n'.join('    ' + r for r in fila['kernels_que_mas_tardan'].splitlines()))
        salida.append(fila)
    resultado['paso_por_partes'] = salida


if __name__ == '__main__':
    entorno = {'torch': torch.__version__,
               'gpu': torch.cuda.get_device_name(0) if GPU else 'SIN GPU (solo revisa el script)'}
    resultado['entorno'] = entorno
    print(f"torch {entorno['torch']} | {entorno['gpu']}")
    for titulo, f in (('1. Mismas cuentas (antes = ahora)', mismas_cuentas),
                      ('2. Una capa: ida y vuelta, antes y ahora', una_capa),
                      ('3. Modelo de ~50 millones: piezas por segundo al entrenar', modelo_50m),
                      ('4. Donde se va el tiempo (ahora)', donde_se_va_el_tiempo),
                      ('5. El paso de entrenamiento entero, por partes', paso_por_partes)):
        print(f"\n=== {titulo} ===")
        t = time.time()
        f()
        print(f"  [{time.time() - t:.0f} s]")
    if '--json' in sys.argv:
        with open(sys.argv[sys.argv.index('--json') + 1], 'w') as f:
            json.dump(resultado, f, indent=1, ensure_ascii=False)
