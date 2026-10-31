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
"""Las pruebas del experimento de 100 millones: ASRN contra un Transformer++ con los mismos datos, la misma receta y
casi los mismos parametros (entrenar.py y entrenar.py --modelo transformer).

    python examples/train_100m/pruebas.py --modelo MODELO.pt --datos DIR_DATOS --salida DIR_PRUEBAS [opciones]
    python examples/train_100m/pruebas.py --resumir DIR_PRUEBAS

Cada prueba deja DIR_PRUEBAS/<asrn o transformer>/<prueba>.json; si ya esta, no se repite (--repetir la repite).
--resumir junta lo que haya de los dos modelos en DIR_PRUEBAS/RESUMEN.md y unas graficas .png.

Las pruebas (--pruebas, separadas por comas; por omision todas):
  posiciones   perdida segun la posicion en ventanas largas (hasta --largo_max): en la validacion de FineWeb y, si
               hay, en textos largos (libros de PG-19 o una carpeta tuya con .txt/.pdf, --textos_largos). Como los
               modelos son causales, una sola pasada de L piezas da la perplejidad con contexto 1k, 2k, ..., L
  aguja        'the pass key is 71432' escondido en texto real de FineWeb, a 5 profundidades y varios largos; al
               final se pregunta y se cuenta si el modelo dice la clave entera (lo mas probable en cada pieza)
  cita         un pasaje de 64 piezas del mismo texto: al final se dan sus primeras 32 y se cuenta cuantas de las
               32 siguientes acierta el modelo. Control: lo mismo cuando el pasaje NO esta en el contexto (cuanto se
               adivina solo por saber el idioma). La diferencia es lo que el modelo recupera del contexto
  lambada      LAMBADA (OpenAI): adivinar la ultima palabra de un parrafo; exactitud y perplejidad (solo ingles)
  hellaswag    HellaSwag (validacion): elegir el final correcto de 4; acc y acc_norm (solo ingles)
  arc          ARC-Easy (prueba): preguntas de ciencia de 4 opciones; acc y acc_norm (solo ingles)
  velocidad    piezas/s al entrenar (ida, vuelta y AdamW, bf16, sin compilar) con 16 384 piezas por paso, de
               textos de 1k a 32k piezas: la prediccion 3 del reporte tecnico
  escritura    ms por pieza nueva (lote 1, bf16) con 1k a 64k piezas de contexto: la prediccion 10

Las de opcion multiple y LAMBADA siguen el formato de lm-evaluation-harness (acc_norm divide por los caracteres de
la opcion), pero con codigo propio: los numeros se parecen a los de esa biblioteca, no son los mismos.
Ademas, buscar() es la demo del buscador: busca una frase en un documento (busqueda exacta, con la pagina) y pide al
modelo que continue la frase leyendo el documento entero."""
import argparse
import contextlib
import json
import math
import os
import random
import re
import statistics
import sys
import time

_AQUI = os.path.dirname(os.path.abspath(__file__))
_RAIZ = os.path.dirname(os.path.dirname(_AQUI))
for _c in (_RAIZ, _AQUI):
    if _c not in sys.path:
        sys.path.insert(0, _c)

import numpy as np                                      # noqa: E402
import torch                                            # noqa: E402
import torch.nn as nn                                   # noqa: E402
import torch.nn.functional as F                         # noqa: E402

import asrn                                             # noqa: E402
import modelos                                          # noqa: E402

GPU = torch.cuda.is_available()
DISP = torch.device('cuda' if GPU else 'cpu')
PRUEBAS = ('posiciones', 'aguja', 'cita', 'lambada', 'hellaswag', 'arc', 'velocidad', 'escritura')
SOLO_INGLES = ('lambada', 'hellaswag', 'arc')
PROFUNDIDADES = (0.05, 0.25, 0.5, 0.75, 0.95)
CARPETAS = {'ASRN': 'asrn', 'Transformer++': 'transformer'}


def _sincronizar():
    if GPU:
        torch.cuda.synchronize()


def _autocast():
    return torch.autocast(DISP.type, dtype=torch.bfloat16, enabled=GPU)


def _limpiar():
    import gc
    gc.collect()
    if GPU:
        torch.cuda.empty_cache()


def _sin_memoria(e):
    return isinstance(e, torch.OutOfMemoryError) or 'out of memory' in str(e).lower()


# ----------------------------------------------------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------------------------------------------------

def leer_validacion(carpeta):
    """(piezas de validacion int32, info.json) sin leer las de entrenamiento (2 mil millones no caben comodas)."""
    info = json.load(open(os.path.join(carpeta, 'info.json')))
    val = np.fromfile(os.path.join(carpeta, info['val']['archivo']), dtype=np.uint16).astype(np.int32)
    return torch.from_numpy(val), info


def idioma_de(info):
    return 'es' if info.get('fuente', '').endswith('-es') else 'en'


def obtener_tokenizador(nombre='gpt2'):
    import tiktoken
    return tiktoken.get_encoding(nombre)


def _leer_documento(ruta):
    """Lista de paginas de texto de un .pdf (una por pagina) o de un .txt/.md (una sola)."""
    if ruta.lower().endswith('.pdf'):
        from pypdf import PdfReader
        return [p.extract_text() or '' for p in PdfReader(ruta).pages]
    with open(ruta, encoding='utf-8', errors='replace') as f:
        return [f.read()]


_PG19 = (('emozilla/pg19-test', 'test'), ('emozilla/pg19', 'test'), ('deepmind/pg19', 'test'))


def textos_largos(enc, fuente, minimo, maximo_textos=20):
    """Hasta `maximo_textos` textos de al menos `minimo` piezas (tensores 1D int32, cortados en `minimo`), y de donde
    salieron. fuente: 'pg19' (libros de Project Gutenberg de antes de 1919, de Hugging Face) o una carpeta con
    .txt/.md/.pdf. Si no se pueden leer, ([], motivo)."""
    textos = []

    def agregar(texto):
        ids = enc.encode_ordinary(texto[:minimo * 8])           # ~4 caracteres por pieza: sobra
        if len(ids) >= minimo:
            textos.append(torch.tensor(ids[:minimo], dtype=torch.int32))
        return len(textos) >= maximo_textos

    if fuente and os.path.isdir(fuente):
        for nombre in sorted(os.listdir(fuente)):
            if nombre.lower().endswith(('.txt', '.md', '.pdf')):
                if agregar('\n'.join(_leer_documento(os.path.join(fuente, nombre)))):
                    break
        return textos, f'{len(textos)} textos de la carpeta {os.path.basename(os.path.normpath(fuente))}'
    if fuente != 'pg19':
        return [], 'sin textos largos'
    try:
        from datasets import load_dataset
    except ImportError:
        return [], 'falta la biblioteca datasets'
    errores = []
    for repo, parte in _PG19:
        try:
            for fila in load_dataset(repo, split=parte, streaming=True):
                if agregar(fila['text']):
                    break
            if textos:
                return textos, f'{len(textos)} libros de {repo} ({parte})'
        except Exception as e:                                  # noqa: BLE001
            errores.append(f'{repo}: {type(e).__name__}')
    return [], 'no se pudo bajar PG-19 (' + '; '.join(errores) + ')'


def _cargar_hf(candidatos):
    """La primera de las tablas (repo, config, parte) que se pueda bajar, como lista de filas."""
    from datasets import load_dataset
    errores = []
    for repo, config, parte in candidatos:
        for revision in (None, 'refs/convert/parquet'):
            try:
                return list(load_dataset(repo, config, split=parte, revision=revision)), f'{repo} ({parte})'
            except Exception as e:                              # noqa: BLE001
                errores.append(f'{repo}{"/" + config if config else ""}@{revision or "main"}: {type(e).__name__}: '
                               f'{str(e)[:120]}')
    raise RuntimeError('no se pudo bajar ninguna de ' + '; '.join(errores))


# ----------------------------------------------------------------------------------------------------------------
# Puntuar: -log p de cada pieza y si era la mas probable, sin guardar los logits del texto entero
# ----------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def _cabeza_aparte(modelo):
    """Quita la salida (vectores -> logits) del modelo: con 32 mil piezas, los logits enteros serian 3 GB."""
    cabeza = modelo.head
    modelo.head = nn.Identity()
    try:
        yield cabeza
    finally:
        modelo.head = cabeza


@torch.no_grad()
def puntuar(modelo, x, y):
    """x, y: (B, L) enteros. Devuelve (nll, acierto), ambos (B, L) en la CPU: -log p(y_t | x_<=t) en 32 bits y si
    y_t es la pieza mas probable (lo que elegiria la escritura codiciosa)."""
    x, y = x.to(DISP).long(), y.to(DISP).long()
    trozo = max(64, 8192 // x.shape[0])
    nll, ok = [], []
    with _cabeza_aparte(modelo) as cabeza, _autocast():
        h = modelo(x)
        for i in range(0, x.shape[1], trozo):
            lg = cabeza(h[:, i:i + trozo]).float()
            yy = y[:, i:i + trozo]
            nll.append(F.cross_entropy(lg.transpose(1, 2), yy, reduction='none').cpu())
            ok.append((lg.argmax(-1) == yy).cpu())
    return torch.cat(nll, 1), torch.cat(ok, 1)


def _puntuar_continuaciones(modelo, pares, relleno, lote=64):
    """pares: lista de (contexto, continuacion), listas de piezas. Devuelve por par (suma de log p de la
    continuacion, si todas sus piezas fueron las mas probables). Agrupa por largo y rellena al final (los modelos
    son causales: el relleno no cambia lo de antes)."""
    orden = sorted(range(len(pares)), key=lambda i: len(pares[i][0]) + len(pares[i][1]))
    out = [None] * len(pares)
    for k in range(0, len(orden), lote):
        grupo = orden[k:k + lote]
        seqs = [pares[i][0] + pares[i][1] for i in grupo]
        L = max(len(s) for s in seqs)
        w = torch.full((len(seqs), L), relleno, dtype=torch.long)
        for j, s in enumerate(seqs):
            w[j, :len(s)] = torch.tensor(s)
        nll, ok = puntuar(modelo, w[:, :-1], w[:, 1:])
        for j, i in enumerate(grupo):
            c, t = len(pares[i][0]), len(pares[i][1])
            out[i] = (-float(nll[j, c - 1:c - 1 + t].sum()), bool(ok[j, c - 1:c - 1 + t].all()))
    return out


# ----------------------------------------------------------------------------------------------------------------
# Las pruebas
# ----------------------------------------------------------------------------------------------------------------

def _tramos(L):
    """[0, 128), [128, 256), [256, 512), ... hasta L."""
    bordes = [0, 128]
    while bordes[-1] < L:
        bordes.append(min(L, bordes[-1] * 2))
    return list(zip(bordes[:-1], bordes[1:]))


def _curva(modelo, textos, L):
    suma, n = torch.zeros(L, dtype=torch.float64), 0
    for t in textos:
        w = t[:L + 1].unsqueeze(0)
        nll, _ = puntuar(modelo, w[:, :-1], w[:, 1:])
        suma += nll[0].double()
        n += 1
    curva = suma / max(n, 1)
    largos = [c for c in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072) if c <= L]
    return {'textos': n, 'largo': L,
            'perplejidad_por_contexto': {str(c): math.exp(float(curva[:c].mean())) for c in largos},
            'perdida_por_tramo': [{'desde': a, 'hasta': b, 'perdida': float(curva[a:b].mean())} for a, b in _tramos(L)]}


def prueba_posiciones(modelo, val, enc, largo_max, n_ventanas=16, fuente_larga=None, maximo_textos=20):
    """Perdida segun la posicion en ventanas de largo_max piezas."""
    n = min(n_ventanas, (val.numel() - 1) // (largo_max + 1))
    ventanas = [val[i * (largo_max + 1):(i + 1) * (largo_max + 1)] for i in range(n)]
    out = {'fineweb_val': {**_curva(modelo, ventanas, largo_max),
                           'nota': 'ventanas seguidas de la validacion: documentos web cortos separados por '
                                   '<|endoftext|>, asi que mas alla de ~1k piezas el contexto es casi siempre de '
                                   'otros documentos'}}
    libros, origen = textos_largos(enc, fuente_larga, largo_max + 1, maximo_textos) if fuente_larga else ([], None)
    if libros:
        out['textos_largos'] = {**_curva(modelo, libros, largo_max), 'origen': origen}
    elif fuente_larga:
        out['textos_largos'] = {'omitida': origen}
    return out


_AGUJA = {'en': (' The pass key is {k}. Remember it. {k} is the pass key.', ' What is the pass key? The pass key is',
                 ' {k}'),
          'es': (' La clave es {k}. Recuérdala. {k} es la clave.', ' ¿Cuál es la clave? La clave es', ' {k}')}


def _relleno(val, n, rng):
    i = rng.randrange(0, val.numel() - n - 1)
    return val[i:i + n].tolist()


def _por_largo(filas, clave):
    out = {}
    for f in filas:
        out.setdefault(str(f['largo']), []).append(f[clave])
    return {L: sum(v) / len(v) for L, v in out.items()}


def prueba_aguja(modelo, val, enc, largos, ensayos=4, idioma='en', semilla=0):
    """La clave de 5 cifras escondida a varias profundidades; acierta si cada pieza de la clave es la mas probable."""
    rng = random.Random(semilla)
    aguja_t, pregunta_t, resp_t = _AGUJA[idioma]
    pregunta = enc.encode_ordinary(pregunta_t)
    filas = []
    for L in largos:
        casos = []
        for p in PROFUNDIDADES:
            for _ in range(ensayos):
                k = rng.randrange(10000, 100000)
                aguja, resp = enc.encode_ordinary(aguja_t.format(k=k)), enc.encode_ordinary(resp_t.format(k=k))
                H = L + 1 - len(aguja) - len(pregunta) - len(resp)
                if H < 16:
                    continue
                pajar = _relleno(val, H, rng)
                i = int(p * H)
                casos.append((p, len(resp), pajar[:i] + aguja + pajar[i:] + pregunta + resp))
        lote = max(1, 32768 // L)
        for k in range(0, len(casos), lote):
            grupo = casos[k:k + lote]
            w = torch.tensor([c[2] for c in grupo])
            nll, ok = puntuar(modelo, w[:, :-1], w[:, 1:])
            for j, (p, r, _) in enumerate(grupo):
                filas.append({'largo': L, 'profundidad': p, 'acierto': bool(ok[j, -r:].all()),
                              'nll_clave': float(nll[j, -r:].sum())})
    return {'filas': filas, 'acierto_por_largo': _por_largo(filas, 'acierto'), 'idioma': idioma}


def prueba_cita(modelo, val, enc, largos, ensayos=4, largo_pasaje=64, dados=32, semilla=0):
    """Un pasaje de largo_pasaje piezas del texto (a varias profundidades); al final se dan sus primeras `dados` y se
    puntuan las demas. Control: el mismo final cuando el pasaje no esta en el contexto."""
    rng = random.Random(semilla)
    sep = enc.encode_ordinary('\n\n')
    filas = []
    for L in largos:
        H = L + 1 - len(sep) - largo_pasaje
        if H < 2 * largo_pasaje:
            continue
        casos = []
        for p in PROFUNDIDADES:
            for _ in range(ensayos):
                pajar = _relleno(val, H, rng)
                i = int(p * (H - largo_pasaje))
                pasaje = pajar[i:i + largo_pasaje]
                otro = _relleno(val, H, rng)                    # el control: otro contexto, el mismo final
                casos.append((p, pajar + sep + pasaje, otro + sep + pasaje))
        lote = max(1, 16384 // L)
        for k in range(0, len(casos), lote):
            grupo = casos[k:k + lote]
            w = torch.tensor([c[1] for c in grupo] + [c[2] for c in grupo])
            _, ok = puntuar(modelo, w[:, :-1], w[:, 1:])
            n = len(grupo)
            t = largo_pasaje - dados
            for j, (p, _, _) in enumerate(grupo):
                filas.append({'largo': L, 'profundidad': p,
                              'piezas_bien': float(ok[j, -t:].float().mean()),
                              'entero': bool(ok[j, -t:].all()),
                              'control_piezas_bien': float(ok[n + j, -t:].float().mean())})
    return {'filas': filas, 'largo_pasaje': largo_pasaje, 'dados': dados,
            'piezas_bien_por_largo': _por_largo(filas, 'piezas_bien'),
            'entero_por_largo': _por_largo(filas, 'entero'),
            'control_por_largo': _por_largo(filas, 'control_piezas_bien')}


def prueba_lambada(modelo, enc, maximo=None):
    filas, origen = _cargar_hf([('EleutherAI/lambada_openai', 'en', 'test'), ('EleutherAI/lambada_openai', None, 'test')])
    filas = filas[:maximo] if maximo else filas
    pares = []
    for f in filas:
        contexto, palabra = f['text'].rsplit(' ', 1)
        pares.append((enc.encode_ordinary(contexto), enc.encode_ordinary(' ' + palabra)))
    res = _puntuar_continuaciones(modelo, pares, enc.eot_token)
    return {'origen': origen, 'ejemplos': len(res), 'exactitud': sum(ok for _, ok in res) / len(res),
            'perplejidad': math.exp(-sum(lp for lp, _ in res) / len(res))}


def _hellaswag(filas):
    def limpiar(t):
        t = t.strip().replace(' [title]', '. ')
        return re.sub('\\[.*?\\]', '', t).replace('  ', ' ')
    for f in filas:
        ctx = f['ctx_a'] + ' ' + f['ctx_b'].capitalize()
        yield limpiar(f['activity_label'] + ': ' + ctx), [limpiar(e) for e in f['endings']], int(f['label'])


def _arc(filas):
    for f in filas:
        etiquetas = list(f['choices']['label'])
        if f['answerKey'] not in etiquetas:
            continue
        yield ('Question: ' + f['question'] + '\nAnswer:', list(f['choices']['text']),
               etiquetas.index(f['answerKey']))


def prueba_opcion_multiple(modelo, enc, cual, maximo=None):
    if cual == 'hellaswag':
        filas, origen = _cargar_hf([('Rowan/hellaswag', None, 'validation')])
        ejemplos = list(_hellaswag(filas))
    else:
        filas, origen = _cargar_hf([('allenai/ai2_arc', 'ARC-Easy', 'test')])
        ejemplos = list(_arc(filas))
    ejemplos = ejemplos[:maximo] if maximo else ejemplos
    pares, donde = [], []
    for e, (ctx, opciones, _) in enumerate(ejemplos):
        c = enc.encode_ordinary(ctx)
        for o in opciones:                      # la opcion va despues de un espacio; acc_norm divide por su largo
            donde.append((e, max(1, len(o))))
            pares.append((c, enc.encode_ordinary(' ' + o)))
    res = _puntuar_continuaciones(modelo, pares, enc.eot_token)
    puntajes = [[] for _ in ejemplos]
    for (e, largo), (lp, _) in zip(donde, res):
        puntajes[e].append((lp, lp / largo))
    acc = sum(max(range(len(p)), key=lambda i: p[i][0]) == ej[2] for p, ej in zip(puntajes, ejemplos))
    acc_n = sum(max(range(len(p)), key=lambda i: p[i][1]) == ej[2] for p, ej in zip(puntajes, ejemplos))
    n = len(ejemplos)
    return {'origen': origen, 'ejemplos': n, 'acc': acc / n, 'acc_norm': acc_n / n,
            'azar': sum(1 / len(ej[1]) for ej in ejemplos) / n}


def _modelo_nuevo(modelo):
    """Un modelo con la misma forma y pesos al azar (la velocidad no depende de los pesos y asi no se tocan los
    entrenados)."""
    if modelos.es_transformer(modelo.config):
        c = modelo.config
        torch.manual_seed(0)
        return modelos.Transformer(c['V'], c['d'], c['n_capas'], c['cabezas'], c['ff']).to(DISP)
    return asrn.crear_desde_config(asrn.ConfigASRN.desde_modelo(modelo), semilla=0).to(DISP)


def prueba_velocidad(modelo, largos, piezas=16384, repeticiones=5):
    m = _modelo_nuevo(modelo).train()
    opt = asrn.crear_optimizador(m, 1e-4)
    V = m.config['V']
    filas = []
    for L in largos:
        B = max(1, piezas // L)
        x = torch.randint(0, V, (B, L + 1), device=DISP)

        def paso():
            with _autocast():
                lg = m(x[:, :-1])
            F.cross_entropy(lg.float().reshape(-1, V), x[:, 1:].reshape(-1)).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        fila = {'largo': L, 'lote': B}
        try:
            paso()
            paso()
            _sincronizar()
            if GPU:
                torch.cuda.reset_peak_memory_stats()
            ts = []
            for _ in range(repeticiones):
                _sincronizar()
                t = time.perf_counter()
                paso()
                _sincronizar()
                ts.append(time.perf_counter() - t)
            s = statistics.median(ts)
            fila.update(piezas_por_s=B * L / s, segundos_paso=s,
                        memoria_gb=torch.cuda.max_memory_allocated() / 1e9 if GPU else None)
        except Exception as e:                                  # noqa: BLE001
            if not _sin_memoria(e):
                raise
            opt.zero_grad(set_to_none=True)
            fila.update(piezas_por_s=None, segundos_paso=None, memoria_gb=None)
        filas.append(fila)
        print(f'    L={L:>6} x {B:>3}: ' + ('sin memoria' if fila['piezas_por_s'] is None else
                                           f"{fila['piezas_por_s']:,.0f} piezas/s"), flush=True)
        _limpiar()
    m = opt = None                              # suelta el modelo de la prueba antes de la siguiente
    _limpiar()
    return {'filas': filas, 'piezas_por_paso': piezas, 'compilado': False}


class _Pasos:
    """Escritura paso a paso con la misma interfaz para los dos: inicio(x) -> logits; paso(pieza) -> logits."""

    def __init__(self, modelo, capacidad):
        self.m, self.cap = modelo, capacidad

    def inicio(self, x):
        if modelos.es_transformer(self.m.config):
            self.estado, lg = self.m.prefijo(x, self.cap)
            self._paso = lambda p: self.m.paso(p.to(DISP), self.estado)
            return lg
        esc = asrn.nucleo._Escritor(self.m)                    # memoria de lo ajeno: copia de la entrada
        lg = esc.inicio(x, capacidad=self.cap)
        self._paso = lambda p: esc.paso(p.cpu())                # como en asrn.escribir: la pieza llega de la CPU
        return lg

    def paso(self, pieza):
        return self._paso(pieza)


@torch.no_grad()
def generar_codicioso(modelo, x, n):
    """Las n piezas mas probables despues de x (1, L0), una por una (O(1) por pieza en ASRN, cache en el
    Transformer++). Devuelve (piezas, segundos del prefijo, ms por pieza nueva)."""
    pasos = _Pasos(modelo.eval(), x.shape[1] + n + 2)
    with _autocast():
        _sincronizar()
        t = time.perf_counter()
        lg = pasos.inicio(x.to(DISP).long())
        _sincronizar()
        t_prefijo = time.perf_counter() - t
        out = []
        t = time.perf_counter()
        for _ in range(n):
            sig = lg.float().argmax(-1)
            out.append(int(sig[0]))
            lg = pasos.paso(sig)
        _sincronizar()
    return out, t_prefijo, 1e3 * (time.perf_counter() - t) / max(n, 1)


def prueba_escritura(modelo, val, contextos, nuevos=32):
    filas = []
    for L0 in contextos:
        fila = {'contexto': L0}
        try:
            x = val[:L0].unsqueeze(0)
            generar_codicioso(modelo, x[:, :min(L0, 256)], 4)    # calentar los kernels
            _limpiar()
            if GPU:
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
            _, t_pre, ms = generar_codicioso(modelo, x, nuevos)
            fila.update(prefijo_s=t_pre, ms_por_pieza=ms,
                        memoria_gb=(torch.cuda.max_memory_allocated() - base) / 1e9 if GPU else None)
        except Exception as e:                                  # noqa: BLE001
            if not _sin_memoria(e):
                raise
            fila.update(prefijo_s=None, ms_por_pieza=None, memoria_gb=None)
        filas.append(fila)
        print(f'    contexto {L0:>6}: ' + ('sin memoria' if fila['ms_por_pieza'] is None else
                                          f"prefijo {fila['prefijo_s']:.3f} s, {fila['ms_por_pieza']:.2f} ms/pieza"),
              flush=True)
        _limpiar()
    return {'filas': filas, 'nuevos': nuevos, 'lote': 1}


# ----------------------------------------------------------------------------------------------------------------
# Correr todo y guardar
# ----------------------------------------------------------------------------------------------------------------

def opciones_por_omision(rapido=False):
    if rapido:                      # para revisar que todo corre (CPU, modelo chico): no son mediciones
        return dict(largos=(128, 256), largo_max=512, n_ventanas=2, ensayos=1, maximo=20, contextos=(64, 256),
                    largos_velocidad=(128, 256), piezas_velocidad=512, maximo_textos=2)
    return dict(largos=(1024, 2048, 4096, 8192, 16384, 32768), largo_max=32768, n_ventanas=16, ensayos=4,
                maximo=None, contextos=(1024, 4096, 16384, 65536), largos_velocidad=(1024, 2048, 4096, 8192, 16384,
                                                                                      32768),
                piezas_velocidad=16384, maximo_textos=20)


def correr(modelo, val, enc, salida, pruebas=PRUEBAS, idioma='en', fuente_larga='pg19', repetir=False, rapido=False,
           **cambios):
    """Corre las pruebas que falten y guarda cada una en salida/<asrn|transformer>/<prueba>.json."""
    o = {**opciones_por_omision(rapido), **cambios}
    nombre = modelos.nombre_modelo(modelo)
    carpeta = os.path.join(salida, CARPETAS[nombre])
    os.makedirs(carpeta, exist_ok=True)
    with open(os.path.join(carpeta, 'modelo.json'), 'w') as f:
        json.dump({'modelo': nombre, 'parametros': sum(p.numel() for p in modelo.parameters()),
                   'config': modelo.config, 'torch': torch.__version__,
                   'gpu': torch.cuda.get_device_name() if GPU else 'cpu'}, f, indent=1, default=str)
    modelo.eval()
    for prueba in pruebas:
        archivo = os.path.join(carpeta, f'{prueba}.json')
        if os.path.exists(archivo) and not repetir:
            print(f'{nombre} / {prueba}: ya esta ({archivo})')
            continue
        if prueba in SOLO_INGLES and idioma != 'en':
            print(f'{nombre} / {prueba}: se omite (es solo en ingles y los datos son "{idioma}")')
            continue
        print(f'{nombre} / {prueba}...', flush=True)
        t = time.time()
        try:
            if prueba == 'posiciones':
                r = prueba_posiciones(modelo, val, enc, o['largo_max'], o['n_ventanas'], fuente_larga,
                                      o['maximo_textos'])
            elif prueba == 'aguja':
                r = prueba_aguja(modelo, val, enc, o['largos'], o['ensayos'], idioma)
            elif prueba == 'cita':
                r = prueba_cita(modelo, val, enc, o['largos'], o['ensayos'])
            elif prueba == 'lambada':
                r = prueba_lambada(modelo, enc, o['maximo'])
            elif prueba in ('hellaswag', 'arc'):
                r = prueba_opcion_multiple(modelo, enc, prueba, o['maximo'])
            elif prueba == 'velocidad':
                r = prueba_velocidad(modelo, o['largos_velocidad'], o['piezas_velocidad'])
            elif prueba == 'escritura':
                r = prueba_escritura(modelo, val, o['contextos'])
            else:
                raise ValueError(f'prueba desconocida: {prueba} (son {", ".join(PRUEBAS)})')
        except RuntimeError as e:
            if 'no se pudo bajar' not in str(e):
                raise
            print(f'   se omite: {e}', flush=True)
            continue
        r['segundos'] = time.time() - t
        with open(archivo, 'w') as f:
            json.dump(r, f, indent=1)
        print(f'   {_linea(prueba, r)} ({r["segundos"] / 60:.1f} min)', flush=True)
        _limpiar()


def _linea(prueba, r):
    """Una linea con lo principal de cada prueba."""
    if prueba == 'posiciones':
        return 'perplejidad por contexto: ' + ', '.join(f'{k}: {v:.2f}' for k, v in
                                                        r['fineweb_val']['perplejidad_por_contexto'].items())
    if prueba == 'aguja':
        return 'clave acertada: ' + ', '.join(f'{k}: {100 * v:.0f}%' for k, v in r['acierto_por_largo'].items())
    if prueba == 'cita':
        return 'piezas bien: ' + ', '.join(f'{k}: {100 * v:.0f}% (control {100 * r["control_por_largo"][k]:.0f}%)'
                                           for k, v in r['piezas_bien_por_largo'].items())
    if prueba == 'lambada':
        return f"exactitud {100 * r['exactitud']:.2f}%, perplejidad {r['perplejidad']:.2f}"
    if prueba in ('hellaswag', 'arc'):
        return f"acc {100 * r['acc']:.2f}%, acc_norm {100 * r['acc_norm']:.2f}% (azar {100 * r['azar']:.0f}%)"
    return 'listo'


# ----------------------------------------------------------------------------------------------------------------
# Resumen: RESUMEN.md y graficas
# ----------------------------------------------------------------------------------------------------------------

def _leer_resultados(salida):
    res = {}
    for nombre, carpeta in CARPETAS.items():
        d = os.path.join(salida, carpeta)
        if not os.path.isdir(d):
            continue
        res[nombre] = {}
        for archivo in sorted(os.listdir(d)):
            if archivo.endswith('.json'):
                res[nombre][archivo[:-5]] = json.load(open(os.path.join(d, archivo)))
    return res


def _fmt(v, f='{:.2f}', pct=False):
    if v is None:
        return '—'
    return f.format(100 * v) + '%' if pct else f.format(v)


def _tabla(encabezado, filas):
    lineas = ['| ' + ' | '.join(encabezado) + ' |', '|' + '---|' * len(encabezado)]
    lineas += ['| ' + ' | '.join(str(c) for c in f) + ' |' for f in filas]
    return '\n'.join(lineas)


def resumir(salida, graficas=True):
    """Escribe salida/RESUMEN.md (y graficas .png) con lo que haya de los dos modelos. Devuelve el texto."""
    res = _leer_resultados(salida)
    nombres = list(res)
    if not nombres:
        raise SystemExit(f'no hay resultados en {salida}')
    t = ['# Experimento de 100 millones: ASRN contra Transformer++', '',
         f'Generado por `examples/train_100m/pruebas.py --resumir` el {time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}. '
         'Los datos crudos estan en las carpetas `asrn/` y `transformer/` (un .json por prueba).', '']
    filas = []
    for n in nombres:
        m = res[n].get('modelo', {})
        filas.append([n, f"{m.get('parametros', 0):,}", m.get('gpu', '?'), m.get('torch', '?')])
    t += ['## Modelos', '', _tabla(['Modelo', 'Parametros', 'GPU', 'PyTorch'], filas), '']

    def con(prueba):
        return [n for n in nombres if prueba in res[n]]

    if con('posiciones'):
        t += ['## Perplejidad segun el contexto', '',
              'Una pasada por ventanas largas; la perplejidad con contexto L es la media de las primeras L posiciones. '
              'Los dos modelos se entrenaron con textos de 1 024 piezas: lo de mas alla es extrapolacion de largo.', '']
        for fuente in ('fineweb_val', 'textos_largos'):
            datos = {n: res[n]['posiciones'].get(fuente) for n in con('posiciones')}
            datos = {n: d for n, d in datos.items() if d and 'perplejidad_por_contexto' in d}
            if not datos:
                continue
            ctx = list(next(iter(datos.values()))['perplejidad_por_contexto'])
            una = next(iter(datos.values()))
            titulo = 'Validacion de FineWeb' if fuente == 'fineweb_val' else 'Textos largos: ' + una.get('origen', '')
            t += [f"**{titulo}** ({una['textos']} textos de {una['largo']:,} piezas)", '',
                  _tabla(['Contexto'] + list(datos), [[c] + [_fmt(d['perplejidad_por_contexto'].get(c)) for d in
                                                             datos.values()] for c in ctx]), '']
    if con('aguja'):
        largos = list(res[con('aguja')[0]]['aguja']['acierto_por_largo'])
        t += ['## Aguja en el pajar (clave de 5 cifras en texto real)', '',
              f'Clave entera bien (cada pieza la mas probable); {len(PROFUNDIDADES)} profundidades por largo.', '',
              _tabla(['Largo'] + con('aguja'), [[L] + [_fmt(res[n]['aguja']['acierto_por_largo'].get(L), '{:.0f}', True)
                                                      for n in con('aguja')] for L in largos]), '']
    if con('cita'):
        r0 = res[con('cita')[0]]['cita']
        largos = list(r0['piezas_bien_por_largo'])
        enc_ = ['Largo']
        for n in con('cita'):
            enc_ += [f'{n}: piezas bien', f'{n}: pasaje entero', f'{n}: control']
        filas = []
        for L in largos:
            fila = [L]
            for n in con('cita'):
                r = res[n]['cita']
                fila += [_fmt(r['piezas_bien_por_largo'].get(L), '{:.1f}', True),
                         _fmt(r['entero_por_largo'].get(L), '{:.0f}', True),
                         _fmt(r['control_por_largo'].get(L), '{:.1f}', True)]
            filas.append(fila)
        t += ['## Copiar un pasaje del contexto', '',
              f"Se dan las primeras {r0['dados']} piezas de un pasaje de {r0['largo_pasaje']} que esta en el "
              'contexto; se cuentan las siguientes que el modelo acierta. Control: el mismo pasaje sin estar en el '
              'contexto.', '', _tabla(enc_, filas), '']
    filas = []
    for prueba, etiqueta in (('lambada', 'LAMBADA exactitud'), ('hellaswag', 'HellaSwag acc_norm'),
                             ('arc', 'ARC-Easy acc_norm')):
        if con(prueba):
            clave = 'exactitud' if prueba == 'lambada' else 'acc_norm'
            filas.append([etiqueta] + [_fmt(res[n].get(prueba, {}).get(clave), '{:.2f}', True) for n in nombres])
            if prueba == 'lambada':
                filas.append(['LAMBADA perplejidad'] + [_fmt(res[n].get(prueba, {}).get('perplejidad')) for n in nombres])
            else:
                filas.append([etiqueta.replace('acc_norm', 'acc')] +
                             [_fmt(res[n].get(prueba, {}).get('acc'), '{:.2f}', True) for n in nombres])
    if filas:
        t += ['## Pruebas estandar (cero ejemplos)', '', _tabla(['Prueba'] + nombres, filas), '',
              'Codigo propio con el formato de lm-evaluation-harness; las cifras se parecen a las de esa biblioteca, '
              'no son las mismas.', '']
    if con('velocidad'):
        largos = [f['largo'] for f in res[con('velocidad')[0]]['velocidad']['filas']]
        filas = []
        for L in largos:
            fila = [L]
            for n in con('velocidad'):
                f = next((f for f in res[n]['velocidad']['filas'] if f['largo'] == L), {})
                fila += [_fmt(f.get('piezas_por_s'), '{:,.0f}'), _fmt(f.get('memoria_gb'))]
            filas.append(fila)
        enc_ = ['Largo'] + [c for n in con('velocidad') for c in (f'{n} piezas/s', f'{n} GB')]
        t += ['## Velocidad de entrenamiento segun el largo', '',
              f"{res[con('velocidad')[0]]['velocidad']['piezas_por_paso']:,} piezas por paso, bf16 en GPU, sin compilar.", '',
              _tabla(enc_, filas), '']
    if con('escritura'):
        ctx = [f['contexto'] for f in res[con('escritura')[0]]['escritura']['filas']]
        filas = []
        for c in ctx:
            fila = [c]
            for n in con('escritura'):
                f = next((f for f in res[n]['escritura']['filas'] if f['contexto'] == c), {})
                fila += [_fmt(f.get('ms_por_pieza')), _fmt(f.get('prefijo_s'), '{:.3f}'), _fmt(f.get('memoria_gb'))]
            filas.append(fila)
        enc_ = ['Contexto'] + [c for n in con('escritura') for c in (f'{n} ms/pieza', f'{n} prefijo s', f'{n} GB')]
        t += ['## Escritura segun el contexto', '', 'Lote 1, bf16 en GPU, la pieza mas probable en cada paso.', '',
              _tabla(enc_, filas), '']
    texto = '\n'.join(t)
    with open(os.path.join(salida, 'RESUMEN.md'), 'w') as f:
        f.write(texto)
    if graficas:
        _graficas(res, salida)
    return texto


def _graficas(res, salida):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colores = {'ASRN': '#0d7465', 'Transformer++': '#c0562a'}

    def guardar(fig, nombre):
        fig.tight_layout()
        fig.savefig(os.path.join(salida, nombre), dpi=130)
        plt.close(fig)

    con = [n for n in res if 'posiciones' in res[n]]
    if con:
        fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
        for eje, fuente in zip(ejes, ('fineweb_val', 'textos_largos')):
            for n in con:
                d = res[n]['posiciones'].get(fuente)
                if d and 'perdida_por_tramo' in d:
                    x = [(f['desde'] + f['hasta']) / 2 for f in d['perdida_por_tramo']]
                    eje.plot(x, [f['perdida'] for f in d['perdida_por_tramo']], 'o-', color=colores[n], label=n)
            eje.axvline(1024, color='#888', ls=':', lw=1)
            eje.set_xscale('log', base=2)
            eje.set(title='Validacion de FineWeb' if fuente == 'fineweb_val' else 'Textos largos',
                    xlabel='posicion en el texto (piezas)', ylabel='perdida')
            eje.legend()
        guardar(fig, 'posiciones.png')
    for prueba, clave, titulo, nombre in (('aguja', 'acierto_por_largo', 'Aguja: clave entera bien', 'aguja.png'),
                                          ('cita', 'piezas_bien_por_largo', 'Copiar un pasaje: piezas bien',
                                           'cita.png')):
        con = [n for n in res if prueba in res[n]]
        if not con:
            continue
        fig, eje = plt.subplots(figsize=(6, 4))
        for n in con:
            d = res[n][prueba][clave]
            eje.plot([int(k) for k in d], [100 * v for v in d.values()], 'o-', color=colores[n], label=n)
            if prueba == 'cita':
                c = res[n][prueba]['control_por_largo']
                eje.plot([int(k) for k in c], [100 * v for v in c.values()], 'o--', color=colores[n], alpha=0.5,
                         label=f'{n} (control)')
        eje.axvline(1024, color='#888', ls=':', lw=1)
        eje.set_xscale('log', base=2)
        eje.set(title=titulo, xlabel='largo del texto (piezas)', ylabel='%', ylim=(-3, 103))
        eje.legend()
        guardar(fig, nombre)
    for prueba, x, y, titulo, nombre in (('velocidad', 'largo', 'piezas_por_s', 'Entrenar: piezas/s', 'velocidad.png'),
                                         ('escritura', 'contexto', 'ms_por_pieza', 'Escribir: ms por pieza nueva',
                                          'escritura.png')):
        con = [n for n in res if prueba in res[n]]
        if not con:
            continue
        fig, eje = plt.subplots(figsize=(6, 4))
        for n in con:
            filas = [f for f in res[n][prueba]['filas'] if f.get(y) is not None]
            eje.plot([f[x] for f in filas], [f[y] for f in filas], 'o-', color=colores[n], label=n)
        eje.set_xscale('log', base=2)
        eje.set(title=titulo, xlabel='piezas por texto' if x == 'largo' else 'piezas de contexto')
        eje.legend()
        guardar(fig, nombre)


# ----------------------------------------------------------------------------------------------------------------
# La demo del buscador
# ----------------------------------------------------------------------------------------------------------------

def _normalizar(t):
    return re.sub(r'\s+', ' ', t).strip()


def buscar(modelo, enc, ruta_o_paginas, frase, n_nuevos=40, max_piezas=131072):
    """Busca `frase` en un documento (ruta a .pdf/.txt, o lista de paginas) y pide al modelo que la continue.

    1. Busqueda exacta (sin distinguir mayusculas ni espacios): en que paginas aparece.
    2. El modelo lee el documento entero (las ultimas max_piezas piezas si es mas largo), luego un salto de linea y
       la frase, y escribe las n_nuevos piezas mas probables. Si la frase esta en el documento, ASRN deberia copiar
       lo que sigue; se compara con lo que de verdad sigue en el documento.
    Devuelve un diccionario con las apariciones, lo escrito, lo real y cuantas piezas coinciden."""
    paginas = _leer_documento(ruta_o_paginas) if isinstance(ruta_o_paginas, str) else list(ruta_o_paginas)
    paginas = [_normalizar(p) for p in paginas]
    texto = ' '.join(paginas)
    frase_n = _normalizar(frase)
    apariciones = []
    for i, p in enumerate(paginas):
        for m in re.finditer(re.escape(frase_n), p, flags=re.IGNORECASE):
            apariciones.append({'pagina': i + 1, 'contexto': p[max(0, m.start() - 60):m.end() + 60]})
    doc = enc.encode_ordinary(texto)
    recortado = len(doc) > max_piezas
    doc = doc[-max_piezas:]
    pregunta = enc.encode_ordinary('\n\n' + frase_n)
    x = torch.tensor([doc + pregunta])
    piezas, t_pre, ms = generar_codicioso(modelo, x, n_nuevos)
    escrito = enc.decode(piezas)
    real, coinciden = None, None
    m = re.search(re.escape(frase_n), texto, flags=re.IGNORECASE)
    if m:
        real_ids = enc.encode_ordinary(texto[m.end():m.end() + 8 * n_nuevos])[:n_nuevos]
        real = enc.decode(real_ids)
        coinciden = 0
        for a, b in zip(piezas, real_ids):
            if a != b:
                break
            coinciden += 1
    return {'apariciones': apariciones, 'piezas_documento': len(doc), 'recortado': recortado, 'escrito': escrito,
            'real': real, 'piezas_iguales_seguidas': coinciden, 'n_nuevos': n_nuevos, 'prefijo_s': t_pre,
            'ms_por_pieza': ms}


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('--modelo', help='archivo del modelo (asrn_100m.pt, transformer_100m.pt o un .mejor.pt)')
    a.add_argument('--datos', help='carpeta de preparar_fineweb.py (se usa solo la validacion)')
    a.add_argument('--salida', help='carpeta de los resultados')
    a.add_argument('--pruebas', default=','.join(PRUEBAS), help='las pruebas, separadas por comas')
    a.add_argument('--textos_largos', default='pg19', help="'pg19', una carpeta con .txt/.pdf o 'no'")
    a.add_argument('--largo_max', type=int, help='piezas de las ventanas de la prueba de posiciones')
    a.add_argument('--maximo', type=int, help='ejemplos como mucho en LAMBADA, HellaSwag y ARC')
    a.add_argument('--repetir', action='store_true', help='repite las pruebas que ya estan')
    a.add_argument('--rapido', action='store_true', help='tamanos chicos, para revisar que corre (no son mediciones)')
    a.add_argument('--resumir', metavar='DIR_PRUEBAS', help='solo junta los resultados en RESUMEN.md y graficas')
    o = a.parse_args(argv)
    if o.resumir:
        print(resumir(o.resumir))
        return
    if not (o.modelo and o.datos and o.salida):
        a.error('hacen falta --modelo, --datos y --salida (o --resumir)')
    torch.backends.cuda.matmul.allow_tf32 = True
    val, info = leer_validacion(o.datos)
    enc = obtener_tokenizador()
    modelo = modelos.cargar_modelo(o.modelo, DISP)
    print(f'{modelos.nombre_modelo(modelo)}: {sum(p.numel() for p in modelo.parameters()):,} parametros, '
          f'{val.numel():,} piezas de validacion ({info["fuente"]}), {DISP}')
    cambios = {k: v for k, v in (('largo_max', o.largo_max), ('maximo', o.maximo)) if v}
    correr(modelo, val, enc, o.salida, [p.strip() for p in o.pruebas.split(',') if p.strip()], idioma_de(info),
           None if o.textos_largos == 'no' else o.textos_largos, o.repetir, o.rapido, **cambios)
    resumir(o.salida)
    print(f'resumen en {os.path.join(o.salida, "RESUMEN.md")}')


if __name__ == '__main__':
    main()
