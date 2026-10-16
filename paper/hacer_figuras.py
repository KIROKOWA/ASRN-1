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
"""Hace las figuras del articulo (PDF vectorial, en ingles y en espanol) con los mismos numeros que resultados/.

    python articulo/hacer_figuras.py

Escribe articulo/figuras/en/*.pdf y articulo/figuras/es/*.pdf. Los datos vienen de archive_v89/resultados/corrida_5,
archive_v89/resultados/velocidad y articulo/datos/experimento_citas.json (el experimento sintetico de citas). El diagrama de la
capa sale de archive_v89/docs/arquitectura_capa.svg (traducido para la version en ingles); convertirlo a PDF necesita Playwright
con Chromium (si no esta, se salta y queda el PDF que ya habia). Necesita matplotlib."""
import json
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, os.path.join(RAIZ, 'archive_v89', 'resultados'))   # hacer_graficas y las corridas de v89

import hacer_graficas as hg                          # noqa: E402  (datos, colores y entidades del repositorio)

ANCHO = 6.3                                          # pulgadas: el ancho del texto en el articulo

TEXTOS = {
    'en': {
        'capa': 'ASRN layer', 'flash': 'Attention (FlashAttention)', 'ingenua': 'Naive attention (N×N)',
        'asrn': 'ASRN (every 2)', 'asrn1': 'ASRN (every 1)', 'transformer': 'Transformer', 'mamba': 'Mamba-2',
        'rwkv': 'RWKV-7', 'locales': 'Local blocks only', 'antes': 'ASRN before speed work',
        'largo': 'sequence length (tokens)', 'ms': 'time per forward + backward (ms)', 'gb': 'peak memory (GB)',
        'tiempo': 'time', 'memoria': 'memory', 'kps': 'training throughput (thousand tokens/s)',
        'largo_texto': 'tokens per sequence', 'ppl': 'perplexity (lower is better)',
        'como_entreno': '{L} tokens (training length)', 'cuatro': '{L} tokens (4×)',
        'acierto': 'copy accuracy', 'panel_copia': '{L} tokens ({k}×)',
        'racha': 'repetition streak ℓ (log scale)', 'logit': 'contribution to the gate logit',
        'semilla': 'seed {s}', 'max_datos': 'longest streak\nin the data (~9)',
        'historia': [('antes', 'Before speed work'), ('asrn1', 'Every 1'), ('asrn1', 'Every 1, compiled'),
                     ('asrn', 'Every 2 (default)'), ('asrn', 'Every 2, compiled'), ('transformer', 'Transformer'),
                     ('transformer', 'Transformer, compiled')],
        'mil': 'thousand tokens/s', 'sin_memoria': 'out of memory',
    },
    'es': {
        'capa': 'Capa ASRN', 'flash': 'Atención (FlashAttention)', 'ingenua': 'Atención ingenua (N×N)',
        'asrn': 'ASRN (cada 2)', 'asrn1': 'ASRN (cada 1)', 'transformer': 'Transformer', 'mamba': 'Mamba-2',
        'rwkv': 'RWKV-7', 'locales': 'Solo bloques locales', 'antes': 'ASRN antes de acelerar',
        'largo': 'largo del texto (piezas)', 'ms': 'tiempo de ida y vuelta (ms)', 'gb': 'memoria máxima (GB)',
        'tiempo': 'tiempo', 'memoria': 'memoria', 'kps': 'velocidad de entrenamiento (miles de piezas/s)',
        'largo_texto': 'piezas por texto', 'ppl': 'perplejidad (más bajo es mejor)',
        'como_entreno': '{L} piezas (como al entrenar)', 'cuatro': '{L} piezas (4×)',
        'acierto': 'aciertos al copiar', 'panel_copia': '{L} piezas ({k}×)',
        'racha': 'racha de repetición ℓ (escala logarítmica)', 'logit': 'aporte al logit de la puerta',
        'semilla': 'semilla {s}', 'max_datos': 'racha más larga\nen los datos (~9)',
        'historia': [('antes', 'Antes de acelerar'), ('asrn1', 'Cada 1'), ('asrn1', 'Cada 1, compilado'),
                     ('asrn', 'Cada 2 (por omisión)'), ('asrn', 'Cada 2, compilado'), ('transformer', 'Transformer'),
                     ('transformer', 'Transformer, compilado')],
        'mil': 'miles de piezas/s', 'sin_memoria': 'sin memoria',
    },
}

# Diagrama de la capa: las etiquetas de archive_v89/docs/arquitectura_capa.svg en ingles
DIAGRAMA_EN = {
    '8 tablas de casilleros': '8 bucket tables', 'confianza': 'confidence',
    'confirmación (contexto)': 'confirmation (context)', 'cuánto y cuán seguido se repite': 'how much and how often',
    'de 1, 2, 3 y 4': 'of 1, 2, 3 and 4', 'de la búsqueda': 'of the search', 'entre 0 y 1 · usa h': 'in (0, 1) · uses h',
    'escaneo asociativo': 'associative scan', 'estado normalizado': 'normalized state', 'grupos de piezas': 'token n-grams',
    'hash aprendido': 'learned hash', 'lo copiado': 'copied', 'mirar los 32 anteriores': 'look at the 32 previous',
    'núcleo de tiempo': 'time kernel', 'números de pieza → sufijo exacto (hasta 4)': 'token ids → exact suffix (up to 4)',
    'ordenar por casillero': 'sort by bucket', '>piezas<': '>tokens<', 'promedio': 'average', '>puerta<': '>gate<',
    'puerta · copiado': 'gate · copied', 'puntuar y elegir': 'score and select', 'racha ℓ': 'streak ℓ',
    'reloj propio': 'proper-time clock', '>reloj<': '>clock<', 'softmax por tabla': 'softmax per table',
    'trabajo O(N)': 'O(N) work', 'valores: el vector de la pieza que vino DESPUÉS': 'values: embedding of the NEXT token',
    'vistos · Hawkes': 'seen · Hawkes', 'ĥ = norma(h)': 'ĥ = LN(h)',
}


def _num(v, idioma):
    """262,144 en ingles; 262 144 en espanol."""
    return f'{v:,.0f}' if idioma == 'en' else hg._m(v)


def _estilo():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.titlesize': 8.5,
        'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': '#52514e', 'text.color': '#0b0b0b',
        'xtick.color': '#c3c2b7', 'ytick.color': '#c3c2b7', 'xtick.labelcolor': '#52514e',
        'ytick.labelcolor': '#52514e', 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': '#e6e5df', 'grid.linewidth': 0.6, 'axes.axisbelow': True,
        'xtick.major.size': 0, 'ytick.major.size': 0, 'xtick.minor.size': 0, 'ytick.minor.size': 0,
        'legend.frameon': False, 'pdf.fonttype': 42, 'figure.dpi': 150,
    })


def _color(i):
    return hg.COLORES[hg.ENTIDADES[i][1]][0]


def _guardar(fig, idioma, nombre):
    import matplotlib.pyplot as plt
    carpeta = os.path.join(AQUI, 'figuras', idioma)
    os.makedirs(carpeta, exist_ok=True)
    fig.savefig(os.path.join(carpeta, nombre + '.pdf'), bbox_inches='tight', pad_inches=0.02,
                metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def _lineas(ax, series, T, guiones=True):
    import matplotlib.ticker as tk
    for i, pts in series:
        pts = [p for p in pts if p[1] is not None]
        g = hg.ENTIDADES[i][2] and guiones
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=_color(i), lw=1.6, ls=(0, (4, 2)) if g else '-',
                marker='o', ms=3.6, mfc='white' if g else _color(i), mec=_color(i) if g else 'white', mew=0.9,
                label=T[i], zorder=3)
    ax.set_xscale('log', base=2)
    ax.xaxis.set_major_formatter(tk.FuncFormatter(lambda v, _: hg._k(v)))
    ax.xaxis.set_minor_locator(tk.NullLocator())
    ax.grid(axis='x', visible=False)


def fig_capa(D, idioma):
    import matplotlib.pyplot as plt
    import matplotlib.ticker as tk
    T = TEXTOS[idioma]
    orden = [i for i in ['capa', 'flash', 'mamba', 'rwkv', 'ingenua'] if i in D['capa']['series']]
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO, 2.7))
    for ax, k, etiqueta in ((ejes[0], 1, T['ms']), (ejes[1], 2, T['gb'])):
        _lineas(ax, [(i, [[p[0], p[k]] for p in D['capa']['series'][i]]) for i in orden], T)
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(tk.LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(tk.FuncFormatter(lambda v, _: f'{v:g}'))
        ax.yaxis.set_minor_locator(tk.NullLocator())
        ax.xaxis.set_major_locator(tk.FixedLocator([1024 * 4 ** j for j in range(5)]))
        ax.set_xlabel(T['largo'])
        ax.set_ylabel(etiqueta)
    manijas, nombres = ejes[0].get_legend_handles_labels()
    fig.legend(manijas, nombres, loc='upper center', ncol=5, handlelength=1.8, columnspacing=1.0,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=2.0, rect=(0, 0, 1, 0.9))
    _guardar(fig, idioma, 'capa')


def fig_modelo(D, idioma):
    import matplotlib.pyplot as plt
    import matplotlib.ticker as tk
    T = TEXTOS[idioma]
    s = D['modelo']['series']
    orden = [i for i in ['asrn', 'asrn1', 'transformer', 'mamba', 'rwkv'] if i in s]
    fig, ax = plt.subplots(figsize=(ANCHO * 0.62, 2.4))
    _lineas(ax, [(i, [[p[0], p[1] / 1e3] for p in s[i]]) for i in orden], T)
    ax.set_ylim(0, 255)
    ax.yaxis.set_major_locator(tk.MultipleLocator(50))
    ax.set_xlabel(T['largo_texto'])
    ax.set_ylabel(T['kps'])
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), handlelength=2.2)
    fig.tight_layout()
    _guardar(fig, idioma, 'modelo')


def fig_texto(D, idioma):
    import matplotlib.pyplot as plt
    T = TEXTOS[idioma]
    r = D['texto']['resumen']
    L = D['texto']['largo']
    filas = [i for i in hg.ORDEN if i in r]
    fig, ejes = plt.subplots(1, 2, figsize=(ANCHO, 1.9), sharey=True)
    for ax, largo, titulo in ((ejes[0], L, T['como_entreno']), (ejes[1], 4 * L, T['cuatro'])):
        ys = list(range(len(filas)))[::-1]
        for y, i in zip(ys, filas):
            m, d = r[i][str(largo)]
            ax.errorbar(m, y, xerr=d, fmt='o', color=_color(i), mec='white', mew=0.8, ms=5, elinewidth=1.4,
                        capsize=2.5, zorder=3)
            ax.annotate(f'{m:.1f}', (m + d, y), xytext=(5, 0), textcoords='offset points', va='center', fontsize=7.5)
        ax.set_yticks(ys, [T[i] for i in filas])
        ax.set_ylim(-0.6, len(filas) - 0.4)
        ax.grid(axis='y', visible=False)
        ax.set_title(titulo.format(L=_num(largo, idioma)), loc='left', color='#52514e')
        ax.set_xlabel(T['ppl'])
        lo, hi = hg._rango_puntos([(i, r[i]) for i in filas], largo)
        ax.set_xlim(lo, hi)
    fig.tight_layout(w_pad=1.5)
    _guardar(fig, idioma, 'texto')


def fig_copia(D, idioma):
    import matplotlib.pyplot as plt
    import matplotlib.ticker as tk
    T = TEXTOS[idioma]
    r = D['copia']['resumen']
    L = D['copia']['largo']
    filas = [i for i in hg.ORDEN if i in r]
    fig, ejes = plt.subplots(1, 3, figsize=(ANCHO, 1.9), sharey=True)
    for ax, k in zip(ejes, (1, 4, 16)):
        ys = list(range(len(filas)))[::-1]
        for y, i in zip(ys, filas):
            v = 100 * r[i][str(k * L)][0]
            ax.barh(y, v, height=0.62, color=_color(i), zorder=3)
            ax.text(v + 2.5, y, f'{v:.1f}%' if v < 10 else f'{v:.0f}%', va='center', fontsize=7)
        ax.set_yticks(ys, [T[i] for i in filas])
        ax.set_xlim(0, 128)
        ax.xaxis.set_major_locator(tk.FixedLocator([0, 50, 100]))
        ax.xaxis.set_major_formatter(tk.FuncFormatter(lambda v, _: f'{v:.0f}%'))
        ax.grid(axis='y', visible=False)
        ax.set_title(T['panel_copia'].format(L=_num(k * L, idioma), k=k), loc='left', color='#52514e')
    ejes[1].set_xlabel(T['acierto'])
    fig.tight_layout(w_pad=1.0)
    _guardar(fig, idioma, 'copia')


def fig_historia(D, idioma):
    import matplotlib.pyplot as plt
    T = TEXTOS[idioma]
    valores = [v for _, _, v in D['historia']['filas']]
    fig, ax = plt.subplots(figsize=(ANCHO * 0.75, 2.2))
    filas = T['historia']
    ys = list(range(len(filas)))[::-1]
    for y, (i, _), v in zip(ys, filas, valores):
        ax.barh(y, v / 1e3, height=0.62, color=_color(i), zorder=3)
        ax.text(v / 1e3 + 4, y, f'{v / 1e3:.1f}', va='center', fontsize=7)
    ax.set_yticks(ys, [n for _, n in filas])
    ax.set_xlim(0, 300)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel(T['mil'])
    fig.tight_layout()
    _guardar(fig, idioma, 'historia')


def fig_racha(idioma):
    import math
    import matplotlib.pyplot as plt
    T = TEXTOS[idioma]
    with open(os.path.join(AQUI, 'datos', 'experimento_citas.json')) as f:
        cita = json.load(f)
    fig, ax = plt.subplots(figsize=(ANCHO * 0.7, 2.2))
    for k, (semilla, curva) in enumerate(sorted(cita['respuesta_racha'].items())):
        xs = [math.log1p(r) for r, _ in curva]
        ax.plot(xs, [u for _, u in curva], color=_color(('capa', 'flash')[k % 2]), lw=1.6, marker='o', ms=3.4,
                mec='white', mew=0.8, label=T['semilla'].format(s=semilla), zorder=3)
    x9 = math.log1p(9)
    ax.axvline(x9, color='#898781', lw=0.9, ls=(0, (3, 2)))
    ax.axvspan(x9, math.log1p(256) + 0.1, color='#f0efec', zorder=0)
    ax.text(x9 + 0.08, 0.97, T['max_datos'], transform=ax.get_xaxis_transform(), va='top', fontsize=7,
            color='#52514e')
    marcas = [0, 1, 2, 5, 9, 20, 50, 100, 256]
    ax.set_xticks([math.log1p(m) for m in marcas], [str(m) for m in marcas])
    ax.set_xlim(-0.1, math.log1p(256) + 0.1)
    ax.axhline(0, color='#c3c2b7', lw=0.8)
    ax.set_xlabel(T['racha'])
    ax.set_ylabel(T['logit'])
    ax.legend(loc='lower left')
    fig.tight_layout()
    _guardar(fig, idioma, 'racha')


def diagrama(idioma):
    """archive_v89/docs/arquitectura_capa.svg -> PDF (traducido al ingles para 'en'). Necesita Playwright con Chromium."""
    with open(os.path.join(RAIZ, 'archive_v89', 'docs', 'arquitectura_capa.svg')) as f:
        svg = f.read()
    if idioma == 'en':
        for a, b in sorted(DIAGRAMA_EN.items(), key=lambda e: -len(e[0])):
            svg = svg.replace(a, b)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print('   (sin Playwright: el diagrama no se regenera)')
        return
    destino = os.path.join(AQUI, 'figuras', idioma, 'capa_diagrama.pdf')
    html = ('<html><head><style>@page{size:1040px 520px;margin:0}html,body{margin:0}</style></head><body>'
            + svg.split('?>', 1)[-1] + '</body></html>')
    with sync_playwright() as p:
        ruta = os.environ.get('CHROMIUM')
        if not ruta and os.path.exists('/opt/pw-browsers/chromium'):
            ruta = '/opt/pw-browsers/chromium'
        b = p.chromium.launch(executable_path=ruta, args=['--disable-gpu', '--no-sandbox']) if ruta else \
            p.chromium.launch()
        pg = b.new_page()
        pg.set_content(html)
        pg.pdf(path=destino, width='1040px', height='520px', print_background=True)
        b.close()


def main():
    _estilo()
    D = hg.juntar_datos()
    for idioma in TEXTOS:
        for hacer in (fig_capa, fig_modelo, fig_texto, fig_copia, fig_historia):
            hacer(D, idioma)
        if os.path.exists(os.path.join(AQUI, 'datos', 'experimento_citas.json')):
            fig_racha(idioma)
        else:
            print('   (falta datos/experimento_citas.json: sin la figura de la racha)')
        diagrama(idioma)
        print(f'figuras/{idioma}: listas')


if __name__ == '__main__':
    main()
