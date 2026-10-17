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
"""Hace las graficas de los resultados de ASRN con los resultados.json de las corridas en GPU (las corridas de
desarrollo de v89, archivadas en history/results/).

    python history/results/hacer_graficas.py [--corrida DIR] [--salida DIR]

Escribe (en history/results/, o en --salida):
  graficas/*_claro.svg, *_oscuro.svg   graficas fijas (el README muestra la clara o la oscura segun el tema de GitHub)
  graficas.html                        todas las graficas, interactivas: pasar el raton muestra los numeros, la
                                       leyenda prende y apaga cada modelo y cada grafica tiene su tabla. Se abre en
                                       cualquier navegador, sin internet.

Lee history/results/corrida_5 (ASRN contra Transformer, Mamba-2 y RWKV-7; otra corrida completa del cuaderno grande
con --corrida), history/results/bloques_1 (variantes del bloque local) y
history/results/velocidad/velocidad_compilada.json (la velocidad de ASRN paso a paso, en una misma sesion). El
cuaderno de verificacion de v89 (pruebas_gpu_a100.ipynb, retirado en 1.0) lo corria al final con su propia corrida.
Necesita matplotlib."""
import argparse
import json
import os

AQUI = os.path.dirname(os.path.abspath(__file__))
CARPETA_SVG = os.path.join(AQUI, 'graficas')          # main() la cambia con --salida

# Paleta validada para que se distinga con daltonismo (claro, oscuro). Cada modelo tiene SIEMPRE el mismo color.
COLORES = {
    'azul': ('#2a78d6', '#3987e5'),
    'azul_suave': ('#86b6ef', '#1c5cab'),
    'naranja': ('#eb6834', '#d95926'),
    'aqua': ('#1baf7a', '#199e70'),
    'amarillo': ('#eda100', '#c98500'),
    'magenta': ('#e87ba4', '#d55181'),
    'gris': ('#898781', '#898781'),
}
TEMAS = {
    'claro': dict(i=0, fondo='#fcfcfb', tinta='#0b0b0b', tinta2='#52514e', apagado='#898781', reja='#e1e0d9',
                  eje='#c3c2b7'),
    'oscuro': dict(i=1, fondo='#1a1a19', tinta='#ffffff', tinta2='#c3c2b7', apagado='#898781', reja='#2c2c2a',
                   eje='#383835'),
}
# id: (nombre en las graficas, color, linea punteada)
ENTIDADES = {
    'asrn': ('ASRN (cada 2)', 'azul', False),
    'asrn1': ('ASRN (cada 1)', 'azul_suave', True),
    'capa': ('Capa ASRN', 'azul', False),
    'transformer': ('Transformer', 'naranja', False),
    'flash': ('Atención (FlashAttention)', 'naranja', False),
    'mamba': ('Mamba-2', 'aqua', False),
    'rwkv': ('RWKV-7', 'amarillo', False),
    'ingenua': ('Atención ingenua (N×N)', 'magenta', False),
    'locales': ('Solo bloques locales', 'gris', False),
    'antes': ('ASRN antes de acelerar', 'gris', False),
}
# nombre en resultados.json -> id. 'ASRN' es la forma por omision (cada 2); en las corridas 4 y 5, que tambien tienen
# 'ASRN cada 2', 'ASRN' era la forma de antes (cada 1): juntar_datos lo decide segun la corrida.
NOMBRES = {
    'ASRN cada 2': 'asrn', 'ASRN': 'asrn', 'Transformer': 'transformer', 'Transformer (FlashAttention)': 'transformer',
    'Mamba-2': 'mamba', 'RWKV-7': 'rwkv', 'Solo bloques locales': 'locales',
}
NOMBRES_CAPA = {'ASRN': 'capa', 'Atención (FlashAttention)': 'flash', 'Atención ingenua (matriz N×N)': 'ingenua',
                'Mamba-2': 'mamba', 'RWKV-7': 'rwkv'}
ORDEN = ['asrn', 'asrn1', 'transformer', 'mamba', 'rwkv', 'locales']


def _leer(ruta):
    if os.path.isdir(ruta):
        ruta = os.path.join(ruta, 'resultados.json')
    with open(ruta) as f:
        return json.load(f)


def _gpu(entorno):
    g = entorno.get('gpu', '')
    mem = '80 GB' if '80GB' in g else '40 GB' if '40GB' in g else ''
    torch = entorno.get('torch', '').split('+')[0]
    return f'A100 de {mem}, PyTorch {torch}'


def _millones(corridas, modelo):
    """'~45 millones' (o '~30 mil' si es chico): el tamano del modelo de ASRN en esas corridas."""
    p = [c['parametros'] for c in corridas if c['modelo'] == modelo]
    if not p:
        return '?'
    return f'~{p[0] / 1e6:.0f} millones' if p[0] >= 1e6 else f'~{p[0] / 1e3:.0f} mil'


def juntar_datos(corrida=os.path.join(AQUI, 'corrida_5'), bloques=os.path.join(AQUI, 'bloques_1'),
                 velocidad=os.path.join(AQUI, 'velocidad', 'velocidad_compilada.json')):
    """Todos los numeros que usan las graficas, en una sola estructura (la misma para las SVG y la pagina)."""
    c5, b1, vel = _leer(corrida), _leer(bloques), _leer(velocidad)
    faltan = [k for k in ('capa', 'modelo', 'texto', 'copia') if not (c5.get(k) or {}).get('filas' if k in (
        'capa', 'modelo') else 'resumen')]
    if faltan:
        raise SystemExit(f'{corrida}: la corrida no tiene {", ".join(faltan)} (hace falta el cuaderno grande completo, '
                         'con HACER_TEXTO_REAL = True y BLOQUES = False)')
    vistos = set(c5['texto']['resumen']) | set(c5['copia']['resumen']) | {f['modelo'] for f in c5['modelo']['filas']}
    nombres = dict(NOMBRES, ASRN='asrn1' if 'ASRN cada 2' in vistos else 'asrn')

    capa = {}
    for f in c5['capa']['filas']:
        if f['contendiente'] not in NOMBRES_CAPA or 'error' in f:
            continue
        i = NOMBRES_CAPA[f['contendiente']]
        capa.setdefault(i, []).append([f['largo'], None if f.get('sin_memoria') else f['segundos'] * 1e3,
                                       None if f.get('sin_memoria') else f['memoria_gb']])
    sin_memoria = {NOMBRES_CAPA[f['contendiente']]: f['largo'] for f in c5['capa']['filas']
                   if f.get('sin_memoria') and f['contendiente'] in NOMBRES_CAPA}

    modelo = {}
    for f in c5['modelo']['filas']:
        if f['modelo'] in nombres and 'piezas_por_s' in f:
            modelo.setdefault(nombres[f['modelo']], []).append([f['largo'], f['piezas_por_s'], f['memoria_total_gb']])
    parametros = {nombres[k]: v for k, v in c5['modelo']['parametros'].items() if k in nombres}

    def resumen(r):
        return {nombres[k]: v for k, v in r.items() if k in nombres}

    D_texto, D_copia = resumen(c5['texto']['resumen']), resumen(c5['copia']['resumen'])
    for parte, ids in (('capa', capa), ('modelo', modelo), ('texto', D_texto), ('copia', D_copia)):
        falta = [ENTIDADES[i][0] for i in (('capa', 'flash', 'mamba', 'rwkv') if parte == 'capa' else
                                            ('asrn', 'transformer', 'mamba', 'rwkv')) if i not in ids]
        if falta:
            raise SystemExit(f'{corrida}: en "{parte}" faltan {", ".join(falta)} (Mamba-2 y RWKV-7 piden '
                             'PROBAR_LINEALES = True y una GPU)')

    f1024 = vel['modelo']['filas'][0]
    historia = [
        ('antes', 'Antes de acelerar (v89 original)', f1024['antes_piezas_s']),
        ('asrn1', 'Cada 1', f1024['ahora_piezas_s']),
        ('asrn1', 'Cada 1, compilado', f1024['ahora_compilado_piezas_s']),
        ('asrn', 'Cada 2 (por omisión)', f1024['cada2_piezas_s']),
        ('asrn', 'Cada 2, compilado', f1024['cada2_compilado_piezas_s']),
        ('transformer', 'Transformer', f1024['transformer_piezas_s']),
        ('transformer', 'Transformer, compilado', f1024['transformer_compilado_piezas_s']),
    ]

    nombres_bloque = {'ASRN': 'Convolución (por omisión)', 'ASRN memoria': 'Memoria',
                      'ASRN memoria + puerta': 'Memoria + puerta', 'ASRN canal': 'Convolución por canal',
                      'ASRN canal + puerta': 'Por canal + puerta'}
    bloques = [{'id': 'capa' if k == 'ASRN' else 'locales', 'nombre': nombres_bloque[k],
                'sigue': k in ('ASRN', 'ASRN memoria'),
                'texto': b1['texto']['resumen'][k], 'copia': b1['copia']['resumen'][k]}
               for k in ['ASRN', 'ASRN memoria', 'ASRN memoria + puerta', 'ASRN canal', 'ASRN canal + puerta']]
    asrn_json = 'ASRN cada 2' if 'ASRN cada 2' in vistos else 'ASRN'

    return {
        'entidades': {k: {'nombre': n, 'color': c, 'guion': g} for k, (n, c, g) in ENTIDADES.items()},
        'capa': {'series': capa, 'sin_memoria': sin_memoria, 'd': c5['capa']['d'], 'cabezas': c5['capa']['cabezas'],
                 'entorno': _gpu(c5['entorno'])},
        'modelo': {'series': modelo, 'parametros': parametros, 'piezas_por_paso': c5['modelo']['piezas_por_paso'],
                   'entorno': _gpu(c5['entorno'])},
        'historia': {'filas': historia, 'entorno': _gpu(vel['entorno'])},
        'texto': {'resumen': D_texto, 'semillas': len(c5['texto']['semillas']),
                  'piezas': c5['texto']['piezas_planeadas'], 'fuente': c5['texto']['fuente'],
                  'largo': c5['texto']['largo'], 'millones': _millones(c5['texto']['corridas'], asrn_json)},
        'copia': {'resumen': D_copia, 'semillas': len(c5['copia']['semillas']), 'largo': c5['copia']['largo'],
                  'pasos': c5['copia']['pasos'], 'millones': _millones(c5['copia']['corridas'], asrn_json)},
        'bloques': {'filas': bloques, 'entorno': _gpu(b1['entorno']), 'semillas': len(b1['texto']['semillas']),
                    'millones': _millones(b1['texto']['corridas'], 'ASRN')},
        'fecha': c5['entorno']['fecha'][:10],
        'entorno': _gpu(c5['entorno']),
    }


# ----------------------------------------------------------------------------------------------- graficas fijas

def _m(v, dec=0):
    """Numero con espacio de miles (262 144), como en el resto de los textos."""
    return f'{v:,.{dec}f}'.replace(',', '\u00a0')


def _cantidad(n):
    return f'{n / 1e6:.0f} millones' if n >= 1e6 else f'{_m(n / 1e3)} mil'


def _k(v):
    return f'{v / 1024:.0f}k' if v >= 1024 else f'{v:.0f}'


def _estilo(t):
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9.5,
        'figure.facecolor': t['fondo'], 'axes.facecolor': t['fondo'], 'savefig.facecolor': t['fondo'],
        'axes.edgecolor': t['eje'], 'axes.labelcolor': t['tinta2'], 'text.color': t['tinta'],
        'xtick.color': t['eje'], 'ytick.color': t['eje'], 'xtick.labelcolor': t['apagado'],
        'ytick.labelcolor': t['apagado'], 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.spines.left': False, 'axes.grid': True, 'grid.color': t['reja'], 'grid.linewidth': 0.8,
        'axes.axisbelow': True, 'xtick.major.size': 0, 'ytick.major.size': 0, 'xtick.minor.size': 0,
        'ytick.minor.size': 0, 'legend.frameon': False, 'svg.hashsalt': 'asrn', 'svg.fonttype': 'path',
        'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
    })


def _color(i, t):
    return COLORES[ENTIDADES[i][1]][t['i']]


def _figura(t, titulo, subtitulo, nota, alto_grafica, arriba_extra=0.34):
    """Figura de 8.4 pulgadas de ancho con titulo, subtitulo (en las lineas que necesite) y nota al pie. Devuelve la
    figura y (abajo, arriba) del espacio para las graficas, en fraccion de la figura."""
    import textwrap
    import matplotlib.pyplot as plt
    sub = textwrap.wrap(subtitulo, 112)
    pie = textwrap.wrap(nota, 150)
    arriba = 0.46 + 0.18 * len(sub) + 0.1 + arriba_extra
    abajo = 0.58 + 0.13 * len(pie)
    H = arriba + alto_grafica + abajo
    fig = plt.figure(figsize=(8.4, H))
    x = 0.14 / 8.4
    fig.text(x, 1 - 0.16 / H, titulo, fontsize=12.5, weight='bold', color=t['tinta'], va='top')
    fig.text(x, 1 - 0.46 / H, '\n'.join(sub), fontsize=9, color=t['tinta2'], va='top', linespacing=1.45)
    fig.text(x, 0.12 / H, '\n'.join(pie), fontsize=7.5, color=t['apagado'], va='bottom', linespacing=1.4)
    return fig, (abajo / H, 1 - arriba / H)


def _guardar(fig, nombre, tema):
    import matplotlib.pyplot as plt
    os.makedirs(CARPETA_SVG, exist_ok=True)
    fig.savefig(os.path.join(CARPETA_SVG, f'{nombre}_{tema}.svg'), metadata={'Date': None})
    plt.close(fig)


def _etiquetas_finales(ax, fig, t, puntos):
    """Pone el nombre de cada serie al final de su linea, sin que se encimen. puntos: [(x, y, texto)]."""
    if not puntos:
        return
    a_pix = ax.transData.transform
    ys = sorted(((a_pix((x, y))[1], x, y, txt) for x, y, txt in puntos), key=lambda e: e[0])
    hueco = 13 * fig.dpi / 72                                    # 13 puntos entre etiquetas
    pos = [ys[0][0]]
    for e in ys[1:]:
        pos.append(max(e[0], pos[-1] + hueco))
    sobra = pos[-1] - ax.get_window_extent().y1                  # si se salen por arriba, bajar todo
    if sobra > 0:
        pos = [p - sobra for p in pos]
    for p, (y_pix, x, y, txt) in zip(pos, ys):
        ax.annotate(txt, xy=(x, y), xytext=(9, (p - y_pix) * 72 / fig.dpi), textcoords='offset points',
                    va='center', ha='left', fontsize=8.5, color=t['tinta2'], annotation_clip=False)


def _lineas(ax, fig, t, series, xlog=True, ylog=False):
    import matplotlib.ticker as tk
    finales = []
    for i, pts in series:
        pts = [p for p in pts if p[1] is not None]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        c = _color(i, t)
        guion = ENTIDADES[i][2]
        ax.plot(xs, ys, color=c, lw=2, ls=(0, (5, 3)) if guion else '-', solid_capstyle='round', zorder=3,
                label=ENTIDADES[i][0])
        ax.scatter(xs, ys, s=34, color=t['fondo'] if guion else c, edgecolors=c if guion else t['fondo'],
                   linewidths=1.6 if guion else 2, zorder=4)
        finales.append((xs[-1], ys[-1], ENTIDADES[i][0]))
    if xlog:
        ax.set_xscale('log', base=2)
    if ylog:
        ax.set_yscale('log')
    ax.xaxis.set_major_formatter(tk.FuncFormatter(lambda v, _: _k(v)))
    ax.xaxis.set_minor_locator(tk.NullLocator())
    ax.grid(axis='x', visible=False)
    return finales


def svg_capa(D, tema):
    import matplotlib.ticker as tk
    t = TEMAS[tema]
    _estilo(t)
    s = D['capa']['series']
    orden = [i for i in ['capa', 'flash', 'mamba', 'rwkv', 'ingenua'] if i in s]
    largo = max(p[0] for p in s['capa'])
    v = {i: dict((p[0], p[1]) for p in s[i]) for i in orden}
    fig, (y0, y1) = _figura(
        t, 'Una capa sola: el tiempo de ASRN casi no crece con el largo',
        f'A {_m(largo)} piezas la capa ASRN tarda {v["capa"][largo]:.0f} ms y FlashAttention {_m(v["flash"][largo])} ms '
        f'({v["flash"][largo] / v["capa"][largo]:.0f} veces más). Con textos cortos FlashAttention es más rápida.'
        + (f' La atención ingenua se queda sin memoria desde {_m(D["capa"]["sin_memoria"]["ingenua"])} piezas.'
           if 'ingenua' in D['capa']['sin_memoria'] else ''),
        f'Ida y vuelta (calcular y aprender) de una capa: ancho {D["capa"]["d"]}, {D["capa"]["cabezas"]} cabezas, lote 1, '
        f'bf16. {D["capa"]["entorno"]}. Escala logarítmica en los dos ejes.', 3.1)
    ax = fig.add_axes([0.085, y0, 0.67, y1 - y0])
    fin = _lineas(ax, fig, t, [(i, [[p[0], p[1]] for p in s[i]]) for i in orden], ylog=True)
    ax.yaxis.set_major_locator(tk.LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(tk.FuncFormatter(lambda x, _: _m(x) if x >= 1 else f'{x:g}'))
    ax.yaxis.set_minor_locator(tk.NullLocator())
    ax.set_xlabel('largo del texto (piezas; 1k = 1 024)')
    ax.set_ylabel('milisegundos')
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.02), ncol=5, fontsize=8, handlelength=1.8, columnspacing=1.1,
              labelcolor=t['tinta2'], borderaxespad=0.2)
    fig.canvas.draw()
    _etiquetas_finales(ax, fig, t, [f for f in fin if f[0] == largo])    # la que se queda sin memoria va en la leyenda
    _guardar(fig, 'capa_tiempo', tema)


def svg_modelo(D, tema):
    import matplotlib.ticker as tk
    t = TEMAS[tema]
    _estilo(t)
    s = D['modelo']['series']
    orden = [i for i in ['asrn', 'asrn1', 'transformer', 'mamba', 'rwkv'] if i in s]
    v = {i: dict((p[0], p[1]) for p in s[i]) for i in orden}
    lmax = max(v['asrn'])
    fig, (y0, y1) = _figura(
        t, 'Entrenar un modelo de 50 millones: ASRN va igual de rápido con textos largos',
        f'Con textos de {_m(lmax)} piezas: ASRN {v["asrn"][lmax] / 1e3:.0f} mil piezas/s, Transformer '
        f'{v["transformer"][lmax] / 1e3:.0f} mil, Mamba-2 {v["mamba"][lmax] / 1e3:.0f} mil y RWKV-7 '
        f'{v["rwkv"][lmax] / 1e3:.0f} mil.' + (' ASRN (cada 1) es la forma de antes, con una capa ASRN por bloque.'
                                                if 'asrn1' in s else ''),
        f'{_m(D["modelo"]["piezas_por_paso"])} piezas por paso (lote × largo), bf16, sin compilar. '
        f'{D["modelo"]["entorno"]}. Más alto es mejor.', 3.1)
    ax = fig.add_axes([0.085, y0, 0.67, y1 - y0])
    fin = _lineas(ax, fig, t, [(i, [[p[0], p[1] / 1e3] for p in s[i]]) for i in orden])
    ax.set_ylim(0, 260)
    ax.yaxis.set_major_locator(tk.MultipleLocator(50))
    ax.set_xlabel('largo de cada texto (piezas; 1k = 1 024)')
    ax.set_ylabel('miles de piezas por segundo')
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.02), ncol=5, fontsize=8, handlelength=2.2, columnspacing=1.1,
              labelcolor=t['tinta2'], borderaxespad=0.2)
    fig.canvas.draw()
    _etiquetas_finales(ax, fig, t, fin)
    _guardar(fig, 'modelo_velocidad', tema)


def _barras_h(ax, t, filas, fmt, xmax, color_fila):
    """Barras horizontales; filas: [(id, nombre, valor)] de arriba hacia abajo."""
    ys = list(range(len(filas)))[::-1]
    for y, (i, _, v) in zip(ys, filas):
        ax.barh(y, v, height=0.62, color=color_fila(i), zorder=3)
        ax.text(v + xmax * 0.015, y, fmt(v), va='center', ha='left', fontsize=8.5, color=t['tinta'])
    ax.set_yticks(ys, [n for _, n, _ in filas])
    ax.tick_params(axis='y', labelcolor=t['tinta2'], labelsize=9)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, len(filas) - 0.4)
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', visible=True)
    ax.spines['bottom'].set_visible(False)


def svg_historia(D, tema):
    import matplotlib.ticker as tk
    t = TEMAS[tema]
    _estilo(t)
    filas = [(i, n, v / 1e3) for i, n, v in D['historia']['filas']]
    v = {n: x for _, n, x in filas}
    antes, mejor = v['Antes de acelerar (v89 original)'], v['Cada 2, compilado']
    fig, (y0, y1) = _figura(
        t, 'Cómo se aceleró ASRN',
        f'De {antes:.0f} mil a {mejor:.0f} mil piezas por segundo: {mejor / antes:.1f} veces más rápido. Con textos cortos '
        f'el Transformer compilado sigue adelante ({v["Transformer, compilado"]:.0f} mil); con textos largos, no '
        '(gráfica anterior).',
        f'Todo en la misma sesión: modelo de 50 millones, textos de 1 024 piezas, lote 32, bf16, {D["historia"]["entorno"]}. '
        '"Compilado" es torch.compile (por partes en ASRN).', 3.0, arriba_extra=0.1)
    ax = fig.add_axes([0.31, y0, 0.6, y1 - y0])
    _barras_h(ax, t, filas, lambda x: f'{x:.0f} mil', 310, lambda i: _color(i, t))
    ax.xaxis.set_major_locator(tk.MultipleLocator(50))
    ax.set_xlabel('miles de piezas por segundo (más alto es mejor)')
    _guardar(fig, 'historia_velocidad', tema)


def _puntos(ax, t, filas, largo, xlim, mostrar_nombres):
    ys = list(range(len(filas)))[::-1]
    for y, (i, r) in zip(ys, filas):
        m, s = r[str(largo)]
        c = _color(i, t)
        ax.errorbar(m, y, xerr=s, fmt='none', ecolor=c, elinewidth=2, capsize=4, capthick=2, zorder=3)
        ax.scatter([m], [y], s=48, color=c, edgecolors=t['fondo'], linewidths=2, zorder=4)
        ax.text(m + s + (xlim[1] - xlim[0]) * 0.025, y, f'{m:.1f}', va='center', ha='left', fontsize=8.5,
                color=t['tinta'])
    ax.set_yticks(ys, [ENTIDADES[i][0] for i, _ in filas] if mostrar_nombres else [''] * len(filas))
    ax.tick_params(axis='y', labelcolor=t['tinta2'], labelsize=9)
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(filas) - 0.4)
    ax.grid(axis='y', visible=False)
    ax.grid(axis='x', visible=True)
    ax.spines['bottom'].set_visible(False)


def _rango_puntos(filas, largo):
    """Limites del eje para los puntos con su desviacion, con lugar a la derecha para el numero."""
    lo = min(r[str(largo)][0] - r[str(largo)][1] for _, r in filas)
    hi = max(r[str(largo)][0] + r[str(largo)][1] for _, r in filas)
    ancho = max(hi - lo, 1e-9)
    return max(0, lo - 0.12 * ancho), hi + 0.3 * ancho


def svg_texto(D, tema):
    import matplotlib.ticker as tk
    t = TEMAS[tema]
    _estilo(t)
    r = D['texto']['resumen']
    L = D['texto']['largo']
    filas = [(i, r[i]) for i in ORDEN if i in r]
    m = {i: r[i][str(L)][0] for i in r}
    fig, (y0, y1) = _figura(
        t, 'Calidad del texto: RWKV-7 predice mejor; ASRN no se rompe con textos largos',
        f'Perplejidad en {D["texto"]["fuente"].split(" (")[0]} (más bajo es mejor): RWKV-7 {m["rwkv"]:.1f}, ASRN '
        f'{m["asrn"]:.1f}, Mamba-2 {m["mamba"]:.1f}, Transformer {m["transformer"]:.1f}. Con textos 4 veces más largos '
        f'que los de entrenamiento el Transformer da {r["transformer"][str(4 * L)][0]:.0f}.',
        f'Modelos de {D["texto"]["millones"]}, {_cantidad(D["texto"]["piezas"])} de piezas, la mejor de 2 '
        f'tasas; punto: media '
        f'de {D["texto"]["semillas"]} semillas, raya: ± una desviación. {D["capa"]["entorno"]}.', 2.5)
    ax1 = fig.add_axes([0.17, y0, 0.36, y1 - y0])
    ax2 = fig.add_axes([0.58, y0, 0.39, y1 - y0])
    _puntos(ax1, t, filas, L, _rango_puntos(filas, L), True)
    _puntos(ax2, t, filas, 4 * L, _rango_puntos(filas, 4 * L), False)
    for ax, txt in ((ax1, f'textos de {_m(L)} piezas (como al entrenar)'), (ax2, f'textos de {_m(4 * L)} piezas (4×)')):
        ax.set_title(txt, fontsize=9, color=t['tinta2'], loc='left', pad=8)
        ax.set_xlabel('perplejidad')
        ax.xaxis.set_major_locator(tk.MaxNLocator(5))
    _guardar(fig, 'texto_perplejidad', tema)


def svg_copia(D, tema):
    import matplotlib.ticker as tk
    t = TEMAS[tema]
    _estilo(t)
    r = D['copia']['resumen']
    orden = [i for i in ORDEN if i in r]
    largo = D['copia']['largo']
    fig, (y0, y1) = _figura(
        t, 'Copiar de muy atrás: solo ASRN lo aprende y lo generaliza',
        f'Aprende a copiar con textos de {_m(largo)} piezas y se prueba con textos 4 y 16 veces más largos, que nunca vio. '
        f'ASRN (cada 2) acierta {100 * r["asrn"][str(4 * largo)][0]:.1f}% a 4×; Transformer, Mamba-2 y RWKV-7 se quedan '
        'cerca de 0%. Sin las capas ASRN (solo bloques locales) tampoco copia.',
        f'Aciertos al copiar. Modelos de {D["copia"]["millones"]}, {_m(D["copia"]["pasos"])} pasos, media de '
        f'{D["copia"]["semillas"]} semillas. {D["capa"]["entorno"]}.', 2.7)
    for k, (x0, mult) in enumerate(((0.21, 1), (0.475, 4), (0.74, 16))):
        ax = fig.add_axes([x0, y0, 0.22, y1 - y0])
        filas = [(i, ENTIDADES[i][0], 100 * r[i][str(largo * mult)][0]) for i in orden]
        _barras_h(ax, t, filas, lambda v: f'{v:.1f}%' if v < 10 else f'{v:.0f}%', 125, lambda i: _color(i, t))
        if k:
            ax.set_yticklabels([])
        ax.xaxis.set_major_locator(tk.FixedLocator([0, 50, 100]))
        ax.xaxis.set_major_formatter(tk.FuncFormatter(lambda v, _: f'{v:.0f}%'))
        ax.set_title(f'{_m(largo * mult)} piezas ({mult}×)', fontsize=9, color=t['tinta2'], loc='left', pad=8)
    _guardar(fig, 'copia', tema)


def svg_bloques(D, tema):
    import matplotlib.ticker as tk
    t = TEMAS[tema]
    _estilo(t)
    filas = D['bloques']['filas']
    base, mem = filas[0], filas[1]
    fig, (y0, y1) = _figura(
        t, 'Bloques locales: la memoria mejora el texto pero rompe la copia larga',
        f'Con memoria la perplejidad baja de {base["texto"]["1024"][0]:.1f} a {mem["texto"]["1024"][0]:.1f} (mejor), pero '
        f'la copia a 4× cae de {100 * base["copia"]["4096"][0]:.0f}% a {100 * mem["copia"]["4096"][0]:.0f}%. Por eso la '
        'convolución sigue por omisión y la memoria queda como opción.',
        f'Modelos de {D["bloques"]["millones"]}, una semilla, tasa 3e-3. {D["bloques"]["entorno"]}. "Por canal" '
        '(convolución por canal) y "puerta" se quitaron '
        'del código después de esta medición.', 2.4)
    paneles = (('perplejidad (más bajo es mejor)', lambda f: f['texto']['1024'][0], 72, '{:.1f}', [0, 25, 50]),
               ('copia a 4×', lambda f: 100 * f['copia']['4096'][0], 125, '{:.0f}%', [0, 50, 100]),
               ('copia a 16×', lambda f: 100 * f['copia']['16384'][0], 125, '{:.0f}%', [0, 50, 100]))
    for k, (titulo, valor, xmax, fmt, ticks) in enumerate(paneles):
        ax = fig.add_axes([0.25 + k * 0.255, y0, 0.2, y1 - y0])
        _barras_h(ax, t, [(f['id'], f['nombre'], valor(f)) for f in filas], fmt.format, xmax, lambda i: _color(i, t))
        if k:
            ax.set_yticklabels([])
            ax.xaxis.set_major_formatter(tk.FuncFormatter(lambda v, _: f'{v:.0f}%'))
        ax.xaxis.set_major_locator(tk.FixedLocator(ticks))
        ax.set_title(titulo, fontsize=8.5, color=t['tinta2'], loc='left', pad=8)
    _guardar(fig, 'bloques', tema)


GRAFICAS_SVG = (svg_capa, svg_modelo, svg_historia, svg_texto, svg_copia, svg_bloques)


# ------------------------------------------------------------------------------------------- pagina interactiva

def _resumen_html(D):
    s = D['capa']['series']
    capa = {i: dict((p[0], p[1]) for p in s[i]) for i in s}
    L = max(capa['capa'])
    m = {i: dict((p[0], p[1]) for p in v) for i, v in D['modelo']['series'].items()}
    Lm = max(m['asrn'])
    tx = D['texto']['resumen']
    co = D['copia']['resumen']
    lc = D['copia']['largo']
    lt = str(D['texto']['largo'])
    l0 = min(m['asrn'])
    h = D['historia']['filas']
    return [
        f'<b>Textos largos, rápido.</b> A {_m(L)} piezas una capa ASRN tarda {capa["capa"][L]:.0f} ms: '
        f'{capa["flash"][L] / capa["capa"][L]:.0f} veces menos que FlashAttention, {capa["mamba"][L] / capa["capa"][L]:.1f} '
        f'menos que Mamba-2 y {capa["rwkv"][L] / capa["capa"][L]:.1f} menos que RWKV-7. Con textos cortos '
        f'({_m(min(capa["capa"]))}) FlashAttention es más rápida.',
        f'<b>Entrenar no se frena.</b> El modelo de 50 millones entrena a ~{m["asrn"][Lm] / 1e3:.0f} mil piezas/s con '
        f'textos de {_m(l0)} o de {_m(Lm)} piezas; el Transformer baja de {m["transformer"][l0] / 1e3:.0f} mil a '
        f'{m["transformer"][Lm] / 1e3:.0f} mil.',
        f'<b>Cada 2 es la forma por omisión.</b> Una capa ASRN cada dos bloques locales: misma calidad y '
        f'{100 * (h[3][2] / h[1][2] - 1):.0f}% más rápida que una capa por bloque; compilada llega a '
        f'{h[4][2] / 1e3:.1f} mil piezas/s.',
        f'<b>Copia que generaliza.</b> Solo ASRN aprende a copiar de muy atrás y lo sigue haciendo en textos 4 veces más '
        f'largos que los de entrenamiento ({100 * co["asrn"][str(4 * lc)][0]:.1f}%); Transformer, Mamba-2 y RWKV-7 '
        f'quedan cerca de 0%.',
        f'<b>Donde pierde.</b> RWKV-7 predice mejor el texto (perplejidad {tx["rwkv"][lt][0]:.1f} contra '
        f'{tx["asrn"][lt][0]:.1f} de ASRN) y el Transformer compilado entrena más rápido con textos cortos.',
    ]


def pagina(D, completa=True):
    """El HTML de la pagina. completa=False la deja sin <html>/<head> (para publicarla donde ya los ponen)."""
    datos = json.dumps(D, ensure_ascii=False, separators=(',', ':'))
    puntos = '\n'.join(f'      <li>{p}</li>' for p in _resumen_html(D))
    largos = [p[0] for p in D['capa']['series']['capa']]
    ing = D['capa']['sin_memoria'].get('ingenua')
    cambios = {
        '/*DATOS*/null': datos, '<!--RESUMEN-->': puntos, '__FECHA__': D['fecha'], '__ENTORNO__': D['entorno'],
        '__SEMILLAS__': str(D['texto']['semillas']), '__LARGO_MIN__': _m(min(largos)), '__LARGO_MAX__': _m(max(largos)),
        '__D__': str(D['capa']['d']), '__CABEZAS__': str(D['capa']['cabezas']),
        '__INGENUA__': f' La atención ingenua (la matriz N×N completa) se queda sin memoria desde {_m(ing)} piezas.'
                       if ing else '',
        '__PPP__': _m(D['modelo']['piezas_por_paso']),
        '__CADA1__': ' ASRN (cada 1) es la forma de antes: una capa ASRN por bloque.'
                     if 'asrn1' in D['modelo']['series'] else '',
        '__ENTORNO_VEL__': D['historia']['entorno'], '__LARGO_TEXTO__': _m(D['texto']['largo']),
        '__TEXTO_M__': D['texto']['millones'], '__TEXTO_PIEZAS__': _cantidad(D['texto']['piezas']),
        '__SEMILLAS_TEXTO__': str(D['texto']['semillas']), '__LARGO_COPIA__': _m(D['copia']['largo']),
        '__COPIA_M__': D['copia']['millones'], '__COPIA_PASOS__': _m(D['copia']['pasos']),
        '__SEMILLAS_COPIA__': str(D['copia']['semillas']), '__BLOQUES_M__': D['bloques']['millones'],
        '__ENTORNO_BLOQUES__': D['bloques']['entorno'], '__FUENTE__': D['texto']['fuente'].split(' (')[0],
    }
    html = PLANTILLA
    for clave, valor in cambios.items():
        html = html.replace(clave, valor)
    assert '__' not in html.replace('__proto__', ''), 'falta llenar algo de la plantilla'
    if completa:
        html = ('<!doctype html>\n<html lang="es">\n<meta charset="utf-8">\n'
                '<meta name="viewport" content="width=device-width, initial-scale=1">\n' + html + '</html>\n')
    return html


PLANTILLA = r'''<title>Resultados de ASRN</title>
<meta name="description" content="Velocidad, memoria, perplejidad y copia de ASRN 1.0 contra Transformer, Mamba-2 y RWKV-7, medidos en una A100.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,600&display=swap">
<style>
:root {
  --fondo: #f6f5f1; --superficie: #fcfcfb; --tinta: #0b0b0b; --tinta-2: #52514e; --apagado: #6e6d68;
  --reja: #e1e0d9; --eje: #c3c2b7; --borde: rgba(11, 11, 11, .10); --lavado: rgba(11, 11, 11, .045);
  --enlace: #1c5cab; --sombra: 0 6px 24px rgba(11, 11, 11, .10);
  --s-azul: #2a78d6; --s-azul_suave: #86b6ef; --s-naranja: #eb6834; --s-aqua: #1baf7a; --s-amarillo: #eda100;
  --s-magenta: #e87ba4; --s-gris: #898781;
  --letra: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --letra-titulo: "Source Serif 4", Georgia, "Times New Roman", serif;
  --letra-mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --fondo: #0d0d0d; --superficie: #1a1a19; --tinta: #ffffff; --tinta-2: #c3c2b7; --apagado: #9d9c95;
    --reja: #2c2c2a; --eje: #45453f; --borde: rgba(255, 255, 255, .10); --lavado: rgba(255, 255, 255, .06);
    --enlace: #86b6ef; --sombra: 0 6px 24px rgba(0, 0, 0, .5);
    --s-azul: #3987e5; --s-azul_suave: #1c5cab; --s-naranja: #d95926; --s-aqua: #199e70; --s-amarillo: #c98500;
    --s-magenta: #d55181; --s-gris: #898781;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --fondo: #0d0d0d; --superficie: #1a1a19; --tinta: #ffffff; --tinta-2: #c3c2b7; --apagado: #9d9c95;
  --reja: #2c2c2a; --eje: #45453f; --borde: rgba(255, 255, 255, .10); --lavado: rgba(255, 255, 255, .06);
  --enlace: #86b6ef; --sombra: 0 6px 24px rgba(0, 0, 0, .5);
  --s-azul: #3987e5; --s-azul_suave: #1c5cab; --s-naranja: #d95926; --s-aqua: #199e70; --s-amarillo: #c98500;
  --s-magenta: #d55181; --s-gris: #898781;
  color-scheme: dark;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body { background: var(--fondo); color: var(--tinta); font: 15px/1.55 var(--letra); margin: 0; }
.pagina { max-width: 980px; margin: 0 auto; padding: 40px 20px 64px; }
header { display: grid; gap: 10px; padding-bottom: 28px; border-bottom: 1px solid var(--reja); }
.marca { font: 500 12px/1 var(--letra-mono); letter-spacing: .08em; text-transform: uppercase; color: var(--tinta-2); }
h1, h2 { font-family: var(--letra-titulo); font-weight: 600; text-wrap: balance; margin: 0; letter-spacing: -.01em; }
h1 { font-size: clamp(28px, 5vw, 40px); line-height: 1.1; }
h2 { font-size: 23px; line-height: 1.2; }
p { margin: 0; max-width: 68ch; }
.entrada { color: var(--tinta-2); font-size: 16.5px; }
.ficha { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13px; color: var(--tinta-2); }
.ficha span { font-variant-numeric: tabular-nums; }
.principal { margin: 28px 0 8px; display: grid; gap: 10px; }
.principal h2 { font-size: 19px; }
.principal ul { margin: 0; padding-left: 20px; display: grid; gap: 8px; max-width: 76ch; }
.principal li::marker { color: var(--tinta-2); }
nav.indice { display: flex; flex-wrap: wrap; gap: 8px; margin: 22px 0 6px; }
nav.indice a { font-size: 13px; color: var(--tinta-2); text-decoration: none; border: 1px solid var(--borde);
  border-radius: 999px; padding: 4px 11px; background: var(--superficie); }
nav.indice a:hover { color: var(--tinta); border-color: var(--eje); }
section { display: grid; gap: 12px; padding-top: 44px; scroll-margin-top: 12px; }
section > p { color: var(--tinta-2); }
figure { margin: 4px 0 0; background: var(--superficie); border: 1px solid var(--borde); border-radius: 10px;
  padding: 16px 18px 14px; display: grid; gap: 10px; min-width: 0; }
figcaption { font-size: 12.5px; color: var(--apagado); max-width: 90ch; }
.controles { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; justify-content: space-between; }
.leyenda { display: flex; flex-wrap: wrap; gap: 6px; }
.chip { display: inline-flex; align-items: center; gap: 7px; font: 13px/1 var(--letra); color: var(--tinta);
  background: transparent; border: 1px solid var(--borde); border-radius: 999px; padding: 6px 11px 6px 9px;
  cursor: pointer; }
.chip:hover { border-color: var(--eje); }
.chip[aria-pressed="false"] { color: var(--apagado); text-decoration: line-through; }
.chip[aria-pressed="false"] .muestra { opacity: .3; }
.chip:focus-visible, .segmento button:focus-visible, svg:focus-visible, summary:focus-visible {
  outline: 2px solid var(--enlace); outline-offset: 2px; }
.muestra { width: 22px; height: 10px; flex: none; }
.segmento { display: inline-flex; border: 1px solid var(--borde); border-radius: 8px; padding: 2px; gap: 2px; }
.segmento button { font: 500 13px/1 var(--letra); color: var(--tinta-2); background: transparent; border: 0;
  border-radius: 6px; padding: 7px 12px; cursor: pointer; }
.segmento button[aria-pressed="true"] { background: var(--lavado); color: var(--tinta); }
.titulo-eje { font-size: 12px; color: var(--tinta-2); }
.lienzo { position: relative; min-width: 0; }
.lienzo svg { display: block; width: 100%; height: auto; overflow: visible; touch-action: pan-y; }
.lienzo svg text { font-family: var(--letra); }
.tick { font-size: 11.5px; fill: var(--apagado); font-variant-numeric: tabular-nums; }
.etq { font-size: 12.5px; fill: var(--tinta-2); }
.etq-fila { font-size: 13px; fill: var(--tinta-2); }
.valor { font-size: 12px; fill: var(--tinta); font-variant-numeric: tabular-nums; }
.titulo-panel { font-size: 12.5px; font-weight: 600; fill: var(--tinta-2); }
.tip { position: absolute; z-index: 2; pointer-events: none; background: var(--superficie); color: var(--tinta);
  border: 1px solid var(--borde); border-radius: 8px; box-shadow: var(--sombra); padding: 9px 11px; font-size: 12.5px;
  min-width: 170px; display: grid; gap: 5px; }
.tip b { font-weight: 600; }
.tip .fila { display: grid; grid-template-columns: 12px 1fr auto; gap: 8px; align-items: center; }
.tip .fila span:last-child { font-variant-numeric: tabular-nums; text-align: right; }
.tip .punto { width: 10px; height: 10px; border-radius: 50%; }
details { font-size: 13px; }
summary { cursor: pointer; color: var(--tinta-2); width: max-content; }
.tabla { overflow-x: auto; margin-top: 10px; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; min-width: 100%; }
th, td { padding: 6px 10px; text-align: right; border-bottom: 1px solid var(--reja); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { font-weight: 600; color: var(--tinta-2); }
footer { margin-top: 56px; padding-top: 20px; border-top: 1px solid var(--reja); font-size: 13px; color: var(--tinta-2);
  display: grid; gap: 6px; }
code { font: 12.5px var(--letra-mono); background: var(--lavado); padding: 1px 5px; border-radius: 4px; }
a { color: var(--enlace); }
@media (max-width: 560px) {
  .pagina { padding: 28px 16px 48px; }
  figure { padding: 12px 12px 10px; }
  h2 { font-size: 21px; }
}
</style>

<div class="pagina">
  <header>
    <div class="marca">ASRN 1.0 · resultados medidos</div>
    <h1>Resultados de ASRN</h1>
    <p class="entrada">ASRN es una capa de lenguaje lineal: su costo crece igual que el largo del texto, no al cuadrado
      como la atención. Aquí está lo que mide en una GPU A100 contra un Transformer con FlashAttention y contra
      Mamba-2 y RWKV-7, las otras capas lineales.</p>
    <div class="ficha"><span>Corrida del __FECHA__</span><span>__ENTORNO__, bf16</span><span>__SEMILLAS__ semillas por modelo</span>
      <span>ASRN (cada 2): una capa ASRN cada dos bloques locales, la forma por omisión</span></div>
  </header>

  <div class="principal">
    <h2>Lo principal</h2>
    <ul>
<!--RESUMEN-->
    </ul>
  </div>

  <nav class="indice" aria-label="Secciones">
    <a href="#capa">Una capa sola</a><a href="#modelo">Entrenar</a><a href="#historia">Cómo se aceleró</a>
    <a href="#texto">Calidad del texto</a><a href="#copia">Copia larga</a><a href="#bloques">Bloques locales</a>
  </nav>

  <section id="capa">
    <h2>Una capa sola, de __LARGO_MIN__ a __LARGO_MAX__ piezas</h2>
    <p>Tiempo de ida y vuelta (calcular y aprender) de una sola capa, con un texto cada vez más largo. La atención
      crece al cuadrado; las capas lineales, en línea recta. En escala logarítmica, una recta más plana es mejor.</p>
    <figure>
      <div class="controles">
        <div class="leyenda" data-leyenda></div>
        <div class="segmento" role="group" aria-label="Qué medir">
          <button type="button" aria-pressed="true" data-medida="1">Tiempo</button>
          <button type="button" aria-pressed="false" data-medida="2">Memoria</button>
        </div>
      </div>
      <div class="titulo-eje" data-titulo-y></div>
      <div class="lienzo"></div>
      <figcaption>Ancho __D__, __CABEZAS__ cabezas, lote 1, bf16, __ENTORNO__.__INGENUA__ Toca un nombre de la leyenda
        para quitarlo o ponerlo.</figcaption>
      <details><summary>Ver los números</summary><div class="tabla"></div></details>
    </figure>
  </section>

  <section id="modelo">
    <h2>Entrenar un modelo de 50 millones</h2>
    <p>Piezas por segundo al entrenar un modelo completo, con el mismo número de piezas por paso y textos cada vez
      más largos. ASRN mantiene la velocidad; el Transformer se frena porque su atención crece al cuadrado.</p>
    <figure>
      <div class="controles"><div class="leyenda" data-leyenda></div></div>
      <div class="titulo-eje">miles de piezas por segundo (más alto es mejor)</div>
      <div class="lienzo"></div>
      <figcaption>__PPP__ piezas por paso (lote × largo), bf16, sin compilar, __ENTORNO__.__CADA1__</figcaption>
      <details><summary>Ver los números</summary><div class="tabla"></div></details>
    </figure>
  </section>

  <section id="historia">
    <h2>Cómo se aceleró ASRN</h2>
    <p>La misma medición, en la misma sesión, antes y después de cada mejora: núcleos Triton propios, menos cambios de
      tipo de número, una capa ASRN cada dos bloques y <code>torch.compile</code> por partes.</p>
    <figure>
      <div class="lienzo"></div>
      <figcaption>Modelo de 50 millones, textos de 1 024 piezas, lote 32, bf16, __ENTORNO_VEL__ (compilar necesita
        PyTorch 2.14).</figcaption>
      <details><summary>Ver los números</summary><div class="tabla"></div></details>
    </figure>
  </section>

  <section id="texto">
    <h2>Calidad del texto</h2>
    <p>Perplejidad en __FUENTE__: qué tan sorprendido está el modelo con la siguiente palabra (más bajo es mejor).
      Se entrena con textos de __LARGO_TEXTO__ piezas y se mide también con textos 4 veces más largos.</p>
    <figure>
      <div class="lienzo"></div>
      <figcaption>Modelos de __TEXTO_M__, __TEXTO_PIEZAS__ de piezas, la mejor de dos tasas de
        aprendizaje. Punto: media de __SEMILLAS_TEXTO__ semillas; raya: ± una desviación.</figcaption>
      <details><summary>Ver los números</summary><div class="tabla"></div></details>
    </figure>
  </section>

  <section id="copia">
    <h2>Copiar de muy atrás</h2>
    <p>Una prueba de memoria: el modelo ve una secuencia, después la tiene que repetir. Aprende con textos de
      __LARGO_COPIA__ piezas y se prueba con textos 4 y 16 veces más largos, que nunca vio.</p>
    <figure>
      <div class="lienzo"></div>
      <figcaption>Aciertos al copiar; modelos de __COPIA_M__, __COPIA_PASOS__ pasos, media de
        __SEMILLAS_COPIA__ semillas. "Solo bloques locales" es ASRN sin sus capas ASRN: muestra que la copia viene de
        ellas.</figcaption>
      <details><summary>Ver los números</summary><div class="tabla"></div></details>
    </figure>
  </section>

  <section id="bloques">
    <h2>Variantes del bloque local</h2>
    <p>Entre capa y capa ASRN hay bloques locales. Se probó cambiar su convolución por una memoria que se desvanece:
      el texto mejora, pero la copia larga se rompe. La convolución sigue por omisión y la memoria queda como
      opción (<code>mezcla='memoria'</code>).</p>
    <figure>
      <div class="lienzo"></div>
      <figcaption>Modelos de __BLOQUES_M__, una semilla, tasa 3e-3, __ENTORNO_BLOQUES__. "Por canal" y
        "puerta" se quitaron del código después de esta medición.</figcaption>
      <details><summary>Ver los números</summary><div class="tabla"></div></details>
    </figure>
  </section>

  <footer>
    <span>Hecho con <code>python history/results/hacer_graficas.py</code> a partir de
      <code>history/results/corrida_5</code>, <code>history/results/bloques_1</code> y
      <code>history/results/velocidad</code>.</span>
    <span>ASRN 1.0 · Alexis Calvario · Apache 2.0</span>
  </footer>
</div>

<script>
const D = /*DATOS*/null;
const NS = 'http://www.w3.org/2000/svg';
const ES = 'es-MX';

function num(v, dec = 0) { return v.toLocaleString(ES, { minimumFractionDigits: dec, maximumFractionDigits: dec }).replace(/,/g, '\u00a0'); }
function el(tag, at = {}, padre = null, svg = false) {
  const e = svg ? document.createElementNS(NS, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(at)) {
    if (k === 'text') e.textContent = v; else if (v !== undefined && v !== null) e.setAttribute(k, v);
  }
  if (padre) padre.appendChild(e);
  return e;
}
const s = (tag, at, padre) => el(tag, at, padre, true);
const ent = id => D.entidades[id];
const col = id => `var(--s-${ent(id).color})`;

function escala(log, [d0, d1], [r0, r1]) {
  if (log) { const a = Math.log10(d0), b = Math.log10(d1); return v => r0 + (Math.log10(v) - a) / (b - a) * (r1 - r0); }
  return v => r0 + (v - d0) / (d1 - d0) * (r1 - r0);
}
function ticksLin(d0, d1, n = 5) {
  const paso0 = (d1 - d0) / n, p = Math.pow(10, Math.floor(Math.log10(paso0)));
  const paso = [1, 2, 2.5, 5, 10].map(m => m * p).find(x => x >= paso0);
  const t = [];
  for (let v = Math.floor(d0 / paso) * paso; ; v += paso) { t.push(+v.toFixed(10)); if (v >= d1 - 1e-9) break; }
  return t;
}
function ticksLog(d0, d1) {
  const t = [];
  for (let e = Math.floor(Math.log10(d0)); e <= Math.ceil(Math.log10(d1)); e++)
    for (const m of [1, 2, 5]) { const v = m * Math.pow(10, e); if (v >= d0 && v <= d1) t.push(v); }
  return t;
}
function muestra(padre, id) {
  const m = s('svg', { class: 'muestra', viewBox: '0 0 22 10', 'aria-hidden': 'true' }, padre);
  s('line', { x1: 1, x2: 21, y1: 5, y2: 5, style: `stroke:${col(id)};stroke-width:2;${ent(id).guion ? 'stroke-dasharray:4 3' : ''}` }, m);
  s('circle', { cx: 11, cy: 5, r: 3.5, style: ent(id).guion ? `fill:var(--superficie);stroke:${col(id)};stroke-width:1.6` : `fill:${col(id)}` }, m);
}
function tabla(caja, cab, filas) {
  const t = el('table', {}, caja), tr = el('tr', {}, el('thead', {}, t));
  cab.forEach(c => el('th', { text: c }, tr));
  const tb = el('tbody', {}, t);
  filas.forEach(f => { const r = el('tr', {}, tb); f.forEach(c => el('td', { text: c }, r)); });
}
function ponerTip(tip, lienzo, x, y, titulo, filas) {
  tip.replaceChildren();
  el('b', { text: titulo }, tip);
  filas.forEach(([id, nombre, valor]) => {
    const f = el('div', { class: 'fila' }, tip);
    el('span', { class: 'punto', style: `background:${id ? col(id) : 'transparent'}` }, f);
    el('span', { text: nombre }, f); el('span', { text: valor }, f);
  });
  tip.hidden = false;
  const W = lienzo.clientWidth, w = tip.offsetWidth, h = tip.offsetHeight;
  let izq = x + 14; if (izq + w > W) izq = Math.max(0, x - 14 - w);
  tip.style.left = izq + 'px';
  tip.style.top = Math.max(0, Math.min(y, lienzo.clientHeight - h)) + 'px';
}
function alCambiarAncho(lienzo, dibujar) {
  let ancho = 0;
  new ResizeObserver(() => { const w = lienzo.clientWidth; if (w && Math.abs(w - ancho) > 1) { ancho = w; dibujar(); } }).observe(lienzo);
}

// Lineas: series [{id, puntos: [[x, y], ...]}]; x en escala logaritmica base 2.
function lineas(fig, cfg) {
  const lienzo = fig.querySelector('.lienzo'), leyenda = fig.querySelector('[data-leyenda]');
  const tip = el('div', { class: 'tip' }, lienzo); tip.hidden = true;
  const ocultas = new Set();
  let dibujar;
  leyenda.replaceChildren();
  cfg.series().forEach(se => {
    const b = el('button', { type: 'button', class: 'chip', 'aria-pressed': 'true' }, leyenda);
    muestra(b, se.id); b.append(ent(se.id).nombre);
    b.addEventListener('click', () => {
      if (ocultas.has(se.id)) ocultas.delete(se.id);
      else if (ocultas.size < cfg.series().length - 1) ocultas.add(se.id);
      b.setAttribute('aria-pressed', String(!ocultas.has(se.id)));
      dibujar();
    });
  });
  dibujar = () => {
    lienzo.querySelector('svg')?.remove();
    tip.hidden = true;
    const W = lienzo.clientWidth || 640, angosto = W < 600;
    const H = angosto ? 300 : 360;
    const m = { l: 50, r: angosto ? 14 : 168, t: 12, b: 46 };
    const todas = cfg.series(), vis = todas.filter(se => !ocultas.has(se.id));
    const xs = [...new Set(todas.flatMap(se => se.puntos.map(p => p[0])))].sort((a, b) => a - b);
    const ys = vis.flatMap(se => se.puntos.map(p => p[1]).filter(v => v != null));
    const dx = [xs[0] / 1.18, xs[xs.length - 1] * 1.18];
    let dy, ty;
    if (cfg.ylog) { dy = [Math.min(...ys) / 1.35, Math.max(...ys) * 1.35]; ty = ticksLog(...dy); }
    else { ty = ticksLin(0, Math.max(...ys) * 1.08); dy = [0, ty[ty.length - 1]]; }
    const X = escala(true, dx, [m.l, W - m.r]), Y = escala(cfg.ylog, dy, [H - m.b, m.t]);
    const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': cfg.aria, tabindex: '0' });
    lienzo.prepend(svg);
    ty.forEach(t => {
      s('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), style: 'stroke:var(--reja);stroke-width:1' }, svg);
      s('text', { x: m.l - 8, y: Y(t), dy: '0.32em', 'text-anchor': 'end', class: 'tick', text: cfg.fy(t) }, svg);
    });
    s('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, style: 'stroke:var(--eje);stroke-width:1' }, svg);
    xs.forEach((x, k) => {
      if (angosto && xs.length > 6 && k % 2) return;
      s('text', { x: X(x), y: H - m.b + 18, 'text-anchor': 'middle', class: 'tick', text: cfg.fx(x) }, svg);
    });
    s('text', { x: (m.l + W - m.r) / 2, y: H - 6, 'text-anchor': 'middle', class: 'etq', text: cfg.tituloX }, svg);
    const cursor = s('g', { style: 'display:none' }, svg);
    const finales = [];
    vis.forEach(se => {
      const pts = se.puntos.filter(p => p[1] != null);
      const d = pts.map((p, k) => `${k ? 'L' : 'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join('');
      s('path', { d, style: `fill:none;stroke:${col(se.id)};stroke-width:2;stroke-linejoin:round;stroke-linecap:round;${ent(se.id).guion ? 'stroke-dasharray:6 4' : ''}` }, svg);
      pts.forEach(p => s('circle', { cx: X(p[0]), cy: Y(p[1]), r: 4, style: ent(se.id).guion
        ? `fill:var(--superficie);stroke:${col(se.id)};stroke-width:1.8` : `fill:${col(se.id)};stroke:var(--superficie);stroke-width:2` }, svg));
      const u = pts[pts.length - 1];
      if (u[0] === xs[xs.length - 1]) finales.push({ id: se.id, x: X(u[0]), y: Y(u[1]) });   // la que no llega va en la leyenda
    });
    if (!angosto) {
      finales.sort((a, b) => a.y - b.y);
      let previo = -Infinity;
      finales.forEach(f => { f.ty = Math.max(f.y, previo + 16); previo = f.ty; });
      const sobra = previo - (H - m.b);
      if (sobra > 0) finales.forEach(f => { f.ty -= sobra; });
      finales.forEach(f => {
        if (Math.abs(f.ty - f.y) > 2) s('line', { x1: f.x + 6, y1: f.y, x2: f.x + 12, y2: f.ty, style: 'stroke:var(--eje);stroke-width:1' }, svg);
        s('text', { x: f.x + 14, y: f.ty, dy: '0.32em', class: 'etq', text: ent(f.id).nombre }, svg);
      });
    }
    const zona = s('rect', { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, style: 'fill:transparent;cursor:crosshair' }, svg);
    let actual = -1;
    const mostrar = k => {
      actual = k; const x = xs[k];
      cursor.replaceChildren(); cursor.style.display = '';
      s('line', { x1: X(x), x2: X(x), y1: m.t, y2: H - m.b, style: 'stroke:var(--eje);stroke-width:1' }, cursor);
      const filas = [];
      vis.forEach(se => {
        const p = se.puntos.find(q => q[0] === x);
        if (p && p[1] != null) {
          s('circle', { cx: X(x), cy: Y(p[1]), r: 6, style: `fill:${col(se.id)};stroke:var(--superficie);stroke-width:2` }, cursor);
          filas.push([se.id, ent(se.id).nombre, cfg.fv(p[1]), p[1]]);
        } else if (cfg.sinDato && cfg.sinDato(se.id, x)) filas.push([se.id, ent(se.id).nombre, cfg.sinDato(se.id, x), Infinity]);
      });
      filas.sort((a, b) => cfg.menorArriba ? a[3] - b[3] : b[3] - a[3]);
      const r = svg.getBoundingClientRect(), k2 = r.width / W;
      ponerTip(tip, lienzo, X(x) * k2, m.t * k2, cfg.tituloTip(x), filas);
    };
    const ocultar = () => { cursor.style.display = 'none'; tip.hidden = true; actual = -1; };
    const cerca = ev => {
      const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
      let mejor = 0; xs.forEach((x, k) => { if (Math.abs(X(x) - px) < Math.abs(X(xs[mejor]) - px)) mejor = k; });
      return mejor;
    };
    zona.addEventListener('pointermove', ev => mostrar(cerca(ev)));
    zona.addEventListener('pointerdown', ev => mostrar(cerca(ev)));
    zona.addEventListener('pointerleave', ocultar);
    svg.addEventListener('keydown', ev => {
      if (ev.key === 'ArrowRight') { mostrar(Math.min(xs.length - 1, actual + 1)); ev.preventDefault(); }
      else if (ev.key === 'ArrowLeft') { mostrar(Math.max(0, actual < 0 ? 0 : actual - 1)); ev.preventDefault(); }
      else if (ev.key === 'Escape') ocultar();
    });
    svg.addEventListener('blur', ocultar);
  };
  alCambiarAncho(lienzo, dibujar);
  return () => dibujar();
}

// Filas horizontales en uno o varios paneles: barras desde 0, o puntos con su desviacion.
function filas(fig, cfg) {
  const lienzo = fig.querySelector('.lienzo');
  const tip = el('div', { class: 'tip' }, lienzo); tip.hidden = true;
  const dibujar = () => {
    lienzo.querySelectorAll('svg').forEach(e => e.remove());
    tip.hidden = true;
    const W = lienzo.clientWidth || 640, angosto = W < 600;
    const grupos = angosto ? cfg.paneles.map(p => [p]) : [cfg.paneles];
    // En pantallas angostas cada panel va aparte y el nombre de cada fila va arriba de su barra.
    const alto = angosto ? 46 : 32, arriba = angosto ? 18 : 0, etiq = angosto ? 6 : cfg.etiqueta || 190;
    grupos.forEach((paneles, g) => {
      const H = 30 + alto * cfg.filas.length + 34;
      const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': cfg.aria + (angosto ? ': ' + paneles[0].titulo : '') });
      lienzo.insertBefore(svg, tip);
      const hueco = 44, ancho = (W - etiq - hueco * (paneles.length - 1)) / paneles.length;
      cfg.filas.forEach((f, k) => {
        if (angosto) s('text', { x: etiq, y: 30 + alto * k + 10, dy: '0.32em', class: 'etq-fila', text: f.nombre }, svg);
        else s('text', { x: etiq - 12, y: 30 + alto * k + alto / 2, dy: '0.32em', 'text-anchor': 'end', class: 'etq-fila', text: f.nombre }, svg);
      });
      paneles.forEach((p, j) => {
        const x0 = etiq + j * (ancho + hueco), x1 = x0 + ancho - (p.margen ?? 56);
        const X = escala(false, p.dominio, [x0, x1]);
        s('text', { x: x0, y: 14, class: 'titulo-panel', text: p.titulo }, svg);
        p.ticks.forEach(t => {
          s('line', { x1: X(t), x2: X(t), y1: 24, y2: H - 30, style: 'stroke:var(--reja);stroke-width:1' }, svg);
          s('text', { x: X(t), y: H - 12, 'text-anchor': 'middle', class: 'tick', text: p.ft(t) }, svg);
        });
        if (p.tipo === 'barra') s('line', { x1: X(0), x2: X(0), y1: 24, y2: H - 30, style: 'stroke:var(--eje);stroke-width:1' }, svg);
        cfg.filas.forEach((f, k) => {
          const v = p.valor(f); if (v == null) return;
          const yc = 30 + alto * k + (alto + arriba) / 2;
          const y0f = 30 + alto * k;
          const fondo = s('rect', { x: x0 - 6, y: y0f, width: ancho - 8, height: alto, rx: 5, style: 'fill:transparent' }, svg);
          let fin;
          if (p.tipo === 'barra') {
            const bh = 16, w = Math.max(0, X(v[0]) - X(0)), r = Math.min(4, w / 2), xa = X(0), ya = yc - bh / 2;
            s('path', { d: `M${xa},${ya}h${w - r}a${r},${r} 0 0 1 ${r},${r}v${bh - 2 * r}a${r},${r} 0 0 1 -${r},${r}h-${w - r}z`, style: `fill:${col(f.id)}` }, svg);
            fin = xa + w;
          } else {
            const [m, d] = v;
            s('line', { x1: X(m - d), x2: X(m + d), y1: yc, y2: yc, style: `stroke:${col(f.id)};stroke-width:2` }, svg);
            [m - d, m + d].forEach(q => s('line', { x1: X(q), x2: X(q), y1: yc - 5, y2: yc + 5, style: `stroke:${col(f.id)};stroke-width:2` }, svg));
            s('circle', { cx: X(m), cy: yc, r: 5.5, style: `fill:${col(f.id)};stroke:var(--superficie);stroke-width:2` }, svg);
            fin = X(m + d);
          }
          s('text', { x: fin + 7, y: yc, dy: '0.32em', class: 'valor', text: p.fv(v[0]) }, svg);
          const zona = s('rect', { x: angosto ? 0 : x0 - 6, y: y0f, width: angosto ? W : ancho - 8, height: alto, style: 'fill:transparent' }, svg);
          const ver = () => {
            fondo.style.fill = 'var(--lavado)';
            const r = svg.getBoundingClientRect(), k2 = r.width / W, top = svg.offsetTop;
            ponerTip(tip, lienzo, Math.min(fin, W * 0.6) * k2, top + (y0f + alto) * k2, f.nombre, [[f.id, p.titulo, p.fd(v)]]);
          };
          zona.addEventListener('pointerenter', ver); zona.addEventListener('pointerdown', ver);
          zona.addEventListener('pointerleave', () => { fondo.style.fill = 'transparent'; tip.hidden = true; });
        });
      });
    });
  };
  alCambiarAncho(lienzo, dibujar);
}

const kPiezas = x => x >= 1024 ? `${num(x / 1024)}k` : num(x);
const figuras = document.querySelectorAll('figure');

// 1. Una capa sola: tiempo o memoria
(() => {
  const fig = figuras[0], orden = ['capa', 'flash', 'mamba', 'rwkv', 'ingenua'].filter(id => D.capa.series[id]);
  let medida = 1;
  const titulos = { 1: 'milisegundos por ida y vuelta (escala logarítmica; más bajo es mejor)', 2: 'GB de memoria de la GPU (escala logarítmica; más bajo es mejor)' };
  const sm = D.capa.sin_memoria;
  const redibujar = lineas(fig, {
    aria: 'Tiempo o memoria de una capa contra el largo del texto',
    series: () => orden.map(id => ({ id, puntos: D.capa.series[id].map(p => [p[0], p[medida]]) })),
    ylog: true, fx: kPiezas, tituloX: 'largo del texto (piezas; 1k = 1 024)',
    fy: t => medida === 1 ? num(t, t < 1 ? 1 : 0) : num(t, t < 1 ? 2 : 0),
    fv: v => medida === 1 ? `${num(v, v < 10 ? 2 : 1)} ms` : `${num(v, 2)} GB`,
    tituloTip: x => `${num(x)} piezas`, menorArriba: true,
    sinDato: (id, x) => sm[id] && x >= sm[id] ? 'sin memoria' : null,
  });
  const ty = fig.querySelector('[data-titulo-y]');
  ty.textContent = titulos[1];
  fig.querySelectorAll('[data-medida]').forEach(b => b.addEventListener('click', () => {
    medida = +b.dataset.medida; ty.textContent = titulos[medida];
    fig.querySelectorAll('[data-medida]').forEach(o => o.setAttribute('aria-pressed', String(o === b)));
    redibujar();
  }));
  const largos = D.capa.series.capa.map(p => p[0]);
  tabla(fig.querySelector('.tabla'), ['Largo', ...orden.map(id => ent(id).nombre + ' (ms)'), ...orden.map(id => ent(id).nombre + ' (GB)')],
    largos.map(L => {
      const p = id => D.capa.series[id].find(q => q[0] === L);
      return [num(L), ...orden.map(id => p(id) && p(id)[1] != null ? num(p(id)[1], 2) : 'sin memoria'),
        ...orden.map(id => p(id) && p(id)[2] != null ? num(p(id)[2], 2) : '—')];
    }));
})();

// 2. Entrenar el modelo de 50 millones
(() => {
  const fig = figuras[1], orden = ['asrn', 'asrn1', 'transformer', 'mamba', 'rwkv'].filter(id => D.modelo.series[id]);
  lineas(fig, {
    aria: 'Piezas por segundo al entrenar contra el largo de cada texto',
    series: () => orden.map(id => ({ id, puntos: D.modelo.series[id].map(p => [p[0], p[1] / 1e3]) })),
    ylog: false, fx: kPiezas, tituloX: 'largo de cada texto (piezas; 1k = 1 024)',
    fy: t => num(t), fv: v => `${num(v, 1)} mil/s`, tituloTip: x => `Textos de ${num(x)} piezas`,
  });
  const largos = D.modelo.series.asrn.map(p => p[0]);
  tabla(fig.querySelector('.tabla'), ['Modelo', 'Parámetros', ...largos.map(L => `${num(L)} (piezas/s)`), 'Memoria (GB)'],
    orden.map(id => [ent(id).nombre, num(D.modelo.parametros[id]), ...D.modelo.series[id].map(p => num(p[1])),
      num(Math.max(...D.modelo.series[id].map(p => p[2])), 1)]));
})();

// 3. Como se acelero
(() => {
  const fig = figuras[2];
  const fs = D.historia.filas.map(([id, nombre, v]) => ({ id, nombre, v }));
  filas(fig, {
    aria: 'Piezas por segundo de cada versión', etiqueta: 230, filas: fs,
    paneles: [{ titulo: 'miles de piezas por segundo', tipo: 'barra', dominio: [0, 300], ticks: [0, 50, 100, 150, 200, 250, 300],
      ft: t => num(t), valor: f => [f.v / 1e3], fv: v => `${num(v, 1)} mil`, fd: v => `${num(v[0] * 1e3)} piezas/s`, margen: 70 }],
  });
  const base = fs[0].v;
  tabla(fig.querySelector('.tabla'), ['Versión', 'Piezas por segundo', 'Contra el original'],
    fs.map(f => [f.nombre, num(f.v), `${num(f.v / base, 1)}×`]));
})();

// 4. Perplejidad
(() => {
  const fig = figuras[3], r = D.texto.resumen, L = D.texto.largo, largos = [String(L), String(4 * L)];
  const orden = ['asrn', 'asrn1', 'transformer', 'mamba', 'rwkv'].filter(id => r[id]);
  const fs = orden.map(id => ({ id, nombre: ent(id).nombre, r: r[id] }));
  const panel = (k, titulo) => {
    const lo = Math.min(...fs.map(f => f.r[k][0] - f.r[k][1])), hi = Math.max(...fs.map(f => f.r[k][0] + f.r[k][1]));
    const ticks = ticksLin(Math.max(0, lo - 0.08 * (hi - lo)), hi + 0.08 * (hi - lo), 4);
    return { titulo, tipo: 'punto', dominio: [ticks[0], ticks[ticks.length - 1]], ticks, ft: t => num(t),
      valor: f => f.r[k], fv: v => num(v, 1), fd: v => `${num(v[0], 1)} ± ${num(v[1], 1)}`, margen: 44 };
  };
  filas(fig, {
    aria: 'Perplejidad por modelo', filas: fs, etiqueta: 140,
    paneles: [panel(largos[0], `textos de ${num(L)} piezas`), panel(largos[1], `textos de ${num(4 * L)} piezas (4×)`)],
  });
  tabla(fig.querySelector('.tabla'), ['Modelo', `${num(L)} piezas`, `${num(4 * L)} piezas`],
    fs.map(f => [f.nombre, ...largos.map(k => `${num(f.r[k][0], 2)} ± ${num(f.r[k][1], 2)}`)]));
})();

// 5. Copia
(() => {
  const fig = figuras[4], r = D.copia.resumen, L = D.copia.largo;
  const orden = ['asrn', 'asrn1', 'transformer', 'mamba', 'rwkv', 'locales'].filter(id => r[id]);
  const fs = orden.map(id => ({ id, nombre: ent(id).nombre, r: r[id] }));
  const pct = v => v * 100 < 10 ? `${num(v * 100, 1)}%` : `${num(v * 100, 0)}%`;
  const panel = mult => ({ titulo: `${num(L * mult)} piezas (${mult}×)`, tipo: 'barra', dominio: [0, 1], ticks: [0, 0.5, 1],
    ft: t => `${num(t * 100)}%`, valor: f => f.r[String(L * mult)], fv: pct,
    fd: v => `${num(v[0] * 100, 1)}% ± ${num(v[1] * 100, 1)}`, margen: 48 });
  filas(fig, { aria: 'Aciertos al copiar por modelo y largo', filas: fs, etiqueta: 160, paneles: [panel(1), panel(4), panel(16)] });
  tabla(fig.querySelector('.tabla'), ['Modelo', ...[1, 4, 16].map(k => `${num(L * k)} (${k}×)`)],
    fs.map(f => [f.nombre, ...[1, 4, 16].map(k => { const v = f.r[String(L * k)]; return `${num(v[0] * 100, 2)}% ± ${num(v[1] * 100, 2)}`; })]));
})();

// 6. Bloques locales
(() => {
  const fig = figuras[5];
  const fs = D.bloques.filas.map(f => ({ ...f, nombre: f.nombre + (f.sigue ? '' : ' (quitada)') }));
  const pct = v => `${num(v * 100, 0)}%`;
  filas(fig, {
    aria: 'Variantes del bloque local: perplejidad y copia', filas: fs, etiqueta: 210,
    paneles: [
      { titulo: 'perplejidad, 1 024', tipo: 'barra', dominio: [0, 60], ticks: [0, 20, 40, 60], ft: t => num(t),
        valor: f => f.texto['1024'], fv: v => num(v, 1), fd: v => num(v[0], 2), margen: 40 },
      { titulo: 'copia a 4×', tipo: 'barra', dominio: [0, 1], ticks: [0, 0.5, 1], ft: t => pct(t),
        valor: f => f.copia['4096'], fv: pct, fd: v => `${num(v[0] * 100, 1)}%`, margen: 40 },
      { titulo: 'copia a 16×', tipo: 'barra', dominio: [0, 1], ticks: [0, 0.5, 1], ft: t => pct(t),
        valor: f => f.copia['16384'], fv: pct, fd: v => `${num(v[0] * 100, 1)}%`, margen: 40 }],
  });
  tabla(fig.querySelector('.tabla'), ['Bloque local', 'Perplejidad 1 024', 'Perplejidad 4 096', 'Copia 1×', 'Copia 4×', 'Copia 16×'],
    D.bloques.filas.map(f => [f.nombre + (f.sigue ? '' : ' (quitada)'), num(f.texto['1024'][0], 2), num(f.texto['4096'][0], 2),
      ...['1024', '4096', '16384'].map(k => `${num(f.copia[k][0] * 100, 1)}%`)]));
})();
</script>
'''


def main(argv=None):
    global CARPETA_SVG
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('--corrida', default=os.path.join(AQUI, 'corrida_5'),
                   help='carpeta (o resultados.json) de una corrida completa del cuaderno grande')
    a.add_argument('--salida', default=AQUI, help='donde quedan graficas/ y graficas.html')
    o = a.parse_args(argv)
    D = juntar_datos(o.corrida)
    CARPETA_SVG = os.path.join(o.salida, 'graficas')
    for hacer in GRAFICAS_SVG:
        for tema in TEMAS:
            hacer(D, tema)
    with open(os.path.join(o.salida, 'graficas.html'), 'w') as f:
        f.write(pagina(D))
    print(f'{len(GRAFICAS_SVG) * len(TEMAS)} graficas en {CARPETA_SVG} y la pagina en '
          f'{os.path.join(o.salida, "graficas.html")}')


if __name__ == '__main__':
    main()
