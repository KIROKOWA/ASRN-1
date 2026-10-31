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
"""Arma examples/train_100m/experimento_100m.ipynb (sin salidas). Correr desde la raiz del repositorio:
    python benchmarks/builders/construir_experimento_100m.py examples/train_100m/experimento_100m.ipynb
(sin argumento escribe ese mismo archivo)."""
import os
import sys

import nbformat

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # benchmarks/builders -> raiz
SALIDA_POR_OMISION = os.path.join(RAIZ, 'examples', 'train_100m', 'experimento_100m.ipynb')

CELDAS = []


def md(texto):
    CELDAS.append(nbformat.v4.new_markdown_cell(texto.strip('\n')))


def code(texto):
    CELDAS.append(nbformat.v4.new_code_cell(texto.strip('\n')))


md(r'''
# El experimento de 100 millones: ¿ASRN funciona de verdad?

Este cuaderno entrena **dos** modelos de lenguaje de ~100 millones de parámetros con **los mismos datos de FineWeb,
la misma receta y casi los mismos parámetros**, y después los compara en las pruebas que dicen si ASRN cumple lo que
promete:

| | ASRN 1.0 | Transformer++ (el rival) |
|---|---|---|
| Forma | 12 bloques de ancho 768, 6 capas ASRN | 9 capas de ancho 768 (la receta de Llama: RMSNorm, SwiGLU, RoPE, FlashAttention-2) |
| Parámetros | 103.5 millones | 102.3 millones |
| Datos, tokenizador, lotes, tasa, pasos | iguales | iguales |

**Las pruebas** (cada una responde una pregunta):

| Prueba | Pregunta |
|---|---|
| Perplejidad según el contexto | ¿Predice mejor con más contexto, incluso más allá de las 1 024 piezas con las que entrenó? |
| Aguja en el pajar | ¿Encuentra una clave de 5 cifras escondida en 1k–32k piezas de texto real? |
| Copiar un pasaje | Dado el comienzo de un pasaje que está en el texto, ¿sigue copiándolo bien? (con un control sin el pasaje) |
| LAMBADA, HellaSwag, ARC-Easy | ¿Qué tan buen modelo de lenguaje es, en las pruebas estándar? |
| Velocidad de entrenamiento | ¿Su velocidad sigue sin depender del largo a 100 millones? (predicción 3 del reporte técnico) |
| Escritura | ¿El costo por pieza nueva es plano en la GPU? (predicción 10) |

Al final hay una **demo de buscador**: subes un PDF, escribes el comienzo de una frase, el buscador te dice en qué
página está y el modelo, leyendo el documento entero, la continúa.

**Tiempo en una A100** (con `PIEZAS = 2_000_000_000`): datos 20–40 min · ASRN 5–7 h · Transformer++ 4–6 h · pruebas
~1 h. Con `PIEZAS = 1_000_000_000` el entrenamiento tarda la mitad. **Todo se guarda en Drive y se puede cortar y
seguir**: si Colab se desconecta, abre el cuaderno y dale otra vez a **Ejecutar todas**; lo que ya está hecho
(datos, pasos de entrenamiento, pruebas) no se repite.

**Si ya corriste `entrenar_asrn_100m.ipynb`** con la misma carpeta de Drive, este cuaderno usa esos datos y ese
modelo, y solo entrena el rival y corre las pruebas.

**Cómo correrlo:** Entorno de ejecución → Cambiar tipo de entorno de ejecución → **A100 GPU**; revisa la
configuración; **Ejecutar todas**.
''')

code(r'''
# Configuración. Lo normal es no cambiar nada.
CARPETA_DRIVE = '/content/drive/MyDrive/asrn_100m'  # la misma del cuaderno de entrenamiento: comparten datos y modelo
FUENTE = 'fineweb'             # 'fineweb', 'fineweb-edu' o 'fineweb2-es' (FineWeb2 en español; ver la nota de abajo)
PIEZAS = 2_000_000_000         # piezas de entrenamiento de CADA modelo: ~20 por parámetro. 1_000_000_000 = la mitad de tiempo
VAL = 10_000_000               # piezas de validación (de un archivo que el entrenamiento no usa)
ANCHO, CAPAS = 768, 12         # el ASRN de 103.5 millones; el rival toma el mismo ancho y los parámetros más cercanos
LARGO, LOTE, ACUMULAR = 1024, 16, 32   # si falta memoria: LOTE = 8 y ACUMULAR = 64 (el mismo paso)
LR = 2e-3                      # la misma tasa para los dos
COMPILAR = True                # PyTorch 2.14 y torch.compile (~25% más rápido; la primera vez tarda unos minutos)
ENTRENAR_RIVAL = True          # sin el rival, las pruebas no tienen con qué comparar
PRUEBAS = 'posiciones,aguja,cita,lambada,hellaswag,arc,velocidad,escritura'
TEXTOS_LARGOS = 'pg19'         # libros de PG-19 para la prueba de posiciones, o una carpeta de Drive con .txt/.pdf largos
REPO = 'https://github.com/KIROKOWA/ASRN-1.git'
RAMA = 'main'                  # la rama con examples/train_100m/pruebas.py
''')

md(r'''
**Sobre FineWeb2 en español (`FUENTE = 'fineweb2-es'`).** Funciona, pero con dos salvedades: el tokenizador sigue
siendo el de GPT-2, hecho para inglés (en español cada palabra ocupa más piezas, así que el mismo número de piezas es
menos texto), y LAMBADA, HellaSwag y ARC son en inglés, así que se omiten. Para el primer experimento conviene
`'fineweb'`: el que se compara con todo lo publicado. Cada fuente necesita su propia `CARPETA_DRIVE`.
''')

md(r'''
## 1. GPU y Google Drive
''')

code(r'''
import os, subprocess, sys
try:
    print(subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=True).stdout)
except (OSError, subprocess.CalledProcessError):
    print('No hay GPU. Entorno de ejecución → Cambiar tipo de entorno de ejecución → A100 GPU, y vuelve a empezar.')
EN_COLAB = 'google.colab' in sys.modules
if EN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
os.makedirs(CARPETA_DRIVE, exist_ok=True)
DATOS = os.path.join(CARPETA_DRIVE, 'datos')
MODELO = os.path.join(CARPETA_DRIVE, 'modelo')          # el ASRN (la misma carpeta que entrenar_asrn_100m.ipynb)
RIVAL = os.path.join(CARPETA_DRIVE, 'rival')            # el Transformer++
RESULTADOS = os.path.join(CARPETA_DRIVE, 'pruebas')     # un .json por modelo y prueba, RESUMEN.md y gráficas
print('Todo queda en', CARPETA_DRIVE)
''')

md(r'''
## 2. El código

Se usa una copia guardada en Drive (`asrn_100m/codigo`) para que todas las sesiones usen el mismo código. Si no
existe, o es una copia vieja sin las pruebas, se baja de GitHub (o del ZIP que subas). Para usar una versión nueva,
borra esa carpeta de Drive.
''')

code(r'''
import glob, shutil, zipfile
CODIGO = os.path.join(CARPETA_DRIVE, 'codigo')

def _tiene(carpeta):
    return all(os.path.exists(os.path.join(carpeta, *p.split('/'))) for p in
               ('asrn/nucleo.py', 'examples/train_100m/pruebas.py', 'examples/train_100m/modelos.py',
                'benchmarks/modelos_oficiales.py'))

if not _tiene(CODIGO):
    tmp = '/content/asrn_repo'
    shutil.rmtree(tmp, ignore_errors=True)
    if os.environ.get('ASRN_DIR'):                       # para revisar el cuaderno fuera de Colab
        shutil.copytree(os.environ['ASRN_DIR'], tmp, ignore=shutil.ignore_patterns('.git', '__pycache__'))
    else:
        r = subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', RAMA, REPO, tmp], capture_output=True,
                           text=True, env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'})
        if r.returncode != 0:
            if not EN_COLAB:
                raise RuntimeError(f'No se pudo descargar {REPO}: {r.stderr.strip()}')
            print(f'No se pudo bajar {REPO} (rama {RAMA}); si es privado, sube su ZIP (en GitHub: Code → Download ZIP).')
            from google.colab import files
            subido = files.upload()
            if not subido:
                raise RuntimeError('No se subió ningún archivo')
            shutil.rmtree('/content/zip_asrn', ignore_errors=True)
            with zipfile.ZipFile(next(iter(subido))) as z:
                z.extractall('/content/zip_asrn')
            raices = sorted(glob.glob('/content/zip_asrn/**/asrn/nucleo.py', recursive=True), key=len)
            if not raices:
                raise RuntimeError('Ese ZIP no tiene asrn/nucleo.py: descarga el ZIP del repositorio ASRN')
            shutil.copytree(os.path.dirname(os.path.dirname(raices[0])), tmp)
    if not _tiene(tmp):
        raise RuntimeError(f'Ese código no tiene examples/train_100m/pruebas.py: usa la rama que lo trae (RAMA)')
    shutil.rmtree(CODIGO, ignore_errors=True)
    shutil.copytree(tmp, CODIGO, ignore=shutil.ignore_patterns('.git', '__pycache__', 'results'))
os.chdir(CODIGO)
sys.path[:0] = [CODIGO, os.path.join(CODIGO, 'examples', 'train_100m')]
print('Código en', CODIGO)
''')

md(r'''
## 3. Instalar lo necesario

`tiktoken` (el tokenizador de GPT-2), `datasets` (LAMBADA, HellaSwag, ARC y PG-19), `pypdf` (la demo) y, con
`COMPILAR = True`, PyTorch 2.14 (5–10 minutos, una vez por sesión).
''')

code(r'''
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'tiktoken', 'pyarrow', 'huggingface_hub', 'datasets',
                'pypdf', 'plotly', 'matplotlib'], check=True)
if COMPILAR:
    version = subprocess.run([sys.executable, '-c', 'import torch; print(torch.__version__)'], capture_output=True,
                             text=True).stdout.strip()
    if tuple(int(n) for n in version.split('+')[0].split('.')[:2]) < (2, 14):
        print(f'PyTorch {version} -> 2.14 (son varios gigas: entre 5 y 10 minutos)...', flush=True)
        p = subprocess.Popen([sys.executable, '-m', 'pip', 'install', '--progress-bar', 'off', 'torch==2.14.*',
                              '--index-url', 'https://download.pytorch.org/whl/cu130'],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for linea in p.stdout:
            if linea.startswith(('Collecting', 'Downloading', 'Installing', 'Successfully', 'ERROR')):
                print(linea, end='', flush=True)
        if p.wait() != 0:
            print('No se pudo instalar PyTorch 2.14: se entrena sin compilar (algo más lento)')
            COMPILAR = False
import torch
print('PyTorch', torch.__version__, '| compilar:', COMPILAR)
''')

md(r'''
## 4. Los dos modelos
''')

code(r'''
import asrn, modelos
V = 50257
cfg = asrn.ConfigASRN(V=V, d=ANCHO, n_capas=CAPAS)
n_asrn = cfg.contar_parametros()
capas_rival = modelos.capas_transformer(V, ANCHO, n_asrn)
n_rival = modelos.contar_transformer(V, ANCHO, capas_rival)
print(f'ASRN:          {CAPAS} bloques de ancho {ANCHO}, {len(range(0, CAPAS - 1, cfg.largo_cada))} capas ASRN: '
      f'{n_asrn:,} parámetros')
print(f'Transformer++: {capas_rival} capas de ancho {ANCHO}: {n_rival:,} parámetros '
      f'({100 * (n_rival / n_asrn - 1):+.1f}%)')
assert n_asrn >= 100e6, f'{n_asrn:,} parámetros: sube ANCHO o CAPAS para pasar de 100 millones'
por_paso = LOTE * ACUMULAR * LARGO
pasos = -(-PIEZAS // por_paso)
print(f'\nCada uno: {pasos:,} pasos de {por_paso:,} piezas = {pasos * por_paso / 1e9:.2f} mil millones de piezas')
''')

md(r'''
## 5. Preparar los datos

Baja FineWeb, lo tokeniza y guarda las piezas en `asrn_100m/datos`. Si ya están (de otra sesión o del cuaderno de
entrenamiento), no hace nada; si se cortó, sigue donde quedó.
''')

code(r'''
def correr(argumentos):
    """Corre un script mostrando su salida en vivo. Si detienes la celda, le avisa (Ctrl+C) para que guarde y salga."""
    import signal
    p = subprocess.Popen([sys.executable, '-u'] + argumentos, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    try:
        for linea in p.stdout:
            if 'Warning' not in linea and 'warnings.warn' not in linea:
                print(linea, end='', flush=True)
    except KeyboardInterrupt:
        print('\nDeteniendo (guarda antes de salir)...', flush=True)
        p.send_signal(signal.SIGINT)
        for linea in p.stdout:
            print(linea, end='', flush=True)
    return p.wait()

if correr(['examples/train_100m/preparar_fineweb.py', '--salida', DATOS, '--piezas', str(PIEZAS), '--val', str(VAL),
           '--fuente', FUENTE, '--temporal', '/content/fineweb_tmp']) != 0:
    raise RuntimeError('La preparación de los datos terminó con un error (arriba está el detalle)')
''')

md(r'''
## 6. Entrenar ASRN

Imprime cada 10 pasos la pérdida, la velocidad y cuánto falta; cada 250 pasos, la perplejidad de validación. Guarda
cada 100 pasos en `asrn_100m/modelo/`. Si ya terminó, no hace nada; si se cortó, sigue desde el último punto
guardado. Para detenerlo a propósito: el botón ■ (guarda antes de salir).
''')

code(r'''
receta = ['--datos', DATOS, '--ancho', str(ANCHO), '--capas', str(CAPAS), '--largo', str(LARGO), '--lote', str(LOTE),
          '--acumular', str(ACUMULAR), '--piezas', str(PIEZAS), '--lr', str(LR)] + (['--compilar'] if COMPILAR else [])

def entrenar(carpeta, final, extra=()):
    if os.path.exists(os.path.join(carpeta, final)):
        print(f'Ya está entrenado: {os.path.join(carpeta, final)}')
        return
    if correr(['examples/train_100m/entrenar.py', '--salida', carpeta] + receta + list(extra)) != 0:
        raise RuntimeError('El entrenamiento terminó con un error (arriba está el detalle)')

entrenar(MODELO, 'asrn_100m.pt')
''')

md(r'''
## 7. Entrenar el rival: Transformer++

El mismo programa con `--modelo transformer`: el mismo bucle (`asrn.entrenar`), los mismos lotes de los mismos datos,
la misma tasa y los mismos pasos. Guarda en `asrn_100m/rival/`.
''')

code(r'''
if ENTRENAR_RIVAL:
    entrenar(RIVAL, 'transformer_100m.pt', ['--modelo', 'transformer'])
else:
    print('ENTRENAR_RIVAL = False: no se entrena el Transformer++')
''')

md(r'''
## 8. Las curvas de los dos

Pérdida de entrenamiento y perplejidad de validación según las piezas vistas. Se puede correr en cualquier momento.
''')

code(r'''
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def suave(xs, k=10):
    out, acc = [], []
    for x in xs:
        acc = (acc + [x])[-k:]
        out.append(sum(acc) / len(acc))
    return out

fig = make_subplots(rows=1, cols=3, subplot_titles=('Pérdida de entrenamiento', 'Perplejidad de validación',
                                                    'Piezas por segundo'))
for nombre, carpeta, color in (('ASRN', MODELO, '#0d7465'), ('Transformer++', RIVAL, '#c0562a')):
    punto = os.path.join(carpeta, 'modelo.pt')
    if not os.path.exists(punto):
        continue
    estado = asrn.nucleo._leer(punto, mmap=True)
    hist = estado['historial']
    tren = [h for h in hist if 'perdida' in h]
    val = [h for h in hist if 'val_perdida' in h]
    x = [h['paso'] * por_paso / 1e9 for h in tren]
    fig.add_trace(go.Scatter(x=x, y=suave([h['perdida'] for h in tren]), name=nombre, line=dict(color=color)), 1, 1)
    fig.add_trace(go.Scatter(x=[h['paso'] * por_paso / 1e9 for h in val], y=[h['val_perplejidad'] for h in val],
                             name=nombre, mode='lines+markers', line=dict(color=color), showlegend=False), 1, 2)
    fig.add_trace(go.Scatter(x=x, y=[h['piezas_s'] for h in tren], name=nombre, line=dict(color=color, width=1),
                             showlegend=False), 1, 3)
    if val:
        print(f"{nombre:>14}: paso {estado['paso']:,}; mejor perplejidad de validación "
              f"{min(h['val_perplejidad'] for h in val):.2f}")
fig.update_yaxes(type='log', row=1, col=2)
fig.update_xaxes(title_text='miles de millones de piezas vistas')
fig.update_layout(height=420, template='plotly_white')
fig.write_html(os.path.join(CARPETA_DRIVE, 'curvas_dos_modelos.html'))
fig.show()
''')

md(r'''
## 9. Las pruebas

Corre cada prueba con cada modelo y guarda el resultado en `asrn_100m/pruebas/<asrn|transformer>/<prueba>.json`.
Lo que ya está no se repite (para repetir una, borra su `.json`). Usa el modelo final; si un entrenamiento no terminó,
usa el mejor guardado hasta ahora y lo avisa (en ese caso, los números no son los definitivos). Unos 20–40 minutos
por modelo.
''')

code(r'''
def archivo_modelo(carpeta, final):
    for nombre in (final, 'modelo.mejor.pt'):
        ruta = os.path.join(carpeta, nombre)
        if os.path.exists(ruta):
            if nombre != final:
                print(f'AVISO: {carpeta} no terminó de entrenar; se prueba {nombre} (no son los números definitivos)')
            return ruta
    return None

MODELOS = {n: archivo_modelo(c, f) for n, c, f in (('ASRN', MODELO, 'asrn_100m.pt'),
                                                    ('Transformer++', RIVAL, 'transformer_100m.pt'))}
for nombre, ruta in MODELOS.items():
    if ruta is None:
        print(f'{nombre}: no hay modelo, se salta')
        continue
    print(f'\n===== {nombre}: {ruta} =====')
    if correr(['examples/train_100m/pruebas.py', '--modelo', ruta, '--datos', DATOS, '--salida', RESULTADOS,
               '--pruebas', PRUEBAS, '--textos_largos', TEXTOS_LARGOS]) != 0:
        raise RuntimeError('Las pruebas terminaron con un error (arriba está el detalle)')
''')

md(r'''
## 10. Los resultados

`asrn_100m/pruebas/RESUMEN.md` tiene todas las tablas, y las gráficas están en la misma carpeta.

**Cómo leerlos**

- **Perplejidad según el contexto**: los dos entrenaron con textos de 1 024 piezas. Si ASRN funciona, su perplejidad
  sigue bajando (o al menos no sube) con 4k–32k piezas, mientras que la del Transformer++ sube fuera de su largo de
  entrenamiento (RoPE sin ajustes). En la validación de FineWeb los documentos son cortos: la prueba con libros
  (PG-19) es la que dice si el contexto largo *ayuda*.
- **Aguja y copia**: en 1 024 piezas los dos deberían andar bien; más allá, solo un modelo que recupera del contexto
  lejano puede. En la copia, compara siempre con el **control**: lo que pasa del control es recuperación.
- **LAMBADA, HellaSwag, ARC**: la calidad general. A esta escala se esperan números modestos (HellaSwag ~28–31%,
  con 25% de azar). Lo que importa es la diferencia entre los dos, con el mismo presupuesto.
- **Velocidad y escritura**: piezas/s casi planas con el largo y ms/pieza planos con el contexto confirman las
  predicciones 3 y 10.

Con una sola semilla por modelo, las diferencias chicas (por ejemplo, menos de 1 punto en HellaSwag) no son
concluyentes.
''')

code(r'''
import importlib, pruebas
from IPython.display import Image, Markdown, display
importlib.reload(pruebas)
display(Markdown(pruebas.resumir(RESULTADOS)))
for png in ('posiciones.png', 'aguja.png', 'cita.png', 'velocidad.png', 'escritura.png'):
    ruta = os.path.join(RESULTADOS, png)
    if os.path.exists(ruta):
        display(Image(ruta))
''')

md(r'''
## 11. Demo: buscador en un PDF

Sube un PDF (o pon su ruta en Drive en `DOCUMENTO`) y escribe en `FRASE` el comienzo de una frase que esté en el
documento. El buscador:

1. **Busca la frase exacta** y dice en qué páginas aparece. Esto lo hace una búsqueda normal, sin modelo: es
   instantáneo y nunca se equivoca.
2. **Le da al modelo el documento entero**, seguido de la frase, y el modelo la continúa. Si recupera bien del
   contexto, copia lo que de verdad sigue en el documento. La demo cuenta cuántas piezas seguidas coinciden.

Los modelos están entrenados en inglés: con un PDF en inglés la comparación es justa. Con documentos de más de
131 072 piezas (~300 páginas), el modelo lee solo las últimas 131 072.
''')

code(r'''
DOCUMENTO = ''        # ruta de un .pdf o .txt en Drive; vacío = subirlo ahora
FRASE = ''            # el comienzo de una frase del documento (unas 6-15 palabras)
N_NUEVOS = 40         # cuántas piezas escribe el modelo

import tiktoken
enc = tiktoken.get_encoding('gpt2')
if not DOCUMENTO and EN_COLAB:
    from google.colab import files
    subido = files.upload()
    DOCUMENTO = os.path.join('/content', next(iter(subido))) if subido else ''
if DOCUMENTO and FRASE:
    for nombre, ruta in MODELOS.items():
        if ruta is None:
            continue
        m = modelos.cargar_modelo(ruta)
        r = pruebas.buscar(m, enc, DOCUMENTO, FRASE, n_nuevos=N_NUEVOS)
        print(f'===== {nombre} =====')
        if r['apariciones']:
            for a in r['apariciones'][:10]:
                print(f"  página {a['pagina']}: ...{a['contexto']}...")
        else:
            print('  la frase no aparece tal cual en el documento')
        print(f"  documento: {r['piezas_documento']:,} piezas" + (' (recortado)' if r['recortado'] else '')
              + f" | prefijo {r['prefijo_s']:.2f} s | {r['ms_por_pieza']:.1f} ms por pieza nueva")
        print(f"  el modelo escribe:  {FRASE} >> {r['escrito']!r}")
        if r['real'] is not None:
            print(f"  en el documento:    {FRASE} >> {r['real']!r}")
            print(f"  piezas iguales seguidas: {r['piezas_iguales_seguidas']} de {N_NUEVOS}")
        del m
        torch.cuda.empty_cache()
else:
    print('Pon un DOCUMENTO (o súbelo) y una FRASE, y vuelve a correr esta celda.')
''')

md(r'''
## 12. Llevar los resultados al repositorio

Descarga `asrn_100m/pruebas/` (el ZIP de abajo) y ponlo en el repositorio como `results/fineweb_100m/`, junto con
`registro.txt` de cada modelo (el ZIP ya los trae). La GPU y la versión de PyTorch quedan en
`pruebas/asrn/modelo.json`; anota tú el commit del código que usaste. Los números de este experimento son de **una
semilla por modelo**: si una diferencia es chica, repetir con otra semilla antes de afirmarla.
''')

code(r'''
zip_ = shutil.make_archive('/content/resultados_100m', 'zip', RESULTADOS)
for carpeta, nombre in ((MODELO, 'registro_asrn.txt'), (RIVAL, 'registro_transformer.txt')):
    if os.path.exists(os.path.join(carpeta, 'registro.txt')):
        with zipfile.ZipFile(zip_, 'a') as z:
            z.write(os.path.join(carpeta, 'registro.txt'), nombre)
print('ZIP:', zip_)
if EN_COLAB:
    from google.colab import files
    files.download(zip_)
''')


def construir(ruta):
    nb = nbformat.v4.new_notebook()
    nb.metadata = {'accelerator': 'GPU', 'colab': {'gpuType': 'A100', 'machine_shape': 'hm', 'provenance': [],
                                                   'name': 'experimento_100m.ipynb'},
                   'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}, 'language_info': {'name': 'python'}}
    nb.cells = CELDAS
    for i, c in enumerate(nb.cells):
        c.id = f'exp100m-{i}'
    nbformat.validate(nb)
    nbformat.write(nb, ruta)
    print(f'{ruta}: {len(nb.cells)} celdas')


if __name__ == '__main__':
    construir(sys.argv[1] if len(sys.argv) > 1 else SALIDA_POR_OMISION)
