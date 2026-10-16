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
"""ARCHIVO (v89): la medicion de velocidad usada al desarrollar v89; mide la capa de v89 (asrn.nucleo), no la capa
estable de ASRN 1.0, y espera la organizacion actual del repositorio (asrn/, benchmarks/rivales_lineales.py,
history/experiments/medir_velocidad_v89.py) y una GPU. Las mediciones de ASRN 1.0 son las de
benchmarks/banco_a100.ipynb.

Arma history/experiments/medir_velocidad_a100.ipynb: preparar (igual que benchmarks/pruebas_gpu_a100.ipynb, de cuyo
programa toma esas celdas), correr history/experiments/medir_velocidad_v89.py y descargar el resultado. Correr desde
la raiz del repositorio:
    python history/experiments/builders/construir_medir_velocidad.py history/experiments/medir_velocidad_a100.ipynb
(sin argumento escribe ese mismo archivo)."""
import os
import re
import sys

import nbformat

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # -> raiz
SALIDA = (sys.argv[1] if len(sys.argv) > 1 else
          os.path.join(RAIZ, 'history', 'experiments', 'medir_velocidad_a100.ipynb'))

grande = open(os.path.join(RAIZ, 'benchmarks', 'builders', 'construir_pruebas_gpu.py')).read()
preparar = re.search(r"code\(r'''\n(# Descarga el código de ASRN.*?)'''\)", grande, re.S).group(1).strip('\n')
# sin los valores por omision de las opciones del cuaderno grande (este cuaderno tiene las suyas)
preparar = re.sub(r"\n# Si la celda de configuración.*?\n\n", "\n\n", preparar, flags=re.S)
preparar = preparar.replace("if PROBAR_LINEALES and not BLOQUES:", "if True:")
gpu = re.search(r"code\(r'''\n(import subprocess\ntry:.*?)'''\)", grande, re.S).group(1).strip('\n')

celdas = [
    ('md', '''# ASRN: velocidad en GPU

> **Archivo (v89).** La medición de velocidad que se usó al desarrollar v89 (su resultado está en
> `history/results/velocidad/`): mide la capa de v89 (`asrn.nucleo`), no la capa estable que ASRN 1.0 usa por omisión,
> y espera la organización actual del repositorio (`asrn/`, `benchmarks/rivales_lineales.py`,
> `history/experiments/medir_velocidad_v89.py`). Las mediciones de ASRN 1.0 son las de `benchmarks/banco_a100.ipynb`.

Mide en una GPU real (pensado para una **A100 de Google Colab**) qué tan rápido entrena ASRN frente al Transformer,
Mamba-2 y RWKV-7 del mismo tamaño, en la misma máquina y la misma sesión, y muestra dónde se va el tiempo. Tarda unos
35 minutos (la primera compilación de cada tamaño tarda unos minutos; la celda de medición muestra en vivo en qué
parte va).

1. **Entorno de ejecución → Cambiar tipo de entorno de ejecución → A100 GPU**.
2. **Entorno de ejecución → Ejecutar todas**. Si el repositorio es privado, la preparación pide subir su ZIP
   (en GitHub: botón verde **Code → Download ZIP**).
3. Al terminar se descarga `velocidad.json`. Para compartir los resultados basta con ese archivo, o copiar el texto
   de la salida.

Qué mide:

| Parte | Qué responde |
|---|---|
| 1. Mismas cuentas | ¿Los kernels Triton dan lo mismo que la capa en PyTorch puro, en esta GPU? |
| 2. Una capa | ¿Cuánto tarda una ida y vuelta de la capa (d = 512) con textos de 1 024 a 262 144 piezas, en PyTorch, con Triton y grabada (CUDA Graph)? |
| 3. Modelo de 50 millones | ¿Cuántas piezas por segundo entrenan ASRN, el Transformer, Mamba-2 y RWKV-7 del mismo tamaño, sin y con `torch.compile`? |
| 4. Dónde se va el tiempo | ¿Qué parte de la capa tarda más, cuántos programas de GPU lanza y cuáles son los más lentos? |
| 5. El paso entero, por partes | Con el lote de entrenar de verdad: ¿cuánto tardan el vocabulario, los bloques locales, las capas ASRN (y cada parte de ellas) y AdamW? ¿Y el Transformer? Con `TORCH_NUEVO = True`, también con `torch.compile` en las partes chicas de la capa |

`TORCH_NUEVO = True` (lo normal) instala PyTorch 2.14 antes de medir, entre 5 y 10 minutos y mostrando su avance:
`torch.compile` falla con este modelo en versiones anteriores, y Colab trae una anterior. Con `False` se mide todo
menos lo compilado.'''),
    ('code', '''REPO = 'https://github.com/KIROKOWA/ASRN-1.git'
RAMA = 'main'
RAPIDO = False            # True: menos largos (unos 4 minutos)
TORCH_NUEVO = True        # instala PyTorch 2.14 (unos 5-10 minutos): sin el, no se mide torch.compile'''),
    ('code', gpu),
    ('code', preparar),
    ('code', '''import subprocess, sys
if TORCH_NUEVO:
    import torch
    if torch.__version__ < '2.14':
        print('Instalando PyTorch 2.14 (son varios gigas: entre 5 y 10 minutos)...', flush=True)
        p = subprocess.Popen([sys.executable, '-m', 'pip', 'install', '--progress-bar', 'off', 'torch==2.14.*',
                              '--index-url', 'https://download.pytorch.org/whl/cu130'],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for linea in p.stdout:                  # muestra el avance (que paquete baja o instala)
            if linea.startswith(('Collecting', 'Downloading', 'Installing', 'Successfully', 'ERROR')):
                print(linea, end='', flush=True)
        if p.wait() != 0:
            raise RuntimeError('No se pudo instalar PyTorch 2.14: cambia TORCH_NUEVO a False y vuelve a correr')
# kernels Triton de Mamba-2 y RWKV-7 (rivales_lineales.py); no cambia la version de PyTorch
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'flash-linear-attention'], capture_output=True, text=True)
print('flash-linear-attention:', 'instalada' if r.returncode == 0 else 'NO se pudo instalar: ' + r.stderr[-500:])
# corre la medicion mostrando su avance en vivo (cada parte imprime su tabla al terminar); PYTHONPATH: rivales_lineales
# esta en benchmarks/ (el script archivado lo buscaba en experimentos/, el nombre anterior de esa carpeta)
import os
entorno = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [os.path.abspath('benchmarks'),
                                                                    os.environ.get('PYTHONPATH')])))
p = subprocess.Popen([sys.executable, '-u', 'history/experiments/medir_velocidad_v89.py', '--json', 'velocidad.json']
                     + (['--rapido'] if RAPIDO else []), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                     env=entorno)
for linea in p.stdout:
    if 'Warning' not in linea and 'warnings.warn' not in linea:
        print(linea, end='', flush=True)
if p.wait() != 0:
    print('La medicion termino con un error (arriba esta el detalle)')'''),
    ('code', '''import os, sys
if 'google.colab' in sys.modules and os.path.exists('velocidad.json'):
    from google.colab import files
    files.download('velocidad.json')'''),
]
nb = nbformat.v4.new_notebook()
nb.metadata = {'accelerator': 'GPU', 'colab': {'gpuType': 'A100', 'provenance': []},
               'kernelspec': {'display_name': 'Python 3', 'name': 'python3'}, 'language_info': {'name': 'python'}}
nb.cells = [nbformat.v4.new_markdown_cell(t) if k == 'md' else nbformat.v4.new_code_cell(t) for k, t in celdas]
for i, c in enumerate(nb.cells):
    c.id = f'velocidad-{i}'
nbformat.validate(nb)
nbformat.write(nb, SALIDA)
print(SALIDA, len(nb.cells), 'celdas')
