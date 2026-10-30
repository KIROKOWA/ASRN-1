"""Arma flash_asrn_colab.ipynb con el codigo de esta carpeta adentro (%%writefile), para correrlo en Colab sin clonar
el repositorio. Despues de cambiar asrn_flash/, paridad.py o banco.py:  python construir_cuaderno.py"""
import json
import os

AQUI = os.path.dirname(os.path.abspath(__file__))
ARCHIVOS = ['asrn_flash/__init__.py', 'asrn_flash/nucleo.py', 'asrn_flash/estable.py', 'paridad.py', 'banco.py', 'diagnostico.py', 'perfil.py', 'escritura.py']


def md(texto):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': texto.strip('\n').splitlines(keepends=True)}


def code(texto):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': texto.strip('\n').splitlines(keepends=True)}


celdas = [
    md("""
# Flash-ASRN en Colab (L4 o T4)

La atención por casilleros de ASRN 1.0 con los kernels Flash-ASRN (`FlashASRN/README.md`):

- **un solo `tl.dot`** para hash + confirmación: `X = [φ/temp ‖ Qc/√cf]`, `Y = [φ ‖ Kc]`, `D_AUG = 112 + 16 = 128`,
  calculado en rebanadas de `BK` columnas para que no haya spills de registros;
- **sufijo exacto empacado** en un `int64` (4 piezas × 16 bits) y comparado con XOR;
- **vuelta sin atómicas**, de dos formas: `unica` (un kernel, por omisión) o `banda` (dos kernels con simetría de
  banda y el logsumexp de la ida: 20% menos memoria, un recálculo más). `ASRN_FLASH_VUELTA` elige.

El código va adentro del cuaderno (celdas `%%writefile`): un paquete `asrn_flash`, copia de `asrn/` con esos
kernels. `ASRN_FLASH=0` vuelve al kernel de v89 y `ASRN_TRITON_CASILLEROS=0` a la versión de PyTorch.

**Qué GPU elegir (Entorno de ejecución → Cambiar tipo de entorno):**

- **L4** (sm_89): Triton usa Tensor Cores (`mma.sync`) y bf16. Es la GPU donde Flash-ASRN puede rendir.
- **T4** (sm_75): con Triton 3.x, ningún `tl.dot` usa Tensor Cores (ni uno de 64×64 en fp16: se compila a FMA en
  los CUDA cores). Ahí PyTorch (cuBLAS, que sí los usa) le gana a cualquier kernel de Triton. Corre en fp16.

La sección 1 lo comprueba en tu GPU sin ejecutar nada.
"""),
    code("""
!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
import torch, triton
print('torch', torch.__version__, '| triton', triton.__version__, '| GPU', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Activa la GPU: Entorno de ejecucion -> Cambiar tipo de entorno -> L4 o T4'
GPU = torch.cuda.get_device_name().replace(' ', '_')
"""),
    md("## 0. El código\n\nCada celda escribe un archivo. `construir_cuaderno.py` las genera desde la carpeta "
       "`FlashASRN/` del repositorio."),
    code("import os\nos.makedirs('asrn_flash', exist_ok=True)"),
]
for nombre in ARCHIVOS:
    with open(os.path.join(AQUI, nombre), encoding='utf-8') as f:
        celda = code('')          # sin strip: el archivo escrito tiene que ser identico al de la carpeta
        celda['source'] = f'%%writefile {nombre}\n{f.read()}'.splitlines(keepends=True)
        celdas.append(celda)
celdas += [
    md("""
## 1. Qué hace el compilador en esta GPU

Por kernel: instrucciones `mma.sync` (Tensor Cores), `fma.f32` (CUDA cores), registros y pila por hilo (spills).
Solo compila, no ejecuta.
"""),
    code("!python diagnostico.py"),
    md("""
## 2. Paridad numérica

Flash contra la referencia de PyTorch (ida, vuelta y todos los gradientes), para `CapaASRN` y `CapaASRNEstable`:
fp32 sin TF32 (salida ≤ 1e-5, gradientes ≤ 1e-4 relativos), 16 bits (no más lejos de fp32 que PyTorch en 16 bits),
sufijo empacado y sin empacar (piezas ≥ 65 535), largos que no son múltiplo del bloque y más cortos que un bloque.
También Flash contra el kernel de v89 en fp32.
"""),
    code("!python paridad.py"),
    md("""
## 2b. Escritura

Al escribir, el inicio (prompt) pasa por el kernel de casilleros; cada pieza nueva va por la búsqueda O(1) de
PyTorch. Comprueba que escribir paso a paso da los mismos logits que el texto entero (con Flash, v89 y PyTorch, en
las dos capas) y que los tres escriben el mismo texto. Después mide el prefill y los ms por pieza nueva, con inicios
de 1 024 a 32 768 piezas, en 32 bits y en 16.
"""),
    code("!python escritura.py"),
    md("""
## 3. Tiempos: ida + vuelta de una capa

`CapaASRNEstable` (d = 256, lote 1), N de 1 024 a 262 144: Flash (vuelta única y en banda), el kernel de v89 y
PyTorch. Mediana de 10 pasos después de calentar, y memoria pico. Un modo sin memoria sale como OOM.
"""),
    code("!python banco.py --json banco_{GPU}.json"),
    md("""
## 4. En qué se va el tiempo (perfil)

En la primera medición en L4, hasta N = 8 192 la capa tardaba ~11 ms sin importar el largo: ese piso no es el kernel
de casilleros. `perfil.py` separa el reloj del paso, el tiempo que la GPU trabaja de verdad y cuántos kernels se
lanzan, y lista los kernels y las operaciones de CPU que más pesan. Copia la salida completa de las dos celdas.
"""),
    code("!python perfil.py --largo 8192"),
    code("!python perfil.py --largo 131072 --filas 20"),
    md("""
## 5. Barrido de tiles de Flash (opcional)

Las tiles por omisión (`BK=16`, `BD=32`, 8 warps) son las que no hacen spills según el compilador; la más rápida
puede ser otra. Mide solo Flash en dos largos con cada combinación.
"""),
    code("""
for warps in (4, 8):
    for bk, bd in ((16, 32), (32, 32), (32, 64)):
        !ASRN_FLASH_WARPS={warps} ASRN_FLASH_BK={bk} ASRN_FLASH_BD={bd} python banco.py --modos flash --largos 65536 | tail -2
"""),
    code("""
# Guardar los resultados (descarga el JSON)
from google.colab import files
files.download(f'banco_{GPU}.json')
"""),
]

cuaderno = {'cells': celdas, 'metadata': {'accelerator': 'GPU', 'colab': {'gpuType': 'L4', 'provenance': []},
                                          'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                                          'language_info': {'name': 'python'}},
            'nbformat': 4, 'nbformat_minor': 0}
with open(os.path.join(AQUI, 'flash_asrn_colab.ipynb'), 'w', encoding='utf-8') as f:
    json.dump(cuaderno, f, ensure_ascii=False, indent=1)
    f.write('\n')
print('flash_asrn_colab.ipynb:', len(celdas), 'celdas')
