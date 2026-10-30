"""Arma flash_asrn_t4.ipynb con el codigo de esta carpeta adentro (%%writefile), para correrlo en Colab sin clonar
el repositorio. Despues de cambiar asrn_flash/, paridad.py o banco.py:  python construir_cuaderno.py"""
import json
import os

AQUI = os.path.dirname(os.path.abspath(__file__))
ARCHIVOS = ['asrn_flash/__init__.py', 'asrn_flash/nucleo.py', 'asrn_flash/estable.py', 'paridad.py', 'banco.py']


def md(texto):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': texto.strip('\n').splitlines(keepends=True)}


def code(texto):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': texto.strip('\n').splitlines(keepends=True)}


celdas = [
    md("""
# Flash-ASRN en una T4 (Google Colab)

La atención por casilleros de ASRN 1.0 con los kernels Flash-ASRN (`FlashASRN/README.md`):

- **un solo `tl.dot`** para hash + confirmación: `X = [φ/temp ‖ Qc/√cf]`, `Y = [φ ‖ Kc]`, `D_AUG = 112 + 16 = 128`
  con la receta de siempre (antes: dos productos, uno de 112 rellenado a 128 y otro de 16);
- **sufijo exacto empacado** en un `int64` (4 piezas × 16 bits) y comparado con XOR;
- **vuelta en dos kernels sin atómicas**: preguntas (C × 2C) y llaves (simetría de banda: cada bloque de C llaves
  contra las 2C preguntas que lo ven), con el logsumexp de la ida. Cada llave se escribe una vez por tabla (el
  kernel de v89 escribe dos lugares, `(2, B·T, L, ·)`).

El código va adentro del cuaderno (celdas `%%writefile`): un paquete `asrn_flash`, copia de `asrn/` con esos
kernels. `ASRN_FLASH=0` vuelve al kernel de v89 y `ASRN_TRITON_CASILLEROS=0` a la versión de PyTorch.

**Entorno de ejecución → Cambiar tipo de entorno → GPU T4.** La T4 (sm_75) no tiene bf16 en los Tensor Cores: aquí
todo corre en **fp16** (con bf16 en una GPU anterior a sm_80, la capa vuelve sola al kernel de v89).
"""),
    code("""
!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
import torch, triton
print('torch', torch.__version__, '| triton', triton.__version__, '| GPU', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Activa la GPU: Entorno de ejecucion -> Cambiar tipo de entorno -> T4'
"""),
    md("## 1. El código\n\nCada celda escribe un archivo. `construir_cuaderno.py` las genera desde la carpeta "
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
## 2. Paridad numérica

Flash contra la referencia de PyTorch (ida, vuelta y todos los gradientes), para `CapaASRN` y `CapaASRNEstable`:
fp32 sin TF32 (salida ≤ 1e-5, gradientes ≤ 1e-4 relativos), fp16 (no más lejos de fp32 que PyTorch en fp16), sufijo
empacado y sin empacar (piezas ≥ 65 535), largos que no son múltiplo del bloque y más cortos que un bloque. También
Flash contra el kernel de v89 en fp32.
"""),
    code("!python paridad.py"),
    md("""
## 3. Tiempos: ida + vuelta de una capa

`CapaASRNEstable` (d = 256, lote 1), fp16, N de 1 024 a 262 144: Flash, el kernel de v89 y PyTorch (este solo
hasta 8 192). Mediana de 10 pasos después de calentar, y memoria pico. Para otro ancho o lote:
`!python banco.py --d 512 --lote 2`.
"""),
    code("!python banco.py --json banco_t4.json"),
    code("""
# Guardar los resultados (descarga el JSON)
from google.colab import files
files.download('banco_t4.json')
"""),
]

cuaderno = {'cells': celdas, 'metadata': {'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
                                          'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                                          'language_info': {'name': 'python'}},
            'nbformat': 4, 'nbformat_minor': 0}
with open(os.path.join(AQUI, 'flash_asrn_t4.ipynb'), 'w', encoding='utf-8') as f:
    json.dump(cuaderno, f, ensure_ascii=False, indent=1)
    f.write('\n')
print('flash_asrn_t4.ipynb:', len(celdas), 'celdas')
