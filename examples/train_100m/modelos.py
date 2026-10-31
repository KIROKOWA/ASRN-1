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
"""Los dos modelos del experimento de 100 millones: ASRN y el rival, un Transformer++ (la receta de Llama: RMSNorm,
SwiGLU, RoPE y atencion con SDPA, que en una A100 con bf16 es FlashAttention-2) del mismo ancho y con casi los mismos
parametros. Es el TransformerPP de benchmarks/modelos_oficiales.py, el mismo del banco en la A100, con un diccionario
`config` para que asrn.entrenar() lo entrene, lo guarde y lo reanude igual que a ASRN (mismo bucle, mismos lotes,
misma curva de la tasa).

    crear_transformer(V, d, objetivo)   el Transformer++ de ancho d con el numero de capas mas cercano a `objetivo`
    cargar_modelo(archivo, disp)        un modelo guardado por entrenar.py, sea ASRN o Transformer++
    nombre_modelo(modelo)               'ASRN' o 'Transformer++'"""
import os
import sys

_RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _c in (_RAIZ, os.path.join(_RAIZ, 'benchmarks')):
    if _c not in sys.path:
        sys.path.insert(0, _c)

import torch                                            # noqa: E402

import asrn                                             # noqa: E402
import modelos_oficiales as mo                          # noqa: E402

TIPO_TRANSFORMER = 'transformer++'


class Transformer(mo.TransformerPP):
    """TransformerPP con `config` (lo que guardan asrn.guardar() y asrn.entrenar())."""

    def __init__(self, V, d, n_capas, cabezas=None, ff=None):
        super().__init__(V, d, n_capas, cabezas, ff)
        self.config = {'tipo': TIPO_TRANSFORMER, 'V': V, 'd': d, 'n_capas': n_capas, 'cabezas': self.cabezas,
                       'ff': ff or mo.ancho_swiglu(d)}


def contar_transformer(V, d, n_capas):
    with torch.device('meta'):
        return Transformer(V, d, n_capas).num_parametros()


def capas_transformer(V, d, objetivo):
    """El numero de capas del Transformer++ de ancho d que deja sus parametros mas cerca de `objetivo`."""
    return min(range(1, 97), key=lambda n: abs(contar_transformer(V, d, n) - objetivo))


def crear_transformer(V, d, objetivo, semilla=0):
    torch.manual_seed(semilla)
    return Transformer(V, d, capas_transformer(V, d, objetivo))


def es_transformer(config):
    return config.get('tipo') == TIPO_TRANSFORMER


def cargar_modelo(archivo, disp=None):
    """Un modelo guardado con asrn.guardar() o asrn.entrenar(): ASRN (con la capa estable) o Transformer++."""
    disp = disp or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    r = asrn.nucleo._leer(archivo, mmap=True)
    c = r['config']
    if not es_transformer(c):
        del r
        return asrn.cargar(archivo, disp)
    m = Transformer(c['V'], c['d'], c['n_capas'], c['cabezas'], c['ff'])
    m.load_state_dict(r['pesos'])
    return m.to(disp).eval()


def nombre_modelo(modelo):
    return 'Transformer++' if es_transformer(getattr(modelo, 'config', {})) else 'ASRN'
