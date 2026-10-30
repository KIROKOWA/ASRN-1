"""Que hace el compilador de Triton con los kernels de la atencion por casilleros en ESTA GPU (o en otra, con --sm):
si los tl.dot usan Tensor Cores (instrucciones mma.sync en el PTX) o FMA en los CUDA cores, cuantos registros usa
cada kernel y cuanta pila por hilo (spills de registros). No corre nada en la GPU: solo compila. Correr desde
FlashASRN/:

    python diagnostico.py            # la GPU de esta maquina
    python diagnostico.py --sm 75    # otra (75 = T4, 80 = A100, 89 = L4), sin GPU

Medido con Triton 3.9: en sm_75 (T4) ningun tl.dot usa Tensor Cores (ni uno de 64x64 en fp16), en sm_80 y sm_89 si.
En la T4, entonces, el producto de PyTorch (cuBLAS, que si usa Tensor Cores) le gana a cualquier kernel de Triton."""
import argparse
import os
import re
import subprocess
import sys
import tempfile

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asrn_flash.nucleo as n          # noqa: E402

a = argparse.ArgumentParser()
a.add_argument('--sm', type=int, default=None)
args = a.parse_args()
if args.sm is None:
    mayor, menor = torch.cuda.get_device_capability()
    sm = 10 * mayor + menor
else:
    sm = args.sm
tipo16 = '*bf16' if sm >= 80 else '*fp16'
objetivo = GPUTarget('cuda', sm, 32)
CUOBJDUMP = os.path.join(os.path.dirname(triton.__file__), 'backends', 'nvidia', 'bin', 'cuobjdump')

PUNTEROS = {'PF': '*i64', 'ORDEN': '*i32', 'IDS': '*i32', 'BT_': '*fp32', 'BLO': '*fp32', 'LA': '*fp32', 'W': '*fp32',
            'GAMMA': '*fp32', 'SEN': '*fp32', 'LSE': '*fp32', 'DELTA': '*fp32', 'PARTES': '*fp32', 'GB_Q': '*fp32',
            'GB_K': '*fp32', 'GLA': '*fp32'}
DIEZ_Y_SEIS = ('XQ', 'YK', 'V', 'OUT', 'DO', 'GX', 'GY', 'GV', 'PHI', 'QC', 'KC', 'GPHI_Q', 'GQC', 'GPHI_K', 'GKC')
V89 = {'ORDEN': '*i64', 'PF': '*fp32'}       # el kernel de v89 lee el orden en int64 y el sufijo en firmas de 32 bits


def compilar(fn, constantes, num_warps, punteros):
    c = {k: v for k, v in constantes.items() if k in fn.arg_names}
    firma = {}
    for nombre in fn.arg_names:
        if nombre in c:
            firma[nombre] = 'constexpr'
        elif nombre in DIEZ_Y_SEIS:
            firma[nombre] = tipo16
        elif nombre in punteros:
            firma[nombre] = punteros[nombre]
        elif nombre.startswith('escala'):
            firma[nombre] = 'fp32'
        else:
            firma[nombre] = 'i32'
    k = triton.compile(ASTSource(fn=fn, signature=firma, constexprs={(fn.arg_names.index(x),): v for x, v in c.items()}),
                       target=objetivo, options={'num_warps': num_warps})
    with tempfile.NamedTemporaryFile(suffix='.cubin') as f:
        f.write(k.asm['cubin'])
        f.flush()
        uso = subprocess.run([CUOBJDUMP, '--dump-resource-usage', f.name], capture_output=True, text=True).stdout
    reg = re.search(r'REG:(\d+)', uso)
    pila = re.search(r'STACK:(\d+)', uso)
    return (len(re.findall(r'mma\.sync', k.asm['ptx'])), len(re.findall(r'fma\.rn\.f32', k.asm['ptx'])),
            int(reg.group(1)) if reg else -1, int(pila.group(1)) if pila else -1)


comun = dict(C=32, K=4, IEEE=False, A32=False, ESTABLE=True)
flash = dict(comun, DAP=128, BK=n._flash_ajuste('BK'), BD=n._flash_ajuste('BD'), EMPACADO=True)
v89 = dict(comun, PP=128, CFP=16, BD=64)
print(f'Triton {triton.__version__}, sm_{sm} ({tipo16[1:]}), receta de siempre (C=32, P=112, cf=16, sufijo 4)')
print(f'Flash: BK={flash["BK"]} BD={flash["BD"]} warps={n._flash_ajuste("WARPS")} (ASRN_FLASH_BK/BD/WARPS)\n')
print(f"{'kernel':<22} {'warps':>5} {'mma.sync':>9} {'fma.f32':>8} {'registros':>10} {'pila (B)':>9}")
filas = [(n._flash_ida, flash, n._flash_ajuste('WARPS'), PUNTEROS), (n._flash_vuelta_q, flash, n._flash_ajuste('WARPS'), PUNTEROS),
         (n._flash_vuelta_k, flash, n._flash_ajuste('WARPS'), PUNTEROS),
         (n._flash_vuelta_unica, flash, n._flash_ajuste('WARPS'), PUNTEROS),
         (n._casilleros_ida, v89, 4, {**PUNTEROS, **V89}), (n._casilleros_vuelta, v89, 4, {**PUNTEROS, **V89})]
for fn, cons, nw, punteros in filas:
    mma, fma, reg, pila = compilar(fn, cons, nw, punteros)
    print(f'{fn.__name__:<22} {nw:>5} {mma:>9} {fma:>8} {reg:>10} {pila:>9}')
print('\nmma.sync = 0: los productos van por los CUDA cores (FMA), sin Tensor Cores. pila > 0: spills de registros.')
