"""Tiempos de ida + vuelta de una capa ASRN (CapaASRNEstable, la de omision) con Flash-ASRN (vuelta unica y en
banda), con el kernel de v89 y con la version de PyTorch, para largos N de 1 024 a 262 144. Solo GPU. Correr desde FlashASRN/:

    python banco.py [--d 256] [--lote 1] [--largos 1024,4096,...] [--json banco.json]

Mide con eventos de CUDA (mediana de varias repeticiones despues de calentar) y la memoria pico de cada modo. En una
T4 (sm_75) usa fp16; en sm_80 o mas (A100, L4), bf16. Un modo que se queda sin memoria se anota como OOM."""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asrn_flash.estable as est          # noqa: E402

a = argparse.ArgumentParser()
a.add_argument('--d', type=int, default=256)
a.add_argument('--lote', type=int, default=1)
a.add_argument('--largos', default='1024,2048,4096,8192,16384,32768,65536,131072,262144')
a.add_argument('--pytorch_hasta', type=int, default=10 ** 9, help='la version de PyTorch solo hasta este largo')
a.add_argument('--modos', default='flash,flash_banda,v89,pytorch', help='cuales medir, separados por comas')
a.add_argument('--repeticiones', type=int, default=10)
a.add_argument('--json', default=None)
args = a.parse_args()

assert torch.cuda.is_available(), 'banco.py necesita una GPU'
torch.backends.cuda.matmul.allow_tf32 = False
MEDIO = torch.bfloat16 if torch.cuda.get_device_capability() >= (8, 0) else torch.float16
# (ASRN_TRITON_CASILLEROS, ASRN_FLASH, ASRN_FLASH_VUELTA)
TODOS = {'flash': ('1', '1', 'unica'), 'flash_banda': ('1', '1', 'banda'), 'v89': ('1', '0', 'unica'),
         'pytorch': ('0', '0', 'unica')}
MODOS = {m: TODOS[m] for m in args.modos.split(',')}


def medir(capa, modo, N):
    os.environ['ASRN_TRITON_CASILLEROS'], os.environ['ASRN_FLASH'], os.environ['ASRN_FLASH_VUELTA'] = MODOS[modo]
    g = torch.Generator(device='cuda').manual_seed(0)
    x = torch.randint(0, 8000, (args.lote, N), device='cuda', generator=g)
    x[:, N // 2:N // 2 + N // 4] = x[:, :N // 4]                                 # trozo repetido: casilleros llenos
    emb = torch.randn(8000, args.d, device='cuda', generator=g)
    E = emb[x].requires_grad_()
    h = torch.randn(args.lote, N, args.d, device='cuda', generator=g).requires_grad_()
    gy = torch.randn(args.lote, N, args.d, device='cuda', generator=g)

    def paso():
        with torch.autocast('cuda', dtype=MEDIO):
            y = capa(E, h, x)
        y.float().backward(gy)
        E.grad = h.grad = None
        capa.zero_grad(set_to_none=True)

    for _ in range(3):                                                           # calentar (y compilar los kernels)
        paso()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tiempos = []
    for _ in range(args.repeticiones):
        i, f = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        i.record()
        paso()
        f.record()
        torch.cuda.synchronize()
        tiempos.append(i.elapsed_time(f))
    return sorted(tiempos)[len(tiempos) // 2], torch.cuda.max_memory_allocated() / 2 ** 20


torch.manual_seed(0)
capa = est.CapaASRNEstable(args.d).cuda()
import asrn_flash.nucleo as _n                                                  # noqa: E402
print(f'{torch.cuda.get_device_name()}  {MEDIO}  d={args.d}  lote={args.lote}  (ida + vuelta de una capa, mediana)  '
      + ('Flash con autotuning' if _n._flash_auto() else
         f"Flash BK={_n._flash_ajuste('BK')} BD={_n._flash_ajuste('BD')} warps={_n._flash_ajuste('WARPS')}"))
print(f"{'N':>8} | {'flash ms':>9} {'MiB':>7} | {'banda ms':>9} {'MiB':>7} | {'v89 ms':>9} {'MiB':>7} | "
      f"{'pytorch ms':>10} {'MiB':>7} | flash/v89")
filas = []
for N in [int(n) for n in args.largos.split(',')]:
    fila = {'N': N}
    for modo in TODOS:
        if modo not in MODOS:
            fila[modo] = None
            continue
        if modo == 'pytorch' and N > args.pytorch_hasta:
            fila[modo] = None
            continue
        try:
            fila[modo] = medir(capa, modo, N)
        except torch.OutOfMemoryError:
            fila[modo] = 'OOM'
        torch.cuda.empty_cache()
    filas.append(fila)

    def celda(v, ancho=9):
        if v is None:
            return f"{'-':>{ancho}} {'':>7}"
        if v == 'OOM':
            return f"{'OOM':>{ancho}} {'':>7}"
        return f'{v[0]:>{ancho}.2f} {v[1]:>7.0f}'
    razon = (f"{fila['v89'][0] / fila['flash'][0]:.2f}x" if isinstance(fila['flash'], tuple)
             and isinstance(fila['v89'], tuple) else '-')
    print(f"{N:>8} | {celda(fila['flash'])} | {celda(fila['flash_banda'])} | {celda(fila['v89'])} | "
          f"{celda(fila['pytorch'], 10)} | {razon}")

elegidas = _n.configuraciones_elegidas()
if elegidas:
    print('\nAutotuning (la configuracion de cada kernel Flash con el ultimo largo):')
    for k, v in elegidas.items():
        print(f'  {k}: {v}')

if args.json:
    with open(args.json, 'w') as f:
        json.dump({'gpu': torch.cuda.get_device_name(), 'tipo': str(MEDIO), 'd': args.d, 'lote': args.lote,
                   'autotuning': elegidas, 'filas': filas}, f, indent=1)
