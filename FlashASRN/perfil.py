"""En que se va el tiempo de una capa ASRN (ida + vuelta) en la GPU: torch.profiler sobre unos pasos de
CapaASRNEstable con Flash-ASRN. Separa el tiempo de reloj del paso, el tiempo en que la GPU de verdad trabaja (suma
de los kernels) y cuantos kernels se lanzan: si el reloj es mucho mayor que la GPU, el paso esta limitado por la CPU
(lanzamientos, sincronizaciones), no por los kernels. Solo GPU. Correr desde FlashASRN/:

    python perfil.py [--largo 8192] [--d 256] [--filas 30]"""
import argparse
import os
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asrn_flash.estable as est          # noqa: E402

a = argparse.ArgumentParser()
a.add_argument('--largo', type=int, default=8192)
a.add_argument('--d', type=int, default=256)
a.add_argument('--lote', type=int, default=1)
a.add_argument('--pasos', type=int, default=5)
a.add_argument('--filas', type=int, default=30)
args = a.parse_args()
assert torch.cuda.is_available(), 'perfil.py necesita una GPU'
MEDIO = torch.bfloat16 if torch.cuda.get_device_capability() >= (8, 0) else torch.float16

torch.manual_seed(0)
capa = est.CapaASRNEstable(args.d).cuda()
N = args.largo
x = torch.randint(0, 8000, (args.lote, N), device='cuda')
x[:, N // 2:N // 2 + N // 4] = x[:, :N // 4]
E = torch.randn(8000, args.d, device='cuda')[x].requires_grad_()
h = torch.randn(args.lote, N, args.d, device='cuda').requires_grad_()
gy = torch.randn(args.lote, N, args.d, device='cuda')


def paso():
    with torch.autocast('cuda', dtype=MEDIO):
        y = capa(E, h, x)
    y.float().backward(gy)
    E.grad = h.grad = None
    capa.zero_grad(set_to_none=True)


for _ in range(3):
    paso()
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(args.pasos):
    paso()
torch.cuda.synchronize()
reloj = (time.perf_counter() - t) / args.pasos * 1e3

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(args.pasos):
        paso()
    torch.cuda.synchronize()

eventos = prof.key_averages()
gpu_us = sum(e.self_device_time_total for e in eventos if e.device_type.name == 'CUDA') / args.pasos
kernels = sum(e.count for e in eventos if e.device_type.name == 'CUDA') / args.pasos
print(f'{torch.cuda.get_device_name()}  {MEDIO}  N={N}  d={args.d}  lote={args.lote}')
print(f'reloj por paso: {reloj:.2f} ms | GPU trabajando: {gpu_us / 1e3:.2f} ms ({100 * gpu_us / 1e3 / reloj:.0f}%) '
      f'| kernels lanzados por paso: {kernels:.0f}')
if gpu_us / 1e3 < 0.6 * reloj:
    print('-> limitado por la CPU: la GPU espera entre kernels (lanzamientos, sincronizaciones, Python).')
print('\nPor tiempo de GPU (los kernels que mas pesan):')
print(eventos.table(sort_by='self_device_time_total', row_limit=args.filas))
print('\nPor tiempo de CPU (lo que frena los lanzamientos):')
print(eventos.table(sort_by='self_cpu_time_total', row_limit=15))
