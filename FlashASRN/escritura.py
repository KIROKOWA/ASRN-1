"""Pruebas de escritura (asrn_flash.escribir) con Flash-ASRN. Correr desde FlashASRN/:

    python escritura.py                      # en GPU: paridad y velocidad
    TRITON_INTERPRET=1 python escritura.py   # en CPU con el interprete de Triton: solo paridad, tamanos chicos

Al escribir, el inicio (prompt) pasa por la capa entera, es decir, por el kernel de casilleros (Flash, v89 o PyTorch
segun el modo). Cada pieza nueva va por la busqueda O(1) de PyTorch (_atender_cand), que no usa el kernel.

1. Paridad: escribir paso a paso da los mismos logits que procesar el texto entero (la prueba 7 de
   tests/verificar_gpu.py, con chunk = 16 para que el kernel de Triton se use de verdad). Con Flash, v89 y PyTorch,
   en CapaASRN y en CapaASRNEstable, en 32 bits sin TF32. Ademas, los tres modos escriben el mismo texto.
2. Velocidad (solo GPU): tiempo del inicio (prefill) y ms por pieza nueva, para inicios de 1 024 a 32 768 piezas,
   en 32 bits y con autocast de 16 bits."""
import argparse
import contextlib
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asrn_flash                          # noqa: E402
import asrn_flash.nucleo as nucleo         # noqa: E402

a = argparse.ArgumentParser()
a.add_argument('--inicios', default='1024,4096,16384,32768')
a.add_argument('--nuevos', type=int, default=64)
a.add_argument('--d', type=int, default=256)
a.add_argument('--capas', type=int, default=4)
args = a.parse_args()

INTERPRETE = os.environ.get('TRITON_INTERPRET') == '1'
disp = 'cuda' if torch.cuda.is_available() and not INTERPRETE else 'cpu'
MEDIO = None
if disp == 'cuda':
    MEDIO = torch.bfloat16 if torch.cuda.get_device_capability() >= (8, 0) else torch.float16
MODOS = {'flash': ('1', '1'), 'v89': ('1', '0'), 'pytorch': ('0', '0')}     # (ASRN_TRITON_CASILLEROS, ASRN_FLASH)


def _modo(modo):
    os.environ['ASRN_TRITON_CASILLEROS'], os.environ['ASRN_FLASH'] = MODOS[modo]


@contextlib.contextmanager
def _sin_tf32():
    antes = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = antes


def _activar(modelo, semilla=0):
    """Saca de cero los parametros que arrancan sin efecto (como tests/verificar_gpu.py)."""
    g = torch.Generator().manual_seed(semilla)
    with torch.no_grad():
        for c in modelo.largos:
            for n, p in c.named_parameters():
                if n in ('cq.weight', 'w_sufijo', 'w_vistos', 'g_conf.weight') or n in nucleo._NUEVOS_V87:
                    p.add_(torch.randn(p.shape, generator=g).to(p.device) * 0.3)
    return modelo


def _texto_rep(B, L, V, semilla=0):
    g = torch.Generator().manual_seed(semilla)
    x = torch.randint(0, V, (B, L), generator=g)
    x[:, L // 2:L // 2 + L // 4] = x[:, :L // 4]
    return x


def _capas_usan_triton(m):
    c = m.largos[0]
    E = torch.zeros(1, device=disp)
    return nucleo._usar_triton_casilleros(E, c.chunk, c.n_tablas * c.n_bits, c.confirmar)


def paridad():
    L0, nuevos = (40, 24) if INTERPRETE else (120, 80)
    cfg = nucleo.ConfigASRN(V=60, d=64, n_capas=3, chunk=16, n_bits=4)
    for nombre, crear in (('CapaASRN', nucleo.crear_desde_config), ('CapaASRNEstable', asrn_flash.crear_desde_config)):
        m = _activar(crear(cfg, semilla=3), 2).to(disp).eval()
        _modo('flash')
        assert _capas_usan_triton(m), 'la configuracion de la prueba no usa el kernel de Triton'
        x0 = _texto_rep(2, L0, cfg.V)
        textos = {}
        for modo in (('flash', 'v89', 'pytorch') if not INTERPRETE else ('flash', 'pytorch')):
            _modo(modo)
            with _sin_tf32():
                sec, pasos = asrn_flash.escribir(m, x0, n_nuevos=nuevos, memoria_de_lo_ajeno=False, top_k=0,
                                                 conservar_cita=False)
                with torch.no_grad():
                    entero = m(sec[:, :-1].to(disp))[:, L0 - 1:].cpu()
            dif = (entero - pasos.cpu()).abs().amax(-1)
            iguales = (dif < 1e-3).float().mean().item()
            assert iguales >= 0.99, (nombre, modo, f'solo {100 * iguales:.1f}% de los pasos coinciden '
                                                   f'(dif max {dif.max():.1e})')
            textos[modo] = sec.cpu()
            print(f'PASA escribir paso a paso = texto entero  {nombre:15s} {modo:7s}: {100 * iguales:.1f}% de '
                  f'{nuevos} pasos iguales (dif max {dif.max():.1e})')
        for modo, sec in textos.items():
            assert torch.equal(sec, textos['flash']), (nombre, modo, 'escribe otro texto que Flash')
        print(f'PASA {nombre}: {", ".join(textos)} escriben el mismo texto')


def _cronometrar(f):
    torch.cuda.synchronize()
    t = time.perf_counter()
    f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1e3


def velocidad():
    V = 8000
    m = asrn_flash.crear_modelo(V=V, d=args.d, n_capas=args.capas, semilla=0).to(disp).eval()
    print(f'\n{torch.cuda.get_device_name()}  d={args.d}  n_capas={args.capas}  lote 1  ({args.nuevos} piezas nuevas)')
    print(f"{'precision':>9} {'inicio':>7} | " + ' | '.join(f"{m_:>7} prefill  ms/pieza" for m_ in MODOS))
    for precision in ('fp32', str(MEDIO).split('.')[-1]):
        ctx = (torch.autocast('cuda', dtype=MEDIO) if precision != 'fp32' else contextlib.nullcontext())
        for L0 in [int(n) for n in args.inicios.split(',')]:
            x0 = _texto_rep(1, L0, V).to(disp)
            celdas = []
            for modo in MODOS:
                _modo(modo)
                try:
                    with ctx:
                        def escribir(n):
                            return asrn_flash.escribir(m, x0, n_nuevos=n, top_k=0, devolver_logits=False)
                        escribir(2)                                   # calentar (y compilar los kernels)
                        pre = min(_cronometrar(lambda: escribir(1)) for _ in range(3))
                        total = min(_cronometrar(lambda: escribir(1 + args.nuevos)) for _ in range(2))
                    celdas.append(f'{pre:>15.1f} {(total - pre) / args.nuevos:>9.2f}')
                except torch.OutOfMemoryError:
                    celdas.append(f"{'OOM':>15} {'':>9}")
                torch.cuda.empty_cache()
            print(f'{precision:>9} {L0:>7} | ' + ' | '.join(celdas))


if __name__ == '__main__':
    print(f'dispositivo {disp}, interprete = {INTERPRETE}')
    paridad()
    if disp == 'cuda':
        velocidad()
    print('ok')
