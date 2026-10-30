"""Paridad de Flash-ASRN contra la referencia de PyTorch (CapaASRN._acumular, sin Triton) y contra el kernel de v89
(_CasillerosTriton), ida y vuelta, para la capa del nucleo y la capa estable. Correr desde FlashASRN/:

    python paridad.py                      # en GPU (T4: fp32 y fp16)
    TRITON_INTERPRET=1 python paridad.py   # en CPU con el interprete de Triton (lento; tamanos chicos)

Criterios (los de tests/test_nucleo.py): en fp32 sin TF32, salida <= 1e-5 relativo y gradientes <= 1e-4 relativo a
PyTorch; en 16 bits, Flash no mas lejos de fp32 que PyTorch en 16 bits (x1.5 + 1e-2)."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asrn_flash.estable as est          # noqa: E402
import asrn_flash.nucleo as v89           # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
INTERPRETE = os.environ.get('TRITON_INTERPRET') == '1'
disp = 'cpu' if INTERPRETE or not torch.cuda.is_available() else 'cuda'
if disp == 'cuda':
    MEDIO = torch.bfloat16 if torch.cuda.get_device_capability() >= (8, 0) else torch.float16   # T4: fp16
else:
    MEDIO = torch.bfloat16


def _modo(modo):
    """'pytorch': _acumular de PyTorch; 'v89': el kernel _CasillerosTriton; 'flash': Flash-ASRN con la vuelta de
    VUELTA ('unica' o 'banda')."""
    os.environ['ASRN_TRITON_CASILLEROS'] = '0' if modo == 'pytorch' else '1'
    os.environ['ASRN_FLASH'] = '1' if modo == 'flash' else '0'
    os.environ['ASRN_FLASH_VUELTA'] = VUELTA


def gradientes(capa, x, E0, h0, modo, medio=None):
    _modo(modo)
    E, h = E0.clone().requires_grad_(), h0.clone().requires_grad_()
    capa.zero_grad(set_to_none=True)
    with torch.autocast(disp, dtype=medio or torch.float32, enabled=medio is not None):
        y = capa(E, h, x)
    g = torch.randn(y.shape, generator=torch.Generator().manual_seed(1)).to(disp)
    (y.float() * g).sum().backward()
    return y.detach().float(), {'E': E.grad, 'h': h.grad, **{n: p.grad.clone() for n, p in capa.named_parameters()
                                                             if p.grad is not None}}


def _llenado(capa, E):
    """Posiciones (de todas las tablas) con al menos una llave anterior en su casillero: la prueba solo dice algo
    si la busqueda encuentra llaves."""
    with torch.no_grad():
        ids = capa._ids(capa._phi(E))                                   # (B, L, T)
        igual = (ids.unsqueeze(2) == ids.unsqueeze(1)).tril(-1)         # (B, L, L, T) llave antes
        return f'{igual.any(2).float().mean().item():.0%} con llaves'


def caso(clase, d, kw, B, L, medio=False, piezas_grandes=False):
    torch.manual_seed(0)
    capa = clase(d, **kw).to(disp)
    with torch.no_grad():
        for n, p in capa.named_parameters():
            p.add_(torch.randn_like(p) * (0.5 if n in v89._NUEVOS_V87 else 0.05))
    V = 70000 if piezas_grandes else 12          # >= 65535: el sufijo no se empaca (camino de firmas en 32 bits)
    x = torch.randint(0, V, (B, L))
    x[:, L // 2:L // 2 + L // 4] = x[:, :L // 4]
    E0, h0 = torch.randn(V, d)[x], torch.randn(B, L, d)     # E por pieza: piezas iguales caen en el mismo casillero
    x, E0, h0 = x.to(disp), E0.to(disp), h0.to(disp)
    nombre = f'{clase.__name__} d={d} {kw} B={B} L={L}' + (' piezas>=65535' if piezas_grandes else '')
    nombre += f' (casilleros: {_llenado(capa, E0)})'
    if not medio:
        y0, g0 = gradientes(capa, x, E0, h0, 'pytorch')
        y1, g1 = gradientes(capa, x, E0, h0, 'flash')
        ey = ((y0 - y1).abs().max() / y0.abs().max()).item()
        eg = max(((g0[k] - g1[k]).abs().max() / (g0[k].abs().max() + 1e-3)).item() for k in g0)
        assert set(g0) == set(g1), set(g0) ^ set(g1)
        assert ey <= 1e-5 and eg <= 1e-4, (nombre, ey, eg)
        print(f'PASA fp32  {nombre}: salida {ey:.1e}, gradientes {eg:.1e}')
    else:
        _, verdad = gradientes(capa, x, E0, h0, 'pytorch')
        _, ref = gradientes(capa, x, E0, h0, 'pytorch', MEDIO)
        _, fl = gradientes(capa, x, E0, h0, 'flash', MEDIO)
        peor, ruido = 0.0, []
        for k in verdad:
            n = verdad[k].abs().max() + 1e-3
            e_fl = ((fl[k] - verdad[k]).abs().max() / n).item()
            e_ref = ((ref[k] - verdad[k]).abs().max() / n).item()
            if e_ref > 0.25:
                # PyTorch en 16 bits ya esta a mas de 25% de fp32: este gradiente es caotico en 16 bits (medido:
                # afin_palabra.2.weight de la capa estable, hasta 5 veces su maximo) y no sirve para juzgar el kernel
                ruido.append(f'{k} (PyTorch {e_ref:.2f}, Flash {e_fl:.2f})')
                continue
            assert e_fl <= 1.5 * e_ref + 1e-2, (nombre, k, e_fl, e_ref)
            peor = max(peor, e_fl - 1.5 * e_ref)
        print(f'PASA {MEDIO}  {nombre}: margen {peor:.1e}'
              + (f'; no informativos en 16 bits: {", ".join(ruido)}' if ruido else ''))


def flash_igual_que_v89(clase, d, kw, B, L):
    """Flash contra el kernel de v89 en fp32: las mismas cuentas salvo el redondeo de la suma de los puntajes."""
    torch.manual_seed(0)
    capa = clase(d, **kw).to(disp)
    with torch.no_grad():
        for n, p in capa.named_parameters():
            p.add_(torch.randn_like(p) * (0.5 if n in v89._NUEVOS_V87 else 0.05))
    x = torch.randint(0, 12, (B, L))
    E0, h0 = torch.randn(12, d)[x].to(disp), torch.randn(B, L, d).to(disp)
    x = x.to(disp)
    y0, g0 = gradientes(capa, x, E0, h0, 'v89')
    y1, g1 = gradientes(capa, x, E0, h0, 'flash')
    ey = ((y0 - y1).abs().max() / y0.abs().max()).item()
    eg = max(((g0[k] - g1[k]).abs().max() / (g0[k].abs().max() + 1e-3)).item() for k in g0)
    assert ey <= 1e-5 and eg <= 1e-4, (ey, eg)
    print(f'PASA v89   {clase.__name__} L={L}: salida {ey:.1e}, gradientes {eg:.1e}')


def sufijo_empacado_exacto():
    """El largo comun por XOR de campos de 16 bits es el mismo que _largo_seguido sobre las firmas."""
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 3, (2, 300), generator=g).float()
    for K in (1, 2, 3, 4):
        Pf = v89._anteriores(x, K)
        P = v89.empacar_sufijo(Pf)
        a, b = Pf.unsqueeze(2), Pf.unsqueeze(1)                                  # todos los pares
        ref = v89._largo_seguido(a, b).int()
        dif = P.unsqueeze(2) ^ P.unsqueeze(1)
        sigue = torch.ones_like(dif, dtype=torch.bool)
        largo = torch.zeros_like(dif, dtype=torch.int32)
        for c in range(K):
            sigue = sigue & (((dif >> (16 * c)) & 0xFFFF) == 0)
            largo += sigue.int()
        causal = torch.ones(300, 300, dtype=torch.bool).tril(-1)                 # llave antes de la pregunta
        assert torch.equal(largo[:, causal], ref[:, causal]), K
    print('PASA sufijo empacado = _largo_seguido (K = 1..4)')


VUELTA = 'unica'


def correr():
    if INTERPRETE:                       # el interprete es lento: lo justo para cubrir cada camino
        casos = [(32, dict(chunk=16, n_bits=4), 2, 90), (32, dict(chunk=16, n_bits=4), 1, 5),
                 (96, dict(n_bits=14), 1, 100)]
        largos_v89 = []                  # la vuelta de v89 falla en el interprete de Triton 3.9 (no en GPU)
    else:
        casos = [(32, dict(chunk=16, n_bits=4), 2, 90), (32, dict(chunk=16, n_bits=4), 1, 5),
                 (32, dict(chunk=16, n_bits=4), 1, 1), (96, dict(n_bits=14), 2, 150),
                 (48, dict(chunk=32, n_bits=6, confirmar=20, sufijo=6), 2, 200), (128, dict(), 2, 1024)]
        largos_v89 = [150, 1024]
    for clase in (v89.CapaASRN, est.CapaASRNEstable):
        for d, kw, B, L in casos:
            caso(clase, d, kw, B, L)
        caso(clase, 32, dict(chunk=16, n_bits=4), 1, 60, piezas_grandes=True)
        caso(clase, 64, dict(), 2, 160 if not INTERPRETE else 70, medio=True)
        for L in largos_v89:
            flash_igual_que_v89(clase, 96, dict(n_bits=14), 1, L)


if __name__ == '__main__':
    print(f'dispositivo {disp}, 16 bits = {MEDIO}, interprete = {INTERPRETE}')
    sufijo_empacado_exacto()
    for VUELTA in ('unica', 'banda'):
        print(f'--- vuelta {VUELTA} ---')
        correr()
    print('ok')
