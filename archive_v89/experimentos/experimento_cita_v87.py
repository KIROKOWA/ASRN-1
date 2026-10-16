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
"""Experimento sintetico de "riesgo de cita": v85 contra v87. Correr con: python experimentos/experimento_cita_v87.py [--pasos N]

Texto: piezas al azar (imposibles de predecir) con citas: de vez en cuando se copia un trozo anterior de largo uniforme
entre 6 y 12. Asi las citas terminan siempre: en el texto real una racha de grupos de 4 piezas ya vistos dura a lo sumo
~9. En v85 la puerta solo ve 'vistos' en {0, 1} y sufijos <= 4: una cita de 5 piezas y una de 50 son el mismo estado, y
no puede saber cuando termina. v87 ve la intensidad de Hawkes y la racha.

Se entrena v85 y v87 con la misma semilla y los mismos lotes, se les da el inicio de textos de validacion y se compara
lo que escriben con la continuacion real: fraccion de piezas citadas y largo de las rachas de cita.

Datos: por defecto, texto fresco suficiente para que ningun lote se repita (pasos x lote x largo piezas). Con
--piezas 400000 (el montaje original) cada pieza se ve ~30 veces en 3000 pasos: el modelo memoriza piezas al azar,
la perdida de validacion empeora y copia de menos (citaba la mitad que el texto real a T=1)."""
import argparse
import time

import torch

import os
import sys

_AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_AQUI), 'versiones_anteriores'))  # v87 y v85 (base), en archive_v89/
import asrn_v85 as v85
import asrn_v87 as v87


def texto_con_citas(n_piezas, V, semilla, largo_min=6, largo_max=12, p_cita=0.04):
    """Piezas al azar en [1, V) y, con probabilidad p_cita por posicion, una cita de un trozo anterior."""
    g = torch.Generator().manual_seed(semilla)
    x = torch.randint(1, V, (n_piezas,), generator=g)
    tiradas = torch.rand(n_piezas, generator=g)
    t = 64
    while t < n_piezas:
        if tiradas[t] < p_cita:
            largo = int(torch.randint(largo_min, largo_max + 1, (1,), generator=g))
            desde = int(torch.randint(max(0, t - 200), t - largo, (1,), generator=g))
            fin = min(n_piezas, t + largo)
            x[t:fin] = x[desde:desde + fin - t].clone()
            t = fin + 1                                     # despues de una cita, al menos una pieza nueva
        else:
            t += 1
    return x


def rachas_de_cita(sec, desde, n=4):
    """Para cada fila: las posiciones >= desde cuyo grupo de n piezas ya salio antes, agrupadas en rachas seguidas."""
    citadas, rachas = 0, []
    for fila in sec.tolist():
        vistos, racha = set(), 0
        for t in range(len(fila)):
            clave = tuple(fila[t - n + 1:t + 1]) if t >= n - 1 else None
            ya = clave is not None and clave in vistos
            if clave is not None:
                vistos.add(clave)
            if t < desde:
                continue
            if ya:
                citadas += 1
                racha += 1
            elif racha:
                rachas.append(racha)
                racha = 0
        if racha:
            rachas.append(racha)
    total = sec.shape[0] * (sec.shape[1] - desde)
    return citadas / total, rachas


def fila(nombre, fracs, rachas):
    r = torch.tensor(rachas or [0], dtype=torch.float)
    largas = sum(1 for x in rachas if x > 9) / max(1, len(rachas))
    return (f"{nombre:28s} citado {100 * sum(fracs) / len(fracs):5.1f}% | rachas {len(rachas):4d} | "
            f"media {r.mean():5.2f} | max {int(r.max()):4d} | > 9: {100 * largas:5.1f}%")


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--pasos', type=int, default=3000)
    a.add_argument('--largo', type=int, default=256)
    a.add_argument('--d', type=int, default=64)
    a.add_argument('--semillas', type=int, nargs='+', default=[0, 1])
    a.add_argument('--piezas', type=int, default=0, help='piezas de entrenamiento (0: las que pidan los pasos, sin repetir)')
    o = a.parse_args()
    V, L = 64, o.largo
    datos = texto_con_citas(o.piezas or o.pasos * 16 * (L + 1) + L, V, semilla=1)
    val = texto_con_citas(64 * L, V, semilla=2)
    docs, L0 = val.view(64, L), L // 2
    modos = [(t, k, ajeno) for t, k in ((1.0, 0), (0.8, 40)) for ajeno in (True, False)]
    variantes = [('v85 (escala_vistos=1.0)', v85, dict(escala_vistos=1.0)),
                 ('v85 (escala_vistos=0.5)', v85, dict(escala_vistos=0.5)),
                 ('v87 (conservar_cita=False)', v87, dict(conservar_cita=False)), ('v87', v87, {})]
    acumulado = {(m, n): ([], []) for m in modos for n, _, _ in variantes}

    for semilla in o.semillas:
        modelos = {}
        for nombre, modulo in (('v85', v85), ('v87', v87)):
            m = modulo.crear_modelo(V, d=o.d, n_capas=2, semilla=semilla, chunk=16)
            t0 = time.time()
            modulo.entrenar(m, datos, largo=L, lote=16, pasos=o.pasos, lr=3e-3, semilla=semilla,
                            registrar_cada=o.pasos, registro=lambda *_: None)
            ev = modulo.evaluar(m, val, largo=L, lote=16)
            print(f"semilla {semilla} | {nombre}: entrenado en {time.time() - t0:.0f}s | "
                  f"perdida de validacion {ev['perdida']:.4f}", flush=True)
            modelos[modulo] = m
        c = modelos[v87].largos[0]
        nodos = torch.expm1(torch.arange(c.u_racha.shape[0]) * c.racha_paso)
        print("   v87, respuesta de la puerta a la racha (racha: valor): "
              + "  ".join(f"{r:.0f}: {u:+.2f}" for r, u in zip(nodos.tolist(), c.u_racha.tolist())), flush=True)
        for modo in modos:
            temperatura, top_k, ajeno = modo
            for nombre, modulo, kw in variantes:
                sec, _ = modulo.escribir(modelos[modulo], docs[:, :L0], n_nuevos=L - L0, temperatura=temperatura,
                                         top_k=top_k, semilla=semilla, memoria_de_lo_ajeno=ajeno,
                                         devolver_logits=False, **kw)
                frac, rachas = rachas_de_cita(sec, L0)
                acumulado[modo, nombre][0].append(frac)
                acumulado[modo, nombre][1].extend(rachas)

    frac_real, rachas_real = rachas_de_cita(docs, L0)
    for modo in modos:
        temperatura, top_k, ajeno = modo
        print(f"\n--- temperatura {temperatura}, top_k {top_k}, memoria_de_lo_ajeno={ajeno} | semillas {o.semillas}: "
              f"{L - L0} piezas despues de {L0} de inicio ---")
        print(fila('texto real', [frac_real], rachas_real))
        for nombre, _, _ in variantes:
            print(fila(nombre, *acumulado[modo, nombre]))


if __name__ == '__main__':
    main()
