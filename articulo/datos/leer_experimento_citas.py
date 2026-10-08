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
"""Convierte lo que imprime experimentos/experimento_cita_v87.py en articulo/datos/experimento_citas.json.

    python experimentos/experimento_cita_v87.py --pasos 6000 --semillas 0 > cita_s0.log
    python experimentos/experimento_cita_v87.py --pasos 6000 --semillas 1 > cita_s1.log
    python articulo/datos/leer_experimento_citas.py cita_s0.log cita_s1.log

Con varios archivos (una semilla en cada uno, para correrlas en paralelo) junta las tablas de escritura como si fuera
una sola corrida: la fraccion citada es el promedio de las semillas y las rachas se juntan todas."""
import json
import os
import re
import sys


def juntar(partes):
    """Junta las lecturas de varias corridas (una semilla cada una) como lo haria una sola corrida."""
    if len(partes) == 1:
        return partes[0]
    out = {'perdida_validacion': {}, 'respuesta_racha': {}, 'escritura': {}, 'semillas': []}
    for p in partes:
        for m, v in p['perdida_validacion'].items():
            out['perdida_validacion'].setdefault(m, {}).update(v)
        out['respuesta_racha'].update(p['respuesta_racha'])
        out['semillas'] += p['semillas']
    for modo in partes[0]['escritura']:
        out['escritura'][modo] = {}
        for nombre in partes[0]['escritura'][modo]:
            fs = [p['escritura'][modo][nombre] for p in partes]
            n = sum(f['rachas'] for f in fs)
            real = nombre == 'texto real'               # el texto real es el mismo en todas las corridas
            out['escritura'][modo][nombre] = fs[0] if real else {
                'citado_pct': round(sum(f['citado_pct'] for f in fs) / len(fs), 2), 'rachas': n,
                'media': round(sum(f['media'] * f['rachas'] for f in fs) / max(n, 1), 2),
                'max': max(f['max'] for f in fs),
                'mayores_de_9_pct': round(sum(f['mayores_de_9_pct'] * f['rachas'] for f in fs) / max(n, 1), 2)}
    out['semillas'].sort()
    return out


def leer(texto):
    perdidas, respuesta, tablas = {}, {}, {}
    for m in re.finditer(r'semilla (\d+) \| (\w+): entrenado en (\d+)s \| perdida de validacion ([\d.]+)', texto):
        perdidas.setdefault(m.group(2), {})[m.group(1)] = float(m.group(4))
    semillas = sorted({int(s) for p in perdidas.values() for s in p})
    for s, m in zip(semillas, re.finditer(r'respuesta de la puerta a la racha \(racha: valor\): (.*)', texto)):
        respuesta[str(s)] = [[float(r), float(u)] for r, u in re.findall(r'([\d.]+): ([+-][\d.]+)', m.group(1))]
    for bloque in re.split(r'\n--- ', texto)[1:]:
        cab = re.match(r'temperatura ([\d.]+), top_k (\d+), memoria_de_lo_ajeno=(\w+)', bloque)
        clave = f'T={cab.group(1)}, top_k={cab.group(2)}, memoria_de_lo_ajeno={cab.group(3)}'
        filas = {}
        for f in re.finditer(r'^(.+?)\s+citado\s+([\d.]+)% \| rachas\s+(\d+) \| media\s+([\d.]+) \| max\s+(\d+) \| '
                             r'> 9:\s+([\d.]+)%', bloque, re.M):
            filas[f.group(1).strip()] = {'citado_pct': float(f.group(2)), 'rachas': int(f.group(3)),
                                         'media': float(f.group(4)), 'max': int(f.group(5)),
                                         'mayores_de_9_pct': float(f.group(6))}
        tablas[clave] = filas
    return {'perdida_validacion': perdidas, 'respuesta_racha': respuesta, 'escritura': tablas, 'semillas': semillas}


if __name__ == '__main__':
    partes = []
    for ruta in sys.argv[1:]:
        with open(ruta) as f:
            partes.append(leer(f.read()))
    datos = juntar(partes)
    datos['comando'] = 'python experimentos/experimento_cita_v87.py --pasos 6000 --semillas S (S = 0 y 1)'
    datos['nota'] = ('Texto sintetico: piezas al azar (V = 64) con citas de largo uniforme 6-12; modelos de 2 capas, d = 64, '
                     'L = 256, 6000 pasos con datos frescos. Escritura: 64 inicios de 128 piezas, 128 piezas nuevas. '
                     'v85 es la capa base sin reloj, Hawkes ni racha; v87 tiene las mismas cuentas que la capa de asrn_v89.')
    destino = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'experimento_citas.json')
    with open(destino, 'w') as f:
        json.dump(datos, f, indent=1, ensure_ascii=False)
    print(f'{destino}: semillas {datos["semillas"]}, {len(datos["escritura"])} modos de escritura')
