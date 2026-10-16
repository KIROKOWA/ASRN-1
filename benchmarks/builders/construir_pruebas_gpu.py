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
"""Arma benchmarks/pruebas_gpu_a100.ipynb (sin salidas). Cada celda es un texto; asi se puede revisar y ejecutar
aparte. Correr desde la raiz del repositorio:
    python benchmarks/builders/construir_pruebas_gpu.py benchmarks/pruebas_gpu_a100.ipynb
(sin argumento escribe ese mismo archivo). history/experiments/builders/construir_medir_velocidad.py toma de aqui las
celdas de preparacion: si cambian sus primeras lineas, revisar ese programa."""
import os
import sys

import nbformat

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # benchmarks/builders -> raiz
SALIDA_POR_OMISION = os.path.join(RAIZ, 'benchmarks', 'pruebas_gpu_a100.ipynb')

CELDAS = []


def md(texto):
    CELDAS.append(('md', texto.strip('\n')))


def code(texto):
    CELDAS.append(('code', texto.strip('\n')))


# ------------------------------------------------------------------------------------------------------------------
md(r'''
# ASRN 1.0 en GPU: verificación y comparación con un Transformer

Este cuaderno comprueba en una GPU real (pensado para una **A100 de Google Colab**) que ASRN calcula bien, y mide
cómo se compara con un Transformer estándar y, con `PROBAR_LINEALES`, con **Mamba-2** y **RWKV-7**: dos modelos que,
como ASRN, cuestan lo mismo por pieza sin importar el largo del texto (`benchmarks/rivales_lineales.py`, con los
kernels Triton de flash-linear-attention). ASRN usa la receta recomendada: una capa ASRN cada dos bloques
(`largo_cada=2`). Todo se calcula aquí mismo; nada viene de antes.

| Sección | Qué responde | Tiempo en A100 |
|---|---|---|
| 1. Preparación | Descarga el código e instala lo necesario | 2 min |
| 2. Pruebas automáticas | ¿Pasan las 55 pruebas del núcleo (`tests/test_nucleo.py`) en esta máquina? | 3 min |
| 3. Verificación en GPU | ¿La GPU da lo mismo que la CPU? ¿bf16, checkpoint, FSDP y `torch.compile` funcionan? | 6 min |
| 4. Una capa, textos cada vez más largos | ¿Cómo crecen la memoria y el tiempo de ASRN frente a la atención? | 5 min |
| 5. Entrenar un modelo de 50 millones | ¿Cuántas piezas por segundo entrena y cuánta memoria usa, frente a un Transformer del mismo tamaño? | 5 min |
| 6. Copiar desde lejos | ¿Aprende a copiar un texto de 512 piezas atrás? ¿Y en textos 16 veces más largos que los de entrenamiento? | 15–25 min |
| 7. Texto real (WikiText-103) | Con los mismos datos y el mismo presupuesto, ¿qué perplejidad alcanza frente a un Transformer? | 50–70 min |
| 8. Resumen | Tablas, gráficas y un archivo para descargar | — |

**Modo `BLOQUES = True`** (unos 40 minutos): en vez de comparar contra otros modelos, compara variantes del bloque
local de ASRN con los mismos parámetros (la receta y la memoria con olvido con tope de 1 024, 128 y 32 piezas; ver
`BloqueLocal` en `asrn/nucleo.py`): velocidad, copia (una semilla) y WikiText (una semilla, tasa 3e-3).

En total, unas dos horas y media en una A100: `PROBAR_LINEALES` agrega dos modelos a cada sección (sin ellos, una
hora y media).

**Cómo correrlo**

1. **Entorno de ejecución → Cambiar tipo de entorno de ejecución → A100 GPU** (necesita Colab Pro o unidades de
   cómputo). También funciona con otras GPUs, más lento.
2. **Entorno de ejecución → Ejecutar todas**.
3. Si el repositorio todavía es privado, la sección 1 pide subir su ZIP: en GitHub, botón verde **Code → Download
   ZIP**, y aquí elige ese archivo.
4. Al terminar se descarga `resultados_gpu.zip`. Guarda también este cuaderno con sus resultados:
   **Archivo → Descargar → Descargar .ipynb**.

Si una sección falla, el cuaderno sigue con las demás y el error queda anotado en el resumen.

**Sobre la comparación.** El Transformer de referencia es un GPT estándar (pre-norma, RoPE y la atención de
PyTorch, que en una A100 usa FlashAttention). Los dos modelos tienen casi los mismos parámetros, ven los mismos lotes
y usan el mismo optimizador (AdamW, calentamiento y coseno). Cuando se entrena, cada modelo se prueba con dos tasas de
aprendizaje (1e-3 y 3e-3), la mejor de cada uno se repite con **3 semillas** (puntos de partida al azar distintos) y se
informa el promedio y cuánto varía. Se muestran todas las corridas. Los resultados se publican tal como salgan.
''')

code(r'''
# Configuración. Para la corrida completa en A100 no hace falta cambiar nada.
RAPIDO = False            # True: versión corta (unos 40 minutos) para comprobar que todo funciona
HACER_TEXTO_REAL = True   # sección 7: descarga WikiText-103 y entrena dos modelos (la parte más larga)
SEMILLAS = 3              # secciones 6 y 7: cuántas semillas (puntos de partida al azar) para la mejor tasa
PROBAR_LINEALES = True    # secciones 3 a 7: también Mamba-2 y RWKV-7, los otros modelos de costo lineal
BLOQUES = False           # True: solo compara variantes del bloque local de ASRN (unos 40 minutos; ver sección 5)
REPO = 'https://github.com/KIROKOWA/ASRN-1.git'
RAMA = 'main'
''')

md(r'''
## 1. Preparación
''')

code(r'''
import subprocess
try:
    print(subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=True).stdout)
except (OSError, subprocess.CalledProcessError):
    print('No hay GPU. En Colab: Entorno de ejecución → Cambiar tipo de entorno de ejecución → A100 GPU.\n'
          'Sin GPU, el cuaderno corre en modo mínimo: solo revisa que todo funcione; sus números no sirven.')
''')

code(r'''
# Descarga el código de ASRN: desde GitHub si el repositorio es público; si es privado, desde el ZIP que subas.
import glob, hashlib, os, shutil, subprocess, sys, zipfile

# Si la celda de configuración no se corrió (o es de una versión anterior del cuaderno), valores por omisión
for _nombre, _valor in dict(RAPIDO=False, HACER_TEXTO_REAL=True, SEMILLAS=3, PROBAR_LINEALES=True, BLOQUES=False,
                            REPO='https://github.com/KIROKOWA/ASRN-1.git', RAMA='main').items():
    if _nombre not in globals():
        globals()[_nombre] = _valor
        print(f'(configuración: {_nombre} = {_valor!r}, el valor por omisión)')

EN_COLAB = 'google.colab' in sys.modules
CARPETA = '/content/asrn' if EN_COLAB else os.path.abspath('asrn_codigo')

def _tiene_codigo(carpeta):     # con la organizacion actual (tests/, benchmarks/): una copia anterior se reemplaza
    return all(os.path.exists(os.path.join(carpeta, *p)) for p in (('asrn', 'nucleo.py'), ('tests',), ('benchmarks',)))

if not _tiene_codigo(CARPETA):
    shutil.rmtree(CARPETA, ignore_errors=True)
    if os.environ.get('ASRN_DIR'):                       # para revisar el cuaderno fuera de Colab
        shutil.copytree(os.environ['ASRN_DIR'], CARPETA, ignore=shutil.ignore_patterns('.git', '__pycache__'))
    else:
        r = subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', RAMA, REPO, CARPETA], capture_output=True,
                           text=True, env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'})
        if r.returncode != 0:
            if not EN_COLAB:
                raise RuntimeError(f'No se pudo descargar {REPO}: {r.stderr.strip()}')
            print('El repositorio es privado. Sube su ZIP (en GitHub: botón verde Code → Download ZIP).')
            from google.colab import files
            subido = files.upload()
            if not subido:
                raise RuntimeError('No se subió ningún archivo')
            shutil.rmtree('/content/zip_asrn', ignore_errors=True)
            with zipfile.ZipFile(next(iter(subido))) as z:
                z.extractall('/content/zip_asrn')
            raices = sorted(glob.glob('/content/zip_asrn/**/asrn/nucleo.py', recursive=True), key=len)
            if not raices:
                raise RuntimeError('Ese ZIP no tiene asrn/nucleo.py: descarga el ZIP del repositorio ASRN-1')
            shutil.copytree(os.path.dirname(os.path.dirname(raices[0])), CARPETA)   # raices[0] = <raiz>/asrn/...py

os.chdir(CARPETA)
sys.path[:0] = [CARPETA, os.path.join(CARPETA, 'benchmarks')]       # el paquete asrn y rivales_lineales
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)
if PROBAR_LINEALES and not BLOQUES:     # kernels Triton de Mamba-2 y RWKV-7 (no cambia la versión de PyTorch)
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'flash-linear-attention'], capture_output=True,
                       text=True)
    print('flash-linear-attention:', 'instalada' if r.returncode == 0 else 'NO se pudo instalar: ' + r.stderr[-500:])

if os.path.isdir('.git'):
    VERSION_CODIGO = 'commit ' + subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True,
                                                text=True).stdout.strip()
else:
    with open(os.path.join('asrn', 'nucleo.py'), 'rb') as f:
        VERSION_CODIGO = 'asrn/nucleo.py sha256 ' + hashlib.sha256(f.read()).hexdigest()[:12]
print('Código listo en', CARPETA, '|', VERSION_CODIGO)
''')

code(r'''
# Herramientas comunes: GPU, precisión, carpeta de resultados y el registro de cada sección.
import datetime, gc, json, math, platform, statistics, time, traceback
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import asrn.nucleo as asrn
import rivales_lineales as rivales
RIVALES = {'Mamba-2': 'mamba2', 'RWKV-7': 'rwkv7'} if PROBAR_LINEALES and not BLOQUES else {}
# BLOQUES: variantes del bloque local de ASRN, cada una con los mismos parámetros que la receta (cambia el ancho de la
# capa densa): ConfigASRN.con_mismos_parametros
# (la primera medición, history/results/bloques_1/, comparó también 'canal' y la capa densa con puerta: no ayudaron)
VARIANTES_BLOQUE = {'ASRN': {}, 'ASRN memoria 1024': dict(mezcla='memoria', memoria_max=1024),
                    'ASRN memoria 128': dict(mezcla='memoria', memoria_max=128),
                    'ASRN memoria 32': dict(mezcla='memoria', memoria_max=32)}

def variantes_bloque(cfg, semilla_fija=None):
    """{nombre: constructor} de las variantes del bloque con el presupuesto de cfg. Con semilla_fija, el
    constructor no recibe semilla; si no, recibe la semilla."""
    def hacer(c):
        if semilla_fija is not None:
            return lambda: asrn.crear_desde_config(c, semilla=semilla_fija)
        return lambda s: asrn.crear_desde_config(c, semilla=s)
    return {n: hacer(cfg.con_mismos_parametros(**kw) if kw else cfg) for n, kw in VARIANTES_BLOQUE.items()}

GPU = torch.cuda.is_available()
DISP = torch.device('cuda' if GPU else 'cpu')
MINIMO = not GPU            # sin GPU: tamaños mínimos, solo para revisar que el cuaderno corre
if GPU:
    try:
        BF16 = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        BF16 = torch.cuda.is_bf16_supported()
    TIPO16 = torch.bfloat16 if BF16 else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
else:
    TIPO16 = None
PRECISION = {torch.bfloat16: 'bf16', torch.float16: 'fp16', None: 'fp32'}[TIPO16]

def autocast():
    """Cuentas en 16 bits con los pesos en 32 (lo que usa entrenar() en GPU)."""
    return torch.autocast(device_type=DISP.type, dtype=TIPO16 or torch.bfloat16, enabled=TIPO16 is not None)

SALIDA = os.path.join(os.path.dirname(CARPETA), 'resultados_gpu')
os.makedirs(SALIDA, exist_ok=True)
RESULTADOS = {'entorno': {
    'fecha': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
    'gpu': torch.cuda.get_device_name(0) if GPU else 'sin GPU',
    'memoria_gpu_gb': round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if GPU else 0,
    'torch': torch.__version__, 'cuda': torch.version.cuda, 'python': platform.python_version(),
    'codigo': VERSION_CODIGO, 'precision': PRECISION, 'rapido': RAPIDO, 'minimo': MINIMO, 'bloques': BLOQUES}}
ESTADO = []                 # (sección, resultado, detalle)

class Saltada(Exception):
    """La sección no se corre (por configuración o porque falta algo externo)."""

def guardar_resultados():
    with open(os.path.join(SALIDA, 'resultados.json'), 'w') as f:
        json.dump(RESULTADOS, f, indent=1, ensure_ascii=False, default=float)

def limpiar():
    gc.collect()
    if GPU:
        torch.cuda.empty_cache()

def correr_seccion(nombre, funcion):
    """Corre una sección sin detener el cuaderno si algo falla: el error queda anotado en el resumen."""
    t = time.time()
    try:
        ESTADO.append((nombre, 'LISTA', funcion() or ''))
    except Saltada as e:
        ESTADO.append((nombre, 'SALTADA', str(e)))
        print('Sección saltada:', e)
    except Exception as e:
        traceback.print_exc()
        ESTADO.append((nombre, 'FALLA', f'{type(e).__name__}: {e}'))
    finally:
        guardar_resultados()
        limpiar()
        print(f'\n[{nombre}: {time.time() - t:.0f} s]')

def sin_memoria(e):
    return isinstance(e, torch.OutOfMemoryError) or 'out of memory' in str(e).lower()

def intentar(nombre, funcion, fallas):
    """Corre funcion(). Si es un rival (Mamba-2, RWKV-7) y falla, anota el error en `fallas` y sigue: un problema
    con una librería externa no detiene la sección. Los errores de ASRN o del Transformer sí la detienen."""
    if nombre not in RIVALES:
        return funcion()
    try:
        return funcion()
    except Exception as e:
        fallas[nombre] = f'{type(e).__name__}: {e}'[:500]
        print(f'{nombre} falló y se deja fuera de esta sección: {fallas[nombre]}')
        limpiar()

for k, v in RESULTADOS['entorno'].items():
    print(f'{k:>15}: {v}')
''')

md(r'''
### El Transformer de referencia y las herramientas de medición

El Transformer es un GPT estándar: pre-norma, atención causal con RoPE (la forma más común hoy de dar posición) y
`F.scaled_dot_product_attention`, que en una A100 con bf16 usa **FlashAttention**: memoria proporcional al largo y
tiempo proporcional al cuadrado del largo. Para mostrar el costo de la atención clásica, la sección 4 incluye también la
atención **ingenua**, que arma la matriz completa de N×N puntajes.
''')

code(r'''
def _rope_tablas(L, dh, disp, base=10000.0):
    inv = 1.0 / base ** (torch.arange(0, dh, 2, device=disp, dtype=torch.float32) / dh)
    ang = torch.outer(torch.arange(L, device=disp, dtype=torch.float32), inv)
    return ang.cos()[None, None], ang.sin()[None, None]                 # (1, 1, L, dh/2)

def _rope(x, cos, sin):
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2).type_as(x)

class Atencion(nn.Module):
    """Atención causal multi-cabeza. ingenua=False: F.scaled_dot_product_attention (FlashAttention en A100), memoria
    O(N) y tiempo O(N²). ingenua=True: arma la matriz N×N, memoria O(N²)."""
    def __init__(self, d, cabezas, rope=True, ingenua=False):
        super().__init__()
        if d % cabezas or (rope and (d // cabezas) % 2):
            raise ValueError(f'd={d} con {cabezas} cabezas: cada cabeza necesita un ancho entero y par')
        self.cabezas, self.rope, self.ingenua = cabezas, rope, ingenua
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proy = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, L, d = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.cabezas, d // self.cabezas).permute(2, 0, 3, 1, 4)
        if self.rope:
            cos, sin = _rope_tablas(L, d // self.cabezas, x.device)
            q, k = _rope(q, cos, sin), _rope(k, cos, sin)
        if self.ingenua:
            s = (q @ k.transpose(-1, -2)) * (d // self.cabezas) ** -0.5
            s = s.masked_fill(torch.ones(L, L, dtype=torch.bool, device=x.device).triu(1), float('-inf'))
            y = s.softmax(-1).to(v.dtype) @ v
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proy(y.transpose(1, 2).reshape(B, L, d))

class CapaAtencion(nn.Module):
    """Una capa de atención sola (norma + atención + residual), para comparar contra una CapaASRN sola."""
    def __init__(self, d, cabezas, ingenua=False):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.at = Atencion(d, cabezas, rope=False, ingenua=ingenua)

    def forward(self, h):
        return h + self.at(self.ln(h))

class CapaRival(nn.Module):
    """Una capa de mezcla de Mamba-2 o RWKV-7 sola (norma + mezcla + residual), como CapaAtencion."""
    def __init__(self, tipo, d):
        super().__init__()
        self.tipo, self.ln = tipo, nn.LayerNorm(d)
        self.mezcla = rivales.Mamba2(d) if tipo == 'mamba2' else rivales.MezclaTiempoRWKV7(d, 0, 1)

    def forward(self, h):
        x = self.ln(h)
        return h + (self.mezcla(x) if self.tipo == 'mamba2' else self.mezcla(x, None)[0])

class BloqueTransformer(nn.Module):
    def __init__(self, d, cabezas):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.at = Atencion(d, cabezas)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, h):
        h = h + self.at(self.ln1(h))
        return h + self.ff(self.ln2(h))

class Transformer(nn.Module):
    """GPT de referencia: vocabulario atado a la salida, RoPE, pre-norma, inicialización de GPT-2."""
    def __init__(self, V, d, n_capas, cabezas):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.bloques = nn.ModuleList([BloqueTransformer(d, cabezas) for _ in range(n_capas)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.emb.weight
        for n, p in self.named_parameters():
            if p.dim() >= 2:
                residual = n.endswith(('proy.weight', 'ff.2.weight'))
                nn.init.normal_(p, std=0.02 / (2 * n_capas) ** 0.5 if residual else 0.02)
            elif n.endswith('bias'):
                nn.init.zeros_(p)

    def forward(self, x):
        h = self.emb(x)
        for b in self.bloques:
            h = b(h)
        return self.head(self.ln_f(h))

    def num_parametros(self):
        return sum(p.numel() for p in self.parameters())

def transformer_parecido(parametros, V, d, cabezas, semilla=0):
    """El Transformer de ancho d con el número de capas que más se acerca a `parametros`."""
    with torch.device('meta'):
        por_capa = sum(p.numel() for p in BloqueTransformer(d, cabezas).parameters())
    n = max(1, round((parametros - V * d - 2 * d) / por_capa))
    torch.manual_seed(semilla)
    return Transformer(V, d, n, cabezas)

def solo_local(V, d, n_capas, semilla=0):
    """El mismo modelo ASRN sin sus capas ASRN: solo los bloques locales, que ven las últimas 4 piezas."""
    m = asrn.crear_modelo(V, d=d, n_capas=n_capas, semilla=semilla)
    m.largos, m.pos_largo = nn.ModuleList(), []
    return m

def texto_con_repeticiones(B, L, V, semilla=0):
    """Piezas al azar con un trozo que se repite más adelante (como un texto que cita algo anterior)."""
    g = torch.Generator().manual_seed(semilla)
    x = torch.randint(0, V, (B, L), generator=g)
    x[:, L // 2:L // 2 + L // 4] = x[:, :L // 4]
    return x

def medir(paso, repeticiones=3, calentamiento=1):
    """Tiempo (mediana, en segundos) y memoria pico de paso(): (s, GB sobre lo ya ocupado, GB en total)."""
    for _ in range(calentamiento):
        paso()
    if GPU:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    tiempos = []
    for _ in range(repeticiones):
        if GPU:
            torch.cuda.synchronize()
        t = time.perf_counter()
        paso()
        if GPU:
            torch.cuda.synchronize()
        tiempos.append(time.perf_counter() - t)
    if not GPU:
        return statistics.median(tiempos), float('nan'), float('nan')
    pico = torch.cuda.max_memory_allocated()
    return statistics.median(tiempos), (pico - base) / 1e9, pico / 1e9

def entrenar_comun(modelo, lote, pasos, lr, evaluar=None, evaluar_cada=None, max_segundos=None, pasos_plan=None):
    """El mismo bucle para todos los modelos: AdamW (decaimiento 0.1 en las matrices), calentamiento y coseno hasta
    lr/10, recorte del gradiente en 1, cuentas en 16 bits con autocast. lote(paso) -> (x, y): el mismo lote para
    todos los modelos. pasos_plan: largo de la curva de la tasa de aprendizaje (por defecto, pasos); sirve para que
    un modelo corra los mismos pasos que otro que se detuvo antes, con la misma curva. Devuelve (historial, pasos
    hechos, piezas por segundo de entrenamiento)."""
    plan = pasos_plan or pasos
    opt = asrn.crear_optimizador(modelo, lr, 0.1, (0.9, 0.95))
    escalador = torch.amp.GradScaler(DISP.type, enabled=TIPO16 == torch.float16)
    calentamiento, registrar = max(1, plan // 50), max(1, plan // 50)
    historial, piezas, fuera = [], 0, 0.0
    modelo.train()
    t0 = time.perf_counter()
    for paso in range(pasos):
        for g in opt.param_groups:
            g['lr'] = asrn.tasa_aprendizaje(paso, lr, plan, calentamiento, lr / 10)
        x, y = lote(paso)
        with autocast():
            logits = modelo(x)
        perdida = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
        escalador.scale(perdida).backward()
        escalador.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        escalador.step(opt)
        escalador.update()
        opt.zero_grad(set_to_none=True)
        piezas += y.numel()
        hecho = paso + 1
        toca_evaluar = evaluar is not None and (hecho % evaluar_cada == 0 or hecho == pasos)
        if hecho % registrar == 0 or hecho == pasos or toca_evaluar:
            fila = {'paso': hecho, 'piezas': piezas, 'perdida': perdida.item()}
            if GPU:
                torch.cuda.synchronize()
            fila['segundos'] = time.perf_counter() - t0 - fuera
            if toca_evaluar:
                te = time.perf_counter()
                modelo.eval()
                fila.update(evaluar(modelo))
                modelo.train()
                fuera += time.perf_counter() - te
            historial.append(fila)
            if max_segundos and fila['segundos'] > max_segundos:
                print(f'   se alcanzó el tiempo máximo en el paso {hecho}')
                break
    if evaluar is not None and set(historial[-1]) <= {'paso', 'piezas', 'perdida', 'segundos'}:
        modelo.eval()
        historial[-1].update(evaluar(modelo))
    modelo.eval()
    return historial, historial[-1]['paso'], historial[-1]['piezas'] / historial[-1]['segundos']

@torch.no_grad()
def perdida_media(modelo, datos, largo, lote=8, max_ventanas=None):
    """Pérdida media (nats por pieza) en ventanas seguidas, sin solaparse, de un tensor 1D de piezas."""
    n = (datos.numel() - 1) // largo
    n = min(n, max_ventanas) if max_ventanas else n
    total, cuenta = 0.0, 0
    for i in range(0, n, lote):
        idx = torch.arange(i, min(n, i + lote)).unsqueeze(1) * largo + torch.arange(largo + 1)
        w = datos[idx.to(datos.device)].to(DISP).long()
        with autocast():
            lg = modelo(w[:, :-1])
        total += F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), w[:, 1:].reshape(-1), reduction='sum').item()
        cuenta += w[:, 1:].numel()
    return total / max(cuenta, 1)

def pendiente(largos, valores, minimo_largo):
    """Exponente de crecimiento: 1 = crece igual que el largo (lineal), 2 = con su cuadrado."""
    pares = [(math.log(L), math.log(v)) for L, v in zip(largos, valores) if L >= minimo_largo and v and v > 0]
    if len(pares) < 2:
        return float('nan')
    mx, my = statistics.mean(p[0] for p in pares), statistics.mean(p[1] for p in pares)
    return sum((x - mx) * (y - my) for x, y in pares) / sum((x - mx) ** 2 for x, _ in pares)

def mejor_por_modelo(corridas, clave):
    """Para cada modelo, la corrida con la mayor `clave` (por ejemplo, la de su mejor tasa de aprendizaje)."""
    mejores = {}
    for c in corridas:
        if c['modelo'] not in mejores or clave(c) > clave(mejores[c['modelo']]):
            mejores[c['modelo']] = c
    return mejores

def media_y_desvio(valores):
    """(promedio, desviación estándar) de los valores que no son None; (None, None) si no hay ninguno."""
    v = [x for x in valores if x is not None]
    if not v:
        return None, None
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)

def pct(media, desvio):
    return 'sin memoria' if media is None else f'{100 * media:.1f}% ± {100 * desvio:.1f}'

def num(media, desvio):
    return 'sin memoria' if media is None else f'{media:.2f} ± {desvio:.2f}'

def curva_semillas(grupo, clave, x='paso'):
    """Promedio, mínimo y máximo de `clave` entre varias corridas (una por semilla), punto por punto."""
    filas = [[f for f in c['historial'] if clave in f] for c in grupo]
    n = min(len(f) for f in filas)
    xs = [filas[0][i][x] for i in range(n)]
    valores = [[f[i][clave] for f in filas] for i in range(n)]
    return xs, [statistics.mean(v) for v in valores], [min(v) for v in valores], [max(v) for v in valores]

def mil(n):
    return f'{n:,.0f}'.replace(',', ' ')

COLORES = {'ASRN': '#0d7465', 'ASRN + checkpoint': '#5fb3a4',
           'Mamba-2': '#2a6fc0', 'RWKV-7': '#c02a8e', 'Transformer': '#c0562a', 'ASRN memoria 1024': '#1e5c2a',
           'ASRN memoria 128': '#3fa34d', 'ASRN memoria 32': '#9ccc65',
           'Transformer (FlashAttention)': '#c0562a', 'Atención (FlashAttention)': '#c0562a',
           'Atención ingenua (matriz N×N)': '#8a8a8a', 'Solo bloques locales': '#8a8a8a'}

print('Herramientas listas')
''')

# ------------------------------------------------------------------------------------------------------------------
md(r'''
## 2. Pruebas automáticas

Las 55 pruebas del núcleo (`tests/test_nucleo.py`, la capa de v89 en `asrn/nucleo.py`): kernels Triton contra
PyTorch, causalidad, escribir paso a paso, guardar y reanudar, FSDP con dos procesos, línea de comandos, etc. Corren
en la CPU de esta máquina, igual que en cualquier computadora: lo que se comprueba aquí es que el entorno de Colab da
el mismo resultado. Las 18 pruebas de la capa estable (`tests/test_estable.py`) no se corren en este cuaderno; las
corre `banco_a100.ipynb`.
''')

code(r'''
import re

def seccion_pruebas():
    r = subprocess.run([sys.executable, 'tests/test_nucleo.py'], capture_output=True, text=True)
    print('\n'.join(l for l in r.stdout.splitlines() if l.strip()))
    if r.returncode != 0 and r.stderr:
        print(r.stderr[-3000:])
    m = re.search(r'(\d+) ok, (\d+) saltadas, (\d+) fallas', r.stdout)
    if not m:
        raise RuntimeError('no se encontró el resumen de las pruebas')
    ok, saltadas, fallas = map(int, m.groups())
    lineas, detalle = r.stdout.splitlines(), []
    for i, l in enumerate(lineas):                        # cada falla con su explicación (las líneas que la siguen)
        if l.startswith('FALLA'):
            fin = next((j for j in range(i + 1, len(lineas)) if lineas[j].startswith(('ok ', 'salta', 'FALLA'))
                        or re.match(r'\d+ ok,', lineas[j])), len(lineas))
            detalle.append('\n'.join(lineas[i:fin])[:3000])
    RESULTADOS['pruebas'] = {'ok': ok, 'saltadas': saltadas, 'fallas': fallas,
                             'saltadas_detalle': [l for l in lineas if l.startswith('salta')],
                             'fallas_detalle': detalle}
    if fallas:
        raise AssertionError(f'{fallas} pruebas fallaron')
    return f'{ok} ok, {saltadas} saltadas, {fallas} fallas'

correr_seccion('2. Pruebas automáticas', seccion_pruebas)
''')

md(r'''
## 3. Verificación en GPU

`tests/verificar_gpu.py` hace siete comprobaciones que solo tienen sentido en una GPU:

1. entrenar un modelo de 30 millones de parámetros en bf16 sin errores numéricos;
2. los tres niveles de *checkpoint* (recalcular en vez de guardar) dan la misma pérdida con menos memoria;
3. FSDP (repartir el modelo) con NCCL, el sistema de comunicación de las GPUs;
4. `torch.compile` da las mismas cuentas;
5. **la GPU da la misma salida y el mismo gradiente que la CPU**;
6. **causalidad**: cambiar las piezas futuras no cambia ninguna salida anterior;
7. **escribir paso a paso** da lo mismo que procesar el texto entero.
''')

code(r'''
def seccion_verificacion():
    archivo = os.path.join(SALIDA, 'verificacion_gpu.json')
    if os.path.exists(archivo):
        os.remove(archivo)
    args = [sys.executable, 'tests/verificar_gpu.py', '--json', archivo] + (['--rapido'] if RAPIDO or MINIMO else [])
    r = subprocess.run(args, capture_output=True, text=True)
    print(r.stdout.split('=== RESUMEN ===')[0][-6000:])
    if not os.path.exists(archivo):
        print(r.stderr[-3000:])
        raise RuntimeError('verificar_gpu.py no terminó')
    with open(archivo) as f:
        filas = json.load(f)
    RESULTADOS['verificacion_gpu'] = filas
    for f in filas:
        print(f"{f['resultado']:7}  {f['prueba']}: {f['detalle']}")
    extra = ''
    if RIVALES:             # los kernels Triton de Mamba-2 y RWKV-7 contra su recurrencia paso a paso
        try:
            rel = rivales.comparar_nucleos()
            RESULTADOS['nucleos_lineales'] = rel
            if rel is None:
                print('Mamba-2 / RWKV-7: sin kernels de flash-linear-attention (sin GPU): se usa la versión lenta')
            else:
                for n, v in rel.items():
                    print(f"{'PASA' if v < 2e-2 else 'OJO':7}  núcleo {n}: kernel Triton = paso a paso "
                          f"(diferencia relativa {v:.1e})")
                extra = '; núcleos Mamba-2/RWKV-7: ' + ', '.join(f'{n} {v:.0e}' for n, v in rel.items())
        except Exception as e:
            RESULTADOS['nucleos_lineales'] = {'error': f'{type(e).__name__}: {e}'[:500]}
            print('No se pudieron comparar los núcleos de Mamba-2 / RWKV-7:', e)
    malas = [f['prueba'] for f in filas if f['resultado'] == 'FALLA']
    if malas:
        raise AssertionError('fallaron: ' + '; '.join(malas))
    pasan = sum(f['resultado'] == 'PASA' for f in filas)
    saltadas = len(filas) - pasan
    return (f'{pasan} de {len(filas)} pasan' + (f', {saltadas} saltada(s) (ver la tabla)' if saltadas else '')
            + extra)

correr_seccion('3. Verificación en GPU', seccion_verificacion)
''')

# ------------------------------------------------------------------------------------------------------------------
md(r'''
## 4. Una capa sola: memoria y tiempo según el largo del texto

Una capa ASRN contra una capa de atención del mismo ancho (d = 512, 8 cabezas), con textos de 1 024 a 262 144 piezas.
Se mide una ida y vuelta completa (lo que cuesta entrenar), en bf16.

- **ASRN**: memoria proporcional al largo, tiempo un poco más que proporcional (ordena por casillero).
- **Atención con FlashAttention**: memoria proporcional al largo, tiempo proporcional al **cuadrado** del largo.
- **Atención ingenua**: memoria y tiempo proporcionales al cuadrado del largo; muestra el límite de la atención clásica.
- Con `PROBAR_LINEALES`, una capa de **Mamba-2** (su mezcla SSD) y una de **RWKV-7** (su mezcla en el tiempo), del
  mismo ancho: las dos con memoria y tiempo proporcionales al largo.

La *pendiente* resume cómo crece cada costo: 1 significa que el doble de texto cuesta el doble; 2, que cuesta el
cuádruple. Si un contendiente se queda sin memoria, se anota y no se prueba con textos más largos.
''')

code(r'''
def seccion_capa():
    if BLOQUES:
        raise Saltada('BLOQUES = True: solo se comparan las variantes del bloque (secciones 5 a 7)')
    largos = [2 ** k for k in range(10, 15 if RAPIDO else 19)] if not MINIMO else [64, 128, 256]
    d, cabezas = (512, 8) if not MINIMO else (32, 4)
    V = 32000 if not MINIMO else 300
    nombres = ['ASRN', 'Atención (FlashAttention)', 'Atención ingenua (matriz N×N)'] + list(RIVALES)
    tabla_emb = torch.randn(V, d, device=DISP) * 0.02
    filas, parar = [], set()
    for L in largos:
        for nombre in nombres:
            if nombre in parar:
                continue
            paso = None
            try:
                torch.manual_seed(0)
                capa = (asrn.CapaASRN(d) if nombre == 'ASRN' else CapaRival(RIVALES[nombre], d) if nombre in RIVALES
                        else CapaAtencion(d, cabezas, ingenua=nombre.startswith('Atención ingenua'))).to(DISP)
                x = texto_con_repeticiones(1, L, V).to(DISP)
                E = tabla_emb[x].requires_grad_()
                h = torch.randn(1, L, d, device=DISP, requires_grad=True)

                def paso():
                    with autocast():
                        y = capa(E, h, x) if nombre == 'ASRN' else capa(h)
                    y.float().square().mean().backward()
                    for t in [E, h, *capa.parameters()]:
                        t.grad = None
                seg, mem, _ = medir(paso)
                filas.append({'contendiente': nombre, 'largo': L, 'segundos': seg, 'memoria_gb': mem})
                print(f'{nombre:32} L={L:>7}: {seg * 1000:9.1f} ms  {mem:7.2f} GB')
                if seg > 20:
                    parar.add(nombre)
            except Exception as e:
                if not sin_memoria(e):
                    if nombre not in RIVALES:
                        raise
                    filas.append({'contendiente': nombre, 'largo': L, 'error': f'{type(e).__name__}: {e}'[:500]})
                    print(f'{nombre:32} L={L:>7}: falló ({type(e).__name__}: {str(e)[:200]})')
                    parar.add(nombre)
                    continue
                filas.append({'contendiente': nombre, 'largo': L, 'sin_memoria': True})
                print(f'{nombre:32} L={L:>7}: sin memoria (no se prueba más largo)')
                parar.add(nombre)
            finally:
                paso = capa = E = h = None
                limpiar()
    RESULTADOS['capa'] = {'d': d, 'cabezas': cabezas, 'filas': filas, 'pendientes': {}}
    minimo = largos[len(largos) // 2] if len(largos) > 2 else largos[0]
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.5))
    for nombre in nombres:
        ok = [f for f in filas if f['contendiente'] == nombre and 'segundos' in f]
        if not ok:
            continue
        Ls = [f['largo'] for f in ok]
        pt = pendiente(Ls, [f['segundos'] for f in ok], minimo)
        pm = pendiente(Ls, [f['memoria_gb'] for f in ok], minimo)
        RESULTADOS['capa']['pendientes'][nombre] = {'tiempo': pt, 'memoria': pm}
        ejes[0].plot(Ls, [f['segundos'] * 1000 for f in ok], 'o-', color=COLORES.get(nombre),
                     label=f'{nombre} (pendiente {pt:.2f})')
        if GPU:
            ejes[1].plot(Ls, [f['memoria_gb'] for f in ok], 'o-', color=COLORES.get(nombre),
                         label=f'{nombre} (pendiente {pm:.2f})')
    for eje, titulo, unidad in ((ejes[0], 'Tiempo de una ida y vuelta', 'milisegundos'),
                                (ejes[1], 'Memoria pico de una ida y vuelta', 'GB')):
        eje.set_xscale('log', base=2)
        eje.set_yscale('log')
        eje.set_xlabel('largo del texto (piezas)')
        eje.set_ylabel(unidad)
        eje.set_title(titulo)
        eje.grid(True, which='both', alpha=0.3)
        if eje.get_legend_handles_labels()[0]:
            eje.legend(fontsize=8)
    fig.suptitle(f'Una capa (d = {d}), {PRECISION}, {RESULTADOS["entorno"]["gpu"]}')
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, 'capa_memoria_tiempo.png'), dpi=150)
    plt.show()
    return f'{len(filas)} mediciones'

correr_seccion('4. Una capa: memoria y tiempo según el largo', seccion_capa)
''')

# ------------------------------------------------------------------------------------------------------------------
md(r'''
## 5. Entrenar un modelo de 50 millones de parámetros: velocidad y memoria

El modelo completo, como se usaría de verdad: ASRN de ~50 millones de parámetros (`para_parametros('50m')`: ancho
576, una capa ASRN cada dos bloques) contra un Transformer del mismo ancho con un número de capas que da casi los
mismos parámetros. Cada paso procesa 32 768 piezas: 32 textos de 1 024, 8 de 4 096, 2 de 16 384 o 1 de 32 768. Se
mide un paso completo (ida, vuelta y optimizador). *ASRN + checkpoint* recalcula en la vuelta en lugar de guardar:
menos memoria, algo más de tiempo. Con `PROBAR_LINEALES`, **Mamba-2** y **RWKV-7** del mismo ancho, con el número de
bloques que da casi los mismos parámetros.
''')

code(r'''
def seccion_modelo():
    piezas_paso = 32768 if not MINIMO else 512
    largos = ([1024, 4096] if RAPIDO else [1024, 4096, 16384, 32768]) if not MINIMO else [64, 128]
    V = 32768 if not MINIMO else 500
    cfg = asrn.ConfigASRN.para_parametros('50m', V=V) if not MINIMO else asrn.ConfigASRN(V=V, d=32, n_capas=3)
    cabezas = 9 if not MINIMO else 4
    constructores = {
        'ASRN': lambda: asrn.crear_desde_config(cfg, semilla=0),
        'ASRN + checkpoint': lambda: asrn.crear_desde_config(cfg.con(checkpoint='todo'), semilla=0),
        'Transformer (FlashAttention)': lambda: transformer_parecido(cfg.contar_parametros(), V, cfg.d, cabezas)}
    for nombre, tipo in RIVALES.items():                  # Mamba-2 y RWKV-7 del mismo ancho y casi los mismos parámetros
        constructores[nombre] = lambda tipo=tipo: rivales.rival_parecido(tipo, cfg.contar_parametros(), V, cfg.d)
    if BLOQUES:                                           # solo las variantes del bloque local
        constructores = variantes_bloque(cfg, semilla_fija=0)
    parametros, filas = {}, []
    for nombre, crear in constructores.items():
        parar = False
        for L in largos:
            if parar:
                break
            lote = piezas_paso // L
            m = opt = paso = None
            try:
                m = crear().to(DISP).train()
                parametros[nombre] = m.num_parametros()
                opt = asrn.crear_optimizador(m, 3e-4)
                x = texto_con_repeticiones(lote, L + 1, V).to(DISP)

                def paso():
                    with autocast():
                        lg = m(x[:, :-1])
                    F.cross_entropy(lg.float().reshape(-1, V), x[:, 1:].reshape(-1)).backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                seg, _, total = medir(paso, repeticiones=3, calentamiento=2)
                filas.append({'modelo': nombre, 'largo': L, 'lote': lote, 'segundos_paso': seg,
                              'piezas_por_s': piezas_paso / seg, 'memoria_total_gb': total})
                print(f'{nombre:30} L={L:>6} x{lote:<3}: {piezas_paso / seg:12,.0f} piezas/s  {total:6.1f} GB')
            except Exception as e:
                if not sin_memoria(e):
                    if nombre not in RIVALES:
                        raise
                    filas.append({'modelo': nombre, 'largo': L, 'lote': lote, 'error': f'{type(e).__name__}: {e}'[:500]})
                    print(f'{nombre:30} L={L:>6} x{lote:<3}: falló ({type(e).__name__}: {str(e)[:200]})')
                    parar = True
                    continue
                filas.append({'modelo': nombre, 'largo': L, 'lote': lote, 'sin_memoria': True})
                print(f'{nombre:30} L={L:>6} x{lote:<3}: sin memoria')
                parar = True
            finally:
                m = opt = paso = None
                limpiar()
    RESULTADOS['modelo'] = {'parametros': parametros, 'piezas_por_paso': piezas_paso, 'filas': filas,
                            'asrn': {'d': cfg.d, 'n_capas': cfg.n_capas}}
    for nombre, n in parametros.items():
        print(f'{nombre}: {mil(n)} parámetros')
    fig, ejes = plt.subplots(1, 2, figsize=(12, 4.5))
    for nombre in constructores:
        ok = [f for f in filas if f['modelo'] == nombre and 'piezas_por_s' in f]
        if ok:
            ejes[0].plot([f['largo'] for f in ok], [f['piezas_por_s'] for f in ok], 'o-', color=COLORES.get(nombre),
                         label=nombre)
            if GPU:
                ejes[1].plot([f['largo'] for f in ok], [f['memoria_total_gb'] for f in ok], 'o-',
                             color=COLORES.get(nombre), label=nombre)
    for eje, titulo in ((ejes[0], 'Piezas por segundo al entrenar (más es mejor)'),
                        (ejes[1], 'Memoria total de la GPU (GB)')):
        eje.set_xscale('log', base=2)
        eje.set_xlabel('largo de cada texto (piezas)')
        eje.set_title(titulo)
        eje.grid(True, alpha=0.3)
        if eje.get_legend_handles_labels()[0]:
            eje.legend(fontsize=8)
    fig.suptitle(f'Modelos de ~{parametros.get("ASRN", 0) / 1e6:.0f} millones de parámetros, {PRECISION}')
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, 'modelo_velocidad_memoria.png'), dpi=150)
    plt.show()
    return f'{len(filas)} mediciones'

correr_seccion('5. Modelo de 50 millones: velocidad y memoria', seccion_modelo)
''')

# ------------------------------------------------------------------------------------------------------------------
md(r'''
## 6. Copiar desde lejos (la tarea para la que se diseñó ASRN)

Cada texto tiene 1 024 piezas: la primera mitad es al azar (imposible de predecir) y la segunda repite la primera.
La segunda mitad solo se puede acertar **copiando desde 512 piezas atrás**. Tres modelos de unos 3 millones de
parámetros, con los mismos lotes y el mismo optimizador:

- **ASRN** (4 bloques, una capa ASRN cada dos);
- **Transformer** (con RoPE y FlashAttention);
- **solo bloques locales**: el modelo ASRN sin sus capas ASRN, que solo ve las últimas 4 piezas. Es el control: sin
  una forma de mirar lejos, no se puede copiar;
- con `PROBAR_LINEALES`, **Mamba-2** y **RWKV-7** del mismo ancho y casi los mismos parámetros: los otros modelos
  de costo lineal. Guardan el pasado en un estado de tamaño fijo, así que copiar 512 piezas al pie de la letra es
  justo lo difícil para ellos.

**Tasa de aprendizaje y semillas.** Cada entrenamiento depende de un punto de partida al azar, la *semilla*: los
pesos iniciales y el orden de los lotes. Con la semilla 0, cada modelo se entrena con dos tasas de aprendizaje (1e-3 y
3e-3); la mejor de cada modelo se repite con dos semillas más, y se informa el promedio de las tres y cuánto varía de
una a otra. En ensayos previos a escala reducida, ASRN aprendía mucho más rápido con 3e-3 y el Transformer con 1e-3:
una sola tasa para todos favorecería a uno de los dos.

Se mide la **exactitud de copia**: el porcentaje de piezas de la segunda mitad que el modelo acierta (al azar sería
0.2%). Después, sin volver a entrenar, se evalúa con textos de 4 096 y 16 384 piezas (copiar desde 2 048 y 8 192
atrás) para ver si lo aprendido sirve en textos más largos que los de entrenamiento.
''')

code(r'''
def tarea_copia(n, L, V, semilla):
    """n textos de L piezas: la primera mitad al azar (piezas 1..V-1) y la segunda, la misma otra vez."""
    g = torch.Generator().manual_seed(semilla)
    mitad = torch.randint(1, V, (n, L // 2), generator=g)
    return torch.cat([mitad, mitad], 1)

@torch.no_grad()
def exactitud_copia(modelo, L, V, n=16, lote=4, semilla=999):
    """Exactitud y pérdida al predecir la segunda mitad (sin su primera pieza, que no se puede saber)."""
    datos = tarea_copia(n, L, V, semilla)
    aciertos = total = 0
    suma = 0.0
    for i in range(0, n, lote):
        s = datos[i:i + lote].to(DISP)
        with autocast():
            lg = modelo(s[:, :-1])[:, L // 2:]
        obj = s[:, L // 2 + 1:]
        aciertos += (lg.argmax(-1) == obj).sum().item()
        total += obj.numel()
        suma += F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), obj.reshape(-1), reduction='sum').item()
    return {'exactitud': aciertos / total, 'perdida_copia': suma / total}

def seccion_copia():
    V, L = 512, (1024 if not MINIMO else 64)
    d, capas = (256, 4) if not MINIMO else (32, 2)
    pasos = (500 if RAPIDO else 2000) if not MINIMO else 30
    lote_n, tasas = (32 if not MINIMO else 4), [1e-3, 3e-3]
    semillas = list(range(SEMILLAS)) if not MINIMO else [0, 1]
    largos_eval = [L, 4 * L, 16 * L]
    parametros_asrn = asrn.crear_modelo(V, d=d, n_capas=capas).num_parametros()
    constructores = {
        'ASRN': lambda s: asrn.crear_modelo(V, d=d, n_capas=capas, semilla=s),
        'Transformer': lambda s: transformer_parecido(parametros_asrn, V, d, max(1, d // 64), semilla=s),
        'Solo bloques locales': lambda s: solo_local(V, d, capas, semilla=s)}
    for nombre, tipo in RIVALES.items():                  # del mismo ancho y casi los mismos parámetros que ASRN
        constructores[nombre] = lambda s, tipo=tipo: rivales.rival_parecido(tipo, parametros_asrn, V, d, semilla=s)
    if BLOQUES:                                           # solo las variantes del bloque: una tasa (la de ASRN), una semilla
        constructores = variantes_bloque(asrn.ConfigASRN(V=V, d=d, n_capas=capas))
        tasas, semillas = [3e-3], semillas[:1]
    corridas, fallas = [], {}
    RESULTADOS['copia'] = {'V': V, 'largo': L, 'pasos': pasos, 'lote': lote_n, 'tasas': tasas, 'semillas': semillas,
                           'corridas': corridas, 'fallas': fallas}

    def correr(nombre, lr, semilla):
        def lote(paso):                                  # en cada semilla, los mismos lotes para los tres modelos
            s = tarea_copia(lote_n, L, V, semilla=10_000 + 1_000_003 * semilla + paso).to(DISP)
            return s[:, :-1], s[:, 1:]
        m = constructores[nombre](semilla).to(DISP)
        hist, _, pps = entrenar_comun(m, lote, pasos, lr, evaluar=lambda mm: exactitud_copia(mm, L, V, n=64),
                                      evaluar_cada=max(1, pasos // 10))
        exactitud = {}
        for Le in largos_eval:
            try:
                exactitud[Le] = exactitud_copia(m, Le, V, n=16, lote=4 if Le <= 4 * L else 1)['exactitud']
            except Exception as e:
                if not sin_memoria(e):
                    raise
                exactitud[Le] = None
            limpiar()
        corridas.append({'modelo': nombre, 'lr': lr, 'semilla': semilla, 'parametros': m.num_parametros(),
                         'historial': hist, 'segundos': hist[-1]['segundos'], 'piezas_por_s': pps,
                         'exactitud_por_largo': exactitud})
        print(f'{nombre:22} lr {lr:g} semilla {semilla}: ' + ', '.join(
            f'{mil(Le)} piezas ' + ('sin memoria' if a is None else f'{100 * a:.1f}%') for Le, a in exactitud.items())
            + f'  ({hist[-1]["segundos"]:.0f} s)')
        limpiar()

    for nombre in constructores:                          # 1) semilla 0 con las dos tasas
        for lr in tasas:
            if nombre not in fallas:
                intentar(nombre, lambda: correr(nombre, lr, semillas[0]), fallas)
    mejores = mejor_por_modelo([c for c in corridas if c['semilla'] == semillas[0] and c['modelo'] not in fallas],
                               lambda c: (c['exactitud_por_largo'][L] or 0,
                                          -c['historial'][-1].get('perdida_copia', 0)))
    for nombre, c in mejores.items():                     # 2) la mejor tasa de cada modelo, con las demás semillas
        for s in semillas[1:]:
            if nombre not in fallas:
                intentar(nombre, lambda: correr(nombre, c['lr'], s), fallas)
    mejores = {n: c for n, c in mejores.items() if n not in fallas}
    RESULTADOS['copia']['mejor_lr'] = {n: c['lr'] for n, c in mejores.items()}
    resumen = {}
    print(f'\nMejor tasa de cada modelo, promedio ± desviación en {len(semillas)} semillas:')
    for nombre, c in mejores.items():
        grupo = [x for x in corridas if x['modelo'] == nombre and x['lr'] == c['lr']]
        resumen[nombre] = {Le: media_y_desvio([x['exactitud_por_largo'][Le] for x in grupo]) for Le in largos_eval}
        print(f'{nombre:22} lr {c["lr"]:g}: ' + ', '.join(f'{mil(Le)} piezas {pct(*v)}'
                                                         for Le, v in resumen[nombre].items()))
    RESULTADOS['copia']['resumen'] = resumen
    fig, eje = plt.subplots(figsize=(7.5, 4.5))
    for nombre, c in mejores.items():
        grupo = [x for x in corridas if x['modelo'] == nombre and x['lr'] == c['lr']]
        xs, media, bajo, alto = curva_semillas(grupo, 'exactitud')
        eje.plot(xs, [100 * v for v in media], 'o-', color=COLORES.get(nombre),
                 label=f'{nombre}, lr {c["lr"]:g} ({len(grupo)} semillas)')
        eje.fill_between(xs, [100 * v for v in bajo], [100 * v for v in alto], color=COLORES.get(nombre), alpha=0.15)
    eje.set_xlabel('pasos de entrenamiento')
    eje.set_ylabel('exactitud de copia (%)')
    eje.set_title(f'Copiar desde {L // 2} piezas atrás (textos de {L})\nlínea: promedio; banda: mínimo y máximo')
    eje.grid(True, alpha=0.3)
    eje.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, 'copia_aprendizaje.png'), dpi=150)
    plt.show()
    return f'{len(corridas)} corridas'

correr_seccion('6. Copiar desde lejos', seccion_copia)
''')

# ------------------------------------------------------------------------------------------------------------------
md(r'''
## 7. Texto real: WikiText-103

La pregunta más importante para un modelo de lenguaje: con texto de verdad, ¿qué tan bien predice la siguiente pieza?
Se usa **WikiText-103** (artículos de Wikipedia, una referencia clásica) con el tokenizador de GPT-2 (50 257 piezas).

- ASRN de ~45 millones de parámetros (`para_parametros('45m')`, ancho 512, una capa ASRN cada dos bloques) y un
  Transformer del mismo ancho y casi los mismos parámetros. Con `PROBAR_LINEALES`, también **Mamba-2** y **RWKV-7**
  del mismo ancho y casi los mismos parámetros.
- En cada semilla, los dos modelos ven **exactamente los mismos lotes**: 30 millones de piezas en textos de 1 024,
  con el mismo optimizador.
- Igual que en la sección 6: con la semilla 0 se prueban las tasas 1e-3 y 3e-3, y la mejor de cada modelo se repite
  con dos semillas más. Se informa el promedio de las tres y cuánto varía.
- Si la primera corrida de ASRN tarda más de 15 minutos, se detiene, y todas las demás entrenan ese mismo número de
  pasos: así todas ven la misma cantidad de texto.
- Al final se mide la **perplejidad** en el conjunto de validación (menos es mejor) con textos de 1 024 piezas,
  como en el entrenamiento, y de 4 096, más largos que los de entrenamiento.

Con 30 millones de piezas ningún modelo llega a su mejor perplejidad posible: esto compara a los dos con el mismo
presupuesto, no busca un récord.
''')

code(r'''
def cargar_wikitext(maximo):
    """Piezas de entrenamiento (hasta `maximo`) y de validación de WikiText-103, con el tokenizador de GPT-2."""
    import numpy as np
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'datasets', 'tiktoken'], check=True)
    import datasets
    import tiktoken
    enc = tiktoken.get_encoding('gpt2')
    ds = datasets.load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1')

    def tokenizar(parte, tope=None):
        partes, total = [], 0
        for bloque in parte.iter(batch_size=20000):
            for ids in enc.encode_ordinary_batch(bloque['text'], num_threads=8):
                partes.append(np.asarray(ids, dtype=np.int32))
                total += len(ids)
            if tope and total >= tope:
                break
        todo = np.concatenate(partes)
        return torch.from_numpy(todo[:tope] if tope else todo)
    return tokenizar(ds['train'], maximo + 1), tokenizar(ds['validation']), enc.n_vocab

def seccion_texto():
    if not HACER_TEXTO_REAL:
        raise Saltada('HACER_TEXTO_REAL = False')
    piezas = (6_000_000 if RAPIDO else 30_000_000) if not MINIMO else 20_000
    L, lote_n = (1024, 16) if not MINIMO else (64, 4)
    tasas, max_seg = [1e-3, 3e-3], (5 if RAPIDO else 15) * 60
    semillas = list(range(SEMILLAS)) if not MINIMO else [0, 1]
    try:
        entrenamiento, validacion, V = cargar_wikitext(piezas)
        fuente = 'WikiText-103 (tokenizador GPT-2)'
    except Exception as e:
        if not MINIMO:
            raise Saltada(f'no se pudo descargar WikiText-103 o el tokenizador: {type(e).__name__}: {e}')
        V = 500
        entrenamiento = texto_con_repeticiones(1, piezas + 1, V, 1).reshape(-1)
        validacion = texto_con_repeticiones(1, 20 * L, V, 2).reshape(-1)
        fuente = 'texto sintético (modo mínimo, sin descarga)'
    print(f'{fuente}: {mil(entrenamiento.numel())} piezas de entrenamiento, {mil(validacion.numel())} de validación')
    datos = entrenamiento.to(DISP)
    pasos = piezas // (lote_n * L)
    d = 512 if not MINIMO else 32
    cfg = asrn.ConfigASRN.para_parametros('45m', V=V, d=d) if not MINIMO else asrn.ConfigASRN(V=V, d=d, n_capas=2)
    modelos = {'ASRN': lambda s: asrn.crear_desde_config(cfg, semilla=s),
               'Transformer': lambda s: transformer_parecido(cfg.contar_parametros(), V, d, max(1, d // 64), semilla=s)}
    for nombre, tipo in RIVALES.items():                  # del mismo ancho y casi los mismos parámetros que ASRN
        modelos[nombre] = lambda s, tipo=tipo: rivales.rival_parecido(tipo, cfg.contar_parametros(), V, d, semilla=s)

    def evaluar(m):
        return {'val_perdida': perdida_media(m, validacion, L, lote=16, max_ventanas=100)}
    if BLOQUES:                                           # solo las variantes del bloque: una tasa (la de ASRN), una semilla
        modelos = variantes_bloque(cfg)
        tasas, semillas = [3e-3], semillas[:1]
    corridas, fallas = [], {}
    RESULTADOS['texto'] = {'fuente': fuente, 'piezas_planeadas': piezas, 'largo': L, 'lote': lote_n, 'tasas': tasas,
                           'semillas': semillas, 'corridas': corridas, 'fallas': fallas}
    estado = {'pasos': pasos, 'primera': True}           # la primera corrida fija los pasos de todas

    def correr(nombre, lr, semilla):
        def lote(paso):                                  # en cada semilla, los mismos lotes para los dos modelos
            g = torch.Generator().manual_seed(1_000_003 * semilla + paso)
            ini = torch.randint(0, datos.numel() - L - 1, (lote_n,), generator=g)
            w = datos[(ini.unsqueeze(1) + torch.arange(L + 1)).to(datos.device)].long()
            return w[:, :-1], w[:, 1:]
        m = modelos[nombre](semilla).to(DISP)
        print(f'{nombre} lr {lr:g} semilla {semilla}: {mil(m.num_parametros())} parámetros, '
              f'{estado["pasos"]} pasos de {lote_n} x {L}')
        hist, hechos, pps = entrenar_comun(m, lote, estado['pasos'], lr, evaluar=evaluar,
                                           evaluar_cada=max(1, pasos // 10), pasos_plan=pasos,
                                           max_segundos=max_seg if estado['primera'] else None)
        if estado['primera']:
            estado['pasos'], estado['primera'] = hechos, False
        final = {}
        for Le in (L, 4 * L):
            try:
                final[Le] = math.exp(perdida_media(m, validacion, Le, lote=max(1, 16 * L // Le)))
            except Exception as e:
                if not sin_memoria(e):
                    raise
                final[Le] = None
            limpiar()
        corridas.append({'modelo': nombre, 'lr': lr, 'semilla': semilla, 'parametros': m.num_parametros(),
                         'pasos': hechos, 'piezas_vistas': hist[-1]['piezas'], 'segundos': hist[-1]['segundos'],
                         'piezas_por_s': pps, 'perplejidad_por_largo': final, 'historial': hist})
        print('   perplejidad de validación: ' + ', '.join(
            f'{mil(Le)} piezas: ' + ('sin memoria' if p is None else f'{p:.2f}') for Le, p in final.items())
            + f'  ({hist[-1]["segundos"] / 60:.1f} min, {pps:,.0f} piezas/s)')
        limpiar()

    for lr in tasas:                                      # 1) semilla 0 con las dos tasas
        for nombre in modelos:
            if nombre not in fallas:
                intentar(nombre, lambda: correr(nombre, lr, semillas[0]), fallas)
    mejores = mejor_por_modelo([c for c in corridas if c['semilla'] == semillas[0] and c['modelo'] not in fallas],
                               lambda c: -(c['perplejidad_por_largo'][L] or float('inf')))
    for nombre, c in mejores.items():                     # 2) la mejor tasa de cada modelo, con las demás semillas
        for s in semillas[1:]:
            if nombre not in fallas:
                intentar(nombre, lambda: correr(nombre, c['lr'], s), fallas)
    mejores = {n: c for n, c in mejores.items() if n not in fallas}
    RESULTADOS['texto']['mejor_lr'] = {n: c['lr'] for n, c in mejores.items()}
    resumen = {}
    print(f'\nMejor tasa de cada modelo, promedio ± desviación en {len(semillas)} semillas:')
    for nombre, c in mejores.items():
        grupo = [x for x in corridas if x['modelo'] == nombre and x['lr'] == c['lr']]
        resumen[nombre] = {Le: media_y_desvio([x['perplejidad_por_largo'][Le] for x in grupo]) for Le in (L, 4 * L)}
        print(f'{nombre:12} lr {c["lr"]:g}: perplejidad ' + ', '.join(
            f'{mil(Le)} piezas {num(*v)}' for Le, v in resumen[nombre].items()))
    RESULTADOS['texto']['resumen'] = resumen
    fig, eje = plt.subplots(figsize=(7.5, 4.5))
    for nombre, c in mejores.items():
        grupo = [x for x in corridas if x['modelo'] == nombre and x['lr'] == c['lr']]
        xs, media, bajo, alto = curva_semillas(grupo, 'val_perdida', x='piezas')
        xs = [v / 1e6 for v in xs]
        eje.plot(xs, [math.exp(v) for v in media], 'o-', color=COLORES.get(nombre),
                 label=f'{nombre}, lr {c["lr"]:g} ({len(grupo)} semillas)')
        eje.fill_between(xs, [math.exp(v) for v in bajo], [math.exp(v) for v in alto], color=COLORES.get(nombre),
                         alpha=0.15)
    eje.set_xlabel('millones de piezas vistas')
    eje.set_ylabel('perplejidad de validación (menos es mejor)')
    eje.set_yscale('log')
    eje.set_title(f'{fuente}, textos de {L}\nlínea: promedio; banda: mínimo y máximo')
    eje.grid(True, which='both', alpha=0.3)
    eje.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, 'texto_real.png'), dpi=150)
    plt.show()
    return fuente

correr_seccion('7. Texto real', seccion_texto)
''')

# ------------------------------------------------------------------------------------------------------------------
md(r'''
## 8. Resumen y descarga

Arma `RESUMEN.md` con todas las tablas, lo guarda junto a `resultados.json` y las gráficas, hace las gráficas
interactivas de esta corrida (`graficas.html`, con `history/results/hacer_graficas.py`; ábrelo en el navegador) y
descarga todo en `resultados_gpu.zip`.
''')

code(r'''
def tabla(encabezados, filas):
    lineas = ['| ' + ' | '.join(encabezados) + ' |', '|' + '---|' * len(encabezados)]
    limpio = lambda c: str(c).replace('|', '/').replace('\n', ' ')
    return '\n'.join(lineas + ['| ' + ' | '.join(limpio(c) for c in f) + ' |' for f in filas])

def escribir_resumen():
    e = RESULTADOS['entorno']
    t = ['# ASRN 1.0 en GPU: resultados', '',
         f"{e['fecha']} · {e['gpu']} ({e['memoria_gpu_gb']} GB) · PyTorch {e['torch']} · CUDA {e['cuda']} · "
         f"Python {e['python']} · código: {e['codigo']} · cuentas en {e['precision']}"
         + (' · **versión corta (RAPIDO)**' if e['rapido'] else '')
         + (' · **SIN GPU: modo mínimo, los números no sirven**' if e['minimo'] else ''), '',
         '## Estado de cada sección', '', tabla(['Sección', 'Resultado', 'Detalle'], ESTADO)]
    if 'verificacion_gpu' in RESULTADOS:
        t += ['', '## Verificación en GPU', '', tabla(['Prueba', 'Resultado', 'Detalle'], [
            (f['prueba'], f['resultado'], f['detalle']) for f in RESULTADOS['verificacion_gpu']])]
    if RESULTADOS.get('nucleos_lineales'):
        t += ['', 'Núcleos de Mamba-2 y RWKV-7 (kernel Triton de flash-linear-attention contra la recurrencia paso a '
              'paso, diferencia relativa máxima): ' + json.dumps(RESULTADOS['nucleos_lineales'])]
    if 'capa' in RESULTADOS:
        c = RESULTADOS['capa']
        nombres = list(dict.fromkeys(f['contendiente'] for f in c['filas']))
        largos = sorted({f['largo'] for f in c['filas']})
        celda = {(f['contendiente'], f['largo']): f for f in c['filas']}

        def fmt(f):
            if f is None:
                return '—'
            if f.get('sin_memoria'):
                return 'sin memoria'
            if 'error' in f:
                return 'falló'
            return f"{f['segundos'] * 1000:.1f} ms · {f['memoria_gb']:.2f} GB"
        t += ['', f"## Una capa (d = {c['d']}): tiempo y memoria de una ida y vuelta", '',
              tabla(['Largo'] + nombres, [[mil(L)] + [fmt(celda.get((n, L))) for n in nombres] for L in largos]),
              '', 'Pendientes (1 = lineal, 2 = cuadrática), con los textos más largos:', '',
              tabla(['Contendiente', 'Tiempo', 'Memoria'], [
                  (n, f"{p['tiempo']:.2f}", f"{p['memoria']:.2f}") for n, p in c['pendientes'].items()]),
              '', '![Una capa](capa_memoria_tiempo.png)']
    if 'modelo' in RESULTADOS:
        mo = RESULTADOS['modelo']
        t += ['', '## Entrenar un modelo de ~50 millones de parámetros', '',
              'Parámetros: ' + ', '.join(f'{n}: {mil(p)}' for n, p in mo['parametros'].items()), '',
              tabla(['Modelo', 'Largo × lote', 'Piezas por segundo', 'Memoria total'], [
                  (f['modelo'], f"{mil(f['largo'])} × {f['lote']}",
                   'sin memoria' if f.get('sin_memoria') else 'falló' if 'error' in f else mil(f['piezas_por_s']),
                   f"{f['memoria_total_gb']:.1f} GB" if 'memoria_total_gb' in f else '—') for f in mo['filas']]),
              '', '![Modelo](modelo_velocidad_memoria.png)']
    if 'copia' in RESULTADOS and RESULTADOS['copia']['corridas']:
        co = RESULTADOS['copia']
        largos = sorted({Le for c in co['corridas'] for Le in c['exactitud_por_largo']})
        t += ['', f"## Copiar desde lejos (entrenado con textos de {co['largo']}, {co['pasos']} pasos)", '']
        if co.get('resumen'):
            t += [f"Mejor tasa de cada modelo, promedio ± desviación en {len(co['semillas'])} semillas:", '',
                  tabla(['Modelo', 'Tasa'] + [f'Exactitud con {mil(Le)}' for Le in largos], [
                      [n, f"{co['mejor_lr'][n]:g}"] + [pct(*r.get(Le, (None, None))) for Le in largos]
                      for n, r in co['resumen'].items()]), '']
        t += ['Todas las corridas:', '',
              tabla(['Modelo', 'Tasa', 'Semilla', 'Parámetros'] + [f'Exactitud con {mil(Le)}' for Le in largos]
                    + ['Tiempo'], [
                  [c['modelo'], f"{c['lr']:g}", c['semilla'], mil(c['parametros'])]
                  + [('sin memoria' if c['exactitud_por_largo'].get(Le) is None else
                      f"{100 * c['exactitud_por_largo'][Le]:.1f}%") for Le in largos]
                  + [f"{c['segundos']:.0f} s"] for c in co['corridas']]),
              '', 'Al azar sería 0.2%. La tasa de cada modelo se eligió con la semilla 0.', '']
        t += [f'**{n} falló:** {e}' for n, e in co.get('fallas', {}).items()]
        t += ['',
              '![Copia](copia_aprendizaje.png)']
    if 'texto' in RESULTADOS and RESULTADOS['texto'].get('corridas'):
        tx = RESULTADOS['texto']
        largos = sorted({Le for c in tx['corridas'] for Le in c['perplejidad_por_largo']})
        t += ['', f"## Texto real: {tx['fuente']}", '']
        if tx.get('resumen'):
            t += [f"Mejor tasa de cada modelo, perplejidad promedio ± desviación en {len(tx['semillas'])} semillas "
                  '(menos es mejor):', '',
                  tabla(['Modelo', 'Tasa'] + [f'Perplejidad con {mil(Le)}' for Le in largos], [
                      [n, f"{tx['mejor_lr'][n]:g}"] + [num(*r.get(Le, (None, None))) for Le in largos]
                      for n, r in tx['resumen'].items()]), '']
        t += ['Todas las corridas:', '',
              tabla(['Modelo', 'Tasa', 'Semilla', 'Parámetros', 'Piezas vistas']
                    + [f'Perplejidad con {mil(Le)}' for Le in largos] + ['Piezas por segundo', 'Tiempo'], [
                  [c['modelo'], f"{c['lr']:g}", c['semilla'], mil(c['parametros']), mil(c['piezas_vistas'])]
                  + [('sin memoria' if c['perplejidad_por_largo'].get(Le) is None else
                      f"{c['perplejidad_por_largo'][Le]:.2f}") for Le in largos]
                  + [mil(c['piezas_por_s']), f"{c['segundos'] / 60:.1f} min"] for c in tx['corridas']]),
              '', 'La tasa de cada modelo se eligió con la semilla 0.', '']
        t += [f'**{n} falló:** {e}' for n, e in tx.get('fallas', {}).items()]
        t += ['', '![Texto real](texto_real.png)']
    texto = '\n'.join(t) + '\n'
    with open(os.path.join(SALIDA, 'RESUMEN.md'), 'w') as f:
        f.write(texto)
    return texto

guardar_resultados()
resumen = escribir_resumen()
from IPython.display import Markdown, display
display(Markdown('\n'.join(l for l in resumen.splitlines() if not l.startswith('!['))))   # gráficas: arriba
if not BLOQUES:     # las gráficas del repositorio (SVG claras y oscuras y graficas.html) con los números de esta corrida
    r = subprocess.run([sys.executable, 'history/results/hacer_graficas.py', '--corrida', SALIDA, '--salida', SALIDA],
                       capture_output=True, text=True)
    if r.returncode == 0:
        print(r.stdout.strip())
    else:                                       # no deja gráficas a medias en el zip
        shutil.rmtree(os.path.join(SALIDA, 'graficas'), ignore_errors=True)
        print('Sin graficas.html: ' + ((r.stderr or r.stdout).strip().splitlines() or ['error desconocido'])[-1])
archivo = shutil.make_archive(SALIDA, 'zip', SALIDA)
print('Resultados en', archivo)
if EN_COLAB:
    from google.colab import files
    files.download(archivo)
''')

md(r'''
**Listo.** Para compartir los resultados:

1. Guarda este cuaderno con sus resultados: **Archivo → Descargar → Descargar .ipynb**.
2. En GitHub, dentro del repositorio: **Add file → Upload files**, y sube el cuaderno y `resultados_gpu.zip`.
''')


def construir(ruta):
    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        'accelerator': 'GPU',
        'colab': {'gpuType': 'A100', 'machine_shape': 'hm', 'provenance': [], 'name': 'pruebas_gpu_a100.ipynb'},
        'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
        'language_info': {'name': 'python'}}
    nb.cells = [nbformat.v4.new_markdown_cell(t) if k == 'md' else nbformat.v4.new_code_cell(t) for k, t in CELDAS]
    for i, c in enumerate(nb.cells):        # identificadores fijos: el mismo programa da el mismo archivo, byte a byte
        c.id = f'pruebas-gpu-{i}'
    nbformat.validate(nb)
    nbformat.write(nb, ruta)
    print(f'{ruta}: {len(nb.cells)} celdas')


if __name__ == '__main__':
    construir(sys.argv[1] if len(sys.argv) > 1 else SALIDA_POR_OMISION)
