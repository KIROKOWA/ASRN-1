# Historial de trabajo y estado actual (para continuar en otro chat)

Última actualización: 8 de octubre de 2026. Proyecto: **ASRN 1.0** (repositorio `KIROKOWA/ASRN-1`), de Alexis Calvario,
con licencia Apache 2.0.

## Cómo trabajar con Alexis

- Alexis **no programa**. Dirige la investigación: decide qué probar, qué conservar y qué descartar.
- Respóndele siempre en **español sencillo**. El código y sus comentarios también van en español.
- Se trabaja en la rama `claude/friendly-volta-8yd6pc`.
- Cada paso va en un PR y Alexis lo fusiona.
- Mensajes de commit: terminan con las líneas `Co-Authored-By` y `Claude-Session` que indique el sistema.
- Las pruebas en GPU las corre Alexis en Google Colab (A100). Te sube los `resultados.json` o los cuadernos ejecutados.
- Ya rechazó dos cosas; no las repitas:
  - investigar la prueba que falla probando muchas semillas;
  - instalar PyTorch 2.11 con `--no-deps`.
- **Desde ahora, Mamba-2 y RWKV-7 van en todas las comparaciones.**
- Mejorar ASRN se hace con **bloques propios de ASRN**, no con bloques copiados de RWKV.

## Estructura del repositorio (después de la reorganización)

En la raíz solo están `asrn_v89.py` (todo el modelo), `README.md`, `README.es.md`, `LICENSE`, `requirements.txt` y `.gitignore`.

| Carpeta | Qué hay |
|---|---|
| `docs/` | `ARQUITECTURA.md` (fórmulas), `ASRN_v89_Whitepaper.md` (reporte técnico, con la sección 12 nueva), `RENDIMIENTO.md` (velocidad, secciones 5f–5i y el plan), los diagramas SVG y este historial |
| `resultados/` | Corridas en A100: `corrida_1` … `corrida_5`, `bloques_1` y `velocidad/` (con `velocidad_compilada.json`). `hacer_graficas.py` hace las SVG en versión clara y oscura (en `graficas/`) y la página interactiva `graficas.html`; acepta `--corrida` y `--salida`. Guía en `LEEME.md` |
| `experimentos/` | Los cuadernos `pruebas_gpu_a100.ipynb` (el grande) y `medir_velocidad_a100.ipynb`, más `medir_velocidad_v89.py`, `rivales_lineales.py` (Mamba-2 y RWKV-7 con flash-linear-attention) y `experimento_cita_v87.py`. En `fuentes/` están los programas que generan los cuadernos (no se editan los `.ipynb` a mano). Guía en `LEEME.md` |
| `pruebas/` | `test_asrn_v89.py` (**62 pruebas, todas pasan** en CPU con PyTorch 2.14) y `verificar_gpu_v89.py`. Las versiones v85 y v87 están en `versiones_anteriores/` |
| `entrenar_100m/` | Kit de Colab para entrenar un ASRN de **103 473 612 parámetros** (12 capas, ancho 768, vocabulario de GPT-2) con FineWeb: `preparar_fineweb.py`, `entrenar.py`, `entrenar_asrn_100m.ipynb` y `LEEME.md`. Probado solo en CPU con datos falsos; **todavía no se corre en una A100** |
| `articulo/` | Artículo para Zenodo (ver más abajo) |

## Cambios hechos en el código y los documentos

1. **Receta por omisión: `largo_cada=2`** (una capa ASRN cada dos bloques).
   - Aprende igual y entrena 13–18% más rápido.
   - Las `TALLAS` se ajustaron para quedar del mismo tamaño: 12m 16 capas, 30m 13, 125m 18, 350m 31, 1b 27, 7b 44, 27b 44.
   - `largo_cada=1` da la forma de antes.
2. **Se quitaron** `partir_valores` (solo daba +2%), `ff_puerta` y la mezcla `'canal'`.
   - Queda `mezcla='memoria'` como opción, con `memoria_max`.
   - Queda `ConfigASRN.con_mismos_parametros`.
3. **Menos conversiones de tipo** en la capa: 43% menos números convertidos (contado en CPU). Falta medirlo en GPU.
4. Las **gráficas nuevas** están en el README con `<picture>`, para el tema claro y el oscuro. Se publicó la página interactiva como Artifact (privado): https://claude.ai/artifact/7sDBV4VW5KuUy83GZCg5sw
5. Al final, el cuaderno grande corre `resultados/hacer_graficas.py` y mete `graficas.html` en `resultados_gpu.zip`.
6. Se actualizaron los README (es/en), los documentos de `docs/` (con el diagrama del modelo en la forma "cada 2") y las guías.

## Resultados clave (los que usan el README y el artículo)

Todos son de la quinta corrida (`resultados/corrida_5`): A100 de 80 GB, PyTorch 2.11, bf16, 3 semillas.

- **Una capa sola con 262 144 piezas:**

  | Capa | Tiempo |
  |---|---|
  | ASRN | 59.7 ms |
  | FlashAttention | 1 485 ms |
  | Mamba-2 | 216 ms |
  | RWKV-7 | 547 ms |

  Exponente del tiempo: ASRN 0.60 y FlashAttention 1.90. ASRN es la capa más rápida desde 32 mil piezas.
- **Modelo de 50 millones:**
  - ASRN (cada 2) entrena a unas 200 mil piezas/s con cualquier largo.
  - El Transformer va a 232 mil piezas/s con 1 024 y baja a 96 mil con 32 768.
  - Compilado (A100 de 40 GB, PyTorch 2.14): ASRN 214.5 mil y Transformer 271.6 mil con 1 024 piezas.
- **Copia** (aciertos con 1×, 4× y 16× el largo de entrenamiento):

  | Modelo | 1× | 4× | 16× |
  |---|---|---|---|
  | ASRN (cada 2) | 99.97% | 99.3% | 76.9% ± 23 |
  | Transformer, Mamba-2 y RWKV-7 | — | ≤ 0.25% | — |

- **WikiText-103** (perplejidad con 1 024 piezas; menos es mejor):

  | Modelo | Perplejidad |
  |---|---|
  | RWKV-7 | **47.9** (gana) |
  | ASRN (cada 2) | 57.0 (cada 1: 56.5) |
  | Mamba-2 | 59.5 |
  | Transformer | 64.3 (sube a 122.6 con textos 4 veces más largos) |

- **Bloques** (`bloques_1`): `mezcla='memoria'` baja la perplejidad 5.7%, pero la copia cae a 35% con 4× el largo.

## Artículo para Zenodo (`articulo/`): casi terminado

- **Archivos:**
  - `ASRN_Calvario_2026_en.tex` (inglés, con resumen en español) y `ASRN_Calvario_2026_es.tex` (español), unas 13 páginas cada uno;
  - `referencias.bib`;
  - `figuras/en|es/*.pdf`, que se generan con `python articulo/hacer_figuras.py`;
  - `zenodo.json` (metadatos para el formulario de Zenodo);
  - `LEEME.md` (cómo publicarlo en Zenodo, y qué protege y qué no).
- **Cómo se compila:** `cd articulo && latexmk -pdf ASRN_Calvario_2026_en.tex` (lo mismo para `_es`). En un contenedor nuevo, primero instala `apt-get install texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended texlive-lang-spanish texlive-science latexmk lmodern poppler-utils`.
- **Postura del artículo:**
  - Afirma la prioridad "hasta donde sabemos", con aportes precisos: el reloj de tiempo propio compartido por la búsqueda y la intensidad de Hawkes; la puerta con Hawkes, racha y respuesta no monótona; la capa de copia con hash; y el escaneo único.
  - Cita a Mamba, RWKV y Neural Hawkes como trabajo relacionado.
  - Es honesto sobre dónde pierde ASRN.
  - Declara el uso de IA (Claude).
  - El texto va con licencia CC BY 4.0.
- **LO QUE FALTA:**
  1. **Sección 3.5 "Learning when to stop copying".** Hoy, `seccion_citas_en.tex` y `seccion_citas_es.tex` solo dicen "(pendiente)".
     - Datos: `articulo/datos/cita_s0.log` (semilla 0, 6000 pasos, ya completa) y `experimento_citas.json` (lo genera `python articulo/datos/leer_experimento_citas.py articulo/datos/cita_s0.log [cita_s1.log]`).
     - La **semilla 1 no llegó a correr**. Se puede correr con `python experimentos/experimento_cita_v87.py --pasos 6000 --semillas 1 > cita_s1.log`: tarda unos 40 minutos en CPU y conviene lanzarlo en segundo plano con un límite largo.
     - Otra opción es escribir la sección solo con la semilla 0 y decirlo.
  2. **Resultados de la semilla 0**, con la escritura por defecto (T = 0.8, top-k 40, memoria de lo ajeno):

     | Modelo | Citado | Racha media | Racha máxima | Rachas de más de 9 |
     |---|---|---|---|---|
     | Texto real | 15.6% | 5.6 | 10 | 0.9% |
     | v85, la capa base | 37.5% | 11.2 | **80** | 43.8% |
     | v87 sin conservar la cita | 26.1% | 7.3 | 10 | 3.1% |
     | **v87 (ASRN)** | 19.2% | 5.3 | **10** | 0.3% |

     - Con T = 1: v85 llega a una racha máxima de 14, con 7.8% de rachas de más de 9; v87 llega a 50, pero solo con 0.7% de más de 9.
     - Sin memoria de lo ajeno, v87 llega a 9.
     - Curva de la puerta (respuesta a la racha): sube a +0.68 con ℓ ≈ 1, cae a −2.49 con ℓ = 8 y a −9.18 desde ℓ = 12; sigue plana hasta 256. Ese es el "acantilado" en el largo máximo de las citas de los datos (~9).
     - Pérdida de validación: v85 3.7072 y v87 3.7069 (iguales).
  3. Después:
     - correr `python articulo/hacer_figuras.py`, que ahora sí hace `racha.pdf`;
     - poner `\begin{figure}...racha.pdf` y la tabla en las secciones de citas;
     - compilar los dos PDF y revisarlos;
     - guardar los PDF finales en `articulo/` (el `.gitignore` ignora los archivos auxiliares de LaTeX);
     - hacer commit y push, y actualizar el PR.
  4. Para publicar, Alexis sigue `articulo/LEEME.md`:
     - hacer público el repositorio, o subir el ZIP del código a Zenodo;
     - crear un ORCID;
     - usar "Reserve DOI" y poner el DOI en `\def\zenododoi{...}` de los dos `.tex`.

## PR abierto

- https://github.com/KIROKOWA/ASRN-1/pull/27: reorganización, receta "cada 2", kit de 100 M, gráficas y el borrador del artículo.
- Cuando se termine el artículo, hay que actualizar su descripción.

## Pendientes generales

- `test_entrenar_aprende_a_copiar_y_reanuda` **falla en Colab con PyTorch 2.11**: la pérdida de copia queda en 4.19. Con 2.14 pasa. Sin explicar; no investigarlo sin preguntarle a Alexis.
- El experimento de bloques con `memoria_max` 128 y 32 está listo en el cuaderno grande (`BLOQUES = True`), sin correr.
- Falta medir en GPU el efecto de "menos conversiones de tipo" (`medir_velocidad_a100.ipynb`).
- La prueba en float32 quedó pospuesta por Alexis.
- Falta entrenar el modelo de 100 M en Colab: lo corre Alexis.

## Avisos para el entorno

- `pkill -f nombre` puede matar a su propio shell, porque el patrón aparece en la línea de comando. Usa `pgrep -f "^python3 ..."` o el PID.
- Las tareas en segundo plano tienen un límite de 30 minutos si no se pide uno más largo (el máximo es 2 h).
- Hugging Face, el BPE de tiktoken y download.pytorch.org están bloqueados en el contenedor. `apt` sí funciona.
