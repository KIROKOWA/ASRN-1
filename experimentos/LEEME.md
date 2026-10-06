# Experimentos

Los cuadernos de Google Colab y los programas que miden a ASRN. Los resultados de cada corrida van a
[`resultados/`](../resultados/LEEME.md).

| Archivo | Qué hace |
|---|---|
| `pruebas_gpu_a100.ipynb` | El cuaderno grande (A100): pruebas automáticas, comprobaciones en GPU, una capa sola contra la atención, Mamba-2 y RWKV-7, el modelo de 50 millones, la copia desde lejos y WikiText-103 con 3 semillas. Unas dos horas y media. Al final descarga `resultados_gpu.zip` |
| `medir_velocidad_a100.ipynb` | La velocidad de cada versión de ASRN contra el Transformer en una misma sesión, compilada y sin compilar (unos 10 minutos, más 5–10 para instalar PyTorch 2.14, que hace falta para compilar; el cuaderno lo instala solo) |
| `medir_velocidad_v89.py` | Lo que corre el cuaderno de velocidad; también se puede correr solo |
| `rivales_lineales.py` | Mamba-2 y RWKV-7 con los kernels Triton de flash-linear-attention: los rivales de costo lineal |
| `experimento_cita_v87.py` | El experimento sintético de citas del reporte técnico (v85 contra v87) |
| `fuentes/` | Los programas que arman los tres cuadernos (incluido el de `entrenar_100m/`) |

**Perillas del cuaderno grande** (primera celda de código):

| Perilla | Qué hace |
|---|---|
| `RAPIDO = True` | Versión corta (unos 40 minutos) para comprobar que todo funciona |
| `HACER_TEXTO_REAL = False` | Se salta WikiText-103, la parte más larga |
| `SEMILLAS` | Cuántas semillas para la mejor tasa (3 por omisión) |
| `PROBAR_LINEALES = False` | Sin Mamba-2 ni RWKV-7 |
| `BLOQUES = True` | Solo compara variantes del bloque local de ASRN (`VARIANTES_BLOQUE`; unos 40 minutos) |

**Gráficas:** al final, el cuaderno grande hace las gráficas de esa corrida con el estilo del repositorio
(`graficas.html` y `graficas/` dentro de `resultados_gpu.zip`). Para que las del README usen una corrida nueva,
descomprime el zip en `resultados/corrida_N/` y corre `python resultados/hacer_graficas.py --corrida
resultados/corrida_N` (sin `--corrida`, usa `corrida_5`).

**Cambiar un cuaderno:** no edites el `.ipynb` a mano. Cambia su fuente en `fuentes/` y vuelve a generarlo desde la
carpeta principal del repositorio:

```bash
python experimentos/fuentes/construir_pruebas_gpu.py experimentos/pruebas_gpu_a100.ipynb
python experimentos/fuentes/construir_medir_velocidad.py experimentos/medir_velocidad_a100.ipynb
python experimentos/fuentes/construir_entrenar_100m.py entrenar_100m/entrenar_asrn_100m.ipynb
```
