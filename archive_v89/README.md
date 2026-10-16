# archive_v89 — development history of ASRN v89 / historial de desarrollo

**English.** This folder keeps, unchanged, what was used to *develop* ASRN v89 and is not part of the 1.0 release:
earlier versions, numerical probes, development experiments, the five GPU runs that shaped the recipe, and the
development reports. It is kept for provenance and reproducibility, not maintained, and not imported by the
production package (`asrn/`) — with one exception: the compatibility tests in `pruebas/test_nucleo.py` load
`versiones_anteriores/asrn_v85.py` and `asrn_v87.py` to check that v89 computes the same numbers and loads their
checkpoints.

**Español.** Esta carpeta conserva, sin cambios, lo que se usó para *desarrollar* ASRN v89 y no forma parte del
lanzamiento 1.0: versiones anteriores, sondas numéricas, experimentos de desarrollo, las cinco corridas en GPU que
dieron forma a la receta y los informes de desarrollo. Está para que se pueda rastrear y reproducir, no se mantiene, y
el paquete de producción (`asrn/`) no la importa, con una excepción: las pruebas de compatibilidad de
`pruebas/test_nucleo.py` cargan `versiones_anteriores/asrn_v85.py` y `asrn_v87.py` para comprobar que v89 calcula lo
mismo y carga sus archivos.

| Carpeta | Contenido |
|---|---|
| `versiones_anteriores/` | `asrn_v85.py` (strict baseline / línea base) and `asrn_v87.py` |
| `sondas/` | Numerical probes behind the stability review: 32-bit clock, causal leak, clock offset, gradients vs. length |
| `experimentos/` | Synthetic quotation experiment (v85 vs v87), per-version speed measurement and its notebook |
| `resultados/` | GPU runs 1–5, local-block variants, compiled speed, the interactive charts and `hacer_graficas.py` |
| `docs/` | Development reports: v89 whitepaper, performance log, previous architecture notes, stability and benchmark report |

**Paths in the archived documents refer to the pre-1.0 layout / Las rutas de los documentos archivados son las de antes
de 1.0:**

| Before / Antes | Now / Ahora |
|---|---|
| `asrn_v89.py` | `asrn/nucleo.py` (`import asrn.nucleo`) |
| `asrn_estable.py` | `asrn/estable.py` (`import asrn.estable`); `import asrn` uses it by default |
| `pruebas/test_asrn_v89.py`, `test_asrn_estable.py`, `verificar_gpu_v89.py` | `pruebas/test_nucleo.py`, `test_estable.py`, `verificar_gpu.py` |
| `pruebas/versiones_anteriores/` | `archive_v89/versiones_anteriores/` |
| `experimentos/sondas/`, `experimento_cita_v87.py`, `medir_velocidad_*` | `archive_v89/sondas/`, `archive_v89/experimentos/` |
| `resultados/corrida_*`, `bloques_1`, `velocidad`, `graficas*`, `hacer_graficas.py` | `archive_v89/resultados/` |
| `docs/*` | `archive_v89/docs/` |

The scripts that still run from here (`sondas/*.py`, `experimentos/*.py`, `resultados/hacer_graficas.py`) were updated
only so they find the package at its new path; their logic is unchanged.
