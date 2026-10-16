# Paper

The LaTeX sources of the ASRN preprint, in English and Spanish, with its figures and the script that draws them.

> The paper is being updated to the ASRN 1.0 benchmark ([`results/banco_a100/`](../results/README.md)) and the new
> bounded-quotation experiment (`results/citas/`).

| File | What it is |
|---|---|
| `ASRN_Calvario_2026_en.tex` | The paper in English (main source) |
| `ASRN_Calvario_2026_es.tex` | The same paper in Spanish |
| `seccion_citas_en.tex`, `seccion_citas_es.tex` | The section on the synthetic bounded-quotation experiment, included by the main source of each language (`\input`) |
| `referencias.bib` | The bibliography (BibTeX, shared by both languages) |
| `figuras/en/`, `figuras/es/` | The figures as vector PDF, one folder per language: `capa_diagrama.pdf` (layer diagram), `capa.pdf` (one layer: time and memory against length), `modelo.pdf` (training throughput), `texto.pdf` (WikiText-103 perplexity), `copia.pdf` (long-range copy), `historia.pdf` (speed history) |
| `hacer_figuras.py` | Draws the figures in both languages. It reads the v89 development data in `history/results/corrida_5/` and `history/results/velocidad/` (through `history/results/hacer_graficas.py`); the layer diagram comes from `history/docs/arquitectura_capa.svg` |
| `zenodo.json` | Metadata draft for the Zenodo deposit (title, description, keywords, creators, license, related identifiers) |
| `LICENSE.md` | The license of the paper text and figures (CC BY 4.0) |

## Building the PDFs

```bash
python paper/hacer_figuras.py      # the figures; needs matplotlib (the diagram also needs Playwright with Chromium,
                                   # otherwise it is skipped and the existing PDF is kept)
cd paper
latexmk -pdf ASRN_Calvario_2026_en.tex
latexmk -pdf ASRN_Calvario_2026_es.tex
```

This writes `ASRN_Calvario_2026_en.pdf` and `ASRN_Calvario_2026_es.pdf` in `paper/`. The PDFs are build outputs and
are not committed. Without a local LaTeX installation, the folder can be compiled in Overleaf.

## License

The paper text and figures are licensed under [CC BY 4.0](LICENSE.md); the code of the repository is under the
[Apache License 2.0](../LICENSE).

## Español

Las fuentes en LaTeX del preprint de ASRN, en inglés y en español, con sus figuras y el programa que las dibuja.

> El artículo se está actualizando al banco de ASRN 1.0 ([`results/banco_a100/`](../results/README.md)) y al nuevo
> experimento de citas acotadas (`results/citas/`).

| Archivo | Qué es |
|---|---|
| `ASRN_Calvario_2026_en.tex` | El artículo en inglés (la fuente principal) |
| `ASRN_Calvario_2026_es.tex` | El mismo artículo en español |
| `seccion_citas_en.tex`, `seccion_citas_es.tex` | La sección del experimento sintético de citas acotadas, que incluye la fuente principal de cada idioma (`\input`) |
| `referencias.bib` | La bibliografía (BibTeX, la misma para los dos idiomas) |
| `figuras/en/`, `figuras/es/` | Las figuras en PDF vectorial, una carpeta por idioma: `capa_diagrama.pdf` (diagrama de la capa), `capa.pdf` (una capa: tiempo y memoria según el largo), `modelo.pdf` (velocidad de entrenamiento), `texto.pdf` (perplejidad en WikiText-103), `copia.pdf` (copia desde lejos), `historia.pdf` (historia de la velocidad) |
| `hacer_figuras.py` | Dibuja las figuras en los dos idiomas. Lee los datos de desarrollo de v89 en `history/results/corrida_5/` y `history/results/velocidad/` (a través de `history/results/hacer_graficas.py`); el diagrama de la capa sale de `history/docs/arquitectura_capa.svg` |
| `zenodo.json` | Borrador de los metadatos del depósito en Zenodo (título, descripción, palabras clave, autores, licencia, identificadores relacionados) |
| `LICENSE.md` | La licencia del texto y las figuras del artículo (CC BY 4.0) |

### Compilar los PDF

```bash
python paper/hacer_figuras.py      # las figuras; necesita matplotlib (el diagrama necesita además Playwright con
                                   # Chromium; si no está, se salta y queda el PDF que ya había)
cd paper
latexmk -pdf ASRN_Calvario_2026_en.tex
latexmk -pdf ASRN_Calvario_2026_es.tex
```

Así quedan `ASRN_Calvario_2026_en.pdf` y `ASRN_Calvario_2026_es.pdf` en `paper/`. Los PDF son productos de la
compilación y no están en el repositorio. Sin LaTeX instalado, la carpeta se puede compilar en Overleaf.

### Licencia

El texto y las figuras del artículo tienen licencia [CC BY 4.0](LICENSE.md); el código del repositorio, la
[Licencia Apache 2.0](../LICENSE).
