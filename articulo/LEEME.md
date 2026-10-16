# Artículo de ASRN para Zenodo

El artículo científico de ASRN (preprint), listo para publicarse en [Zenodo](https://zenodo.org). Zenodo (del CERN)
le da a cada publicación una **fecha** y un **DOI** permanentes: un registro público, que no se puede borrar, de que tú
describiste ASRN en esa fecha.

| Archivo | Qué es |
|---|---|
| `ASRN_Calvario_2026_en.pdf` | **El artículo** en inglés (el que lee la comunidad de IA), con un resumen en español |
| `ASRN_Calvario_2026_es.pdf` | El mismo artículo en español |
| `ASRN_Calvario_2026_en.tex`, `ASRN_Calvario_2026_es.tex`, `seccion_citas_*.tex`, `referencias.bib` | Las fuentes en LaTeX |
| `figuras/en/`, `figuras/es/` | Las figuras (PDF), en inglés y en español |
| `datos/experimento_citas.json` | Los números del experimento sintético de citas (sección 3.5 del artículo) |
| `hacer_figuras.py` | Dibuja las figuras con los mismos números de `archive_v89/resultados/` (las corridas de v89) |
| `zenodo.json` | Los datos para llenar el formulario de Zenodo (título, resumen, palabras clave, licencia) |

## Qué dice el artículo

1. **El problema**: la atención de los Transformers tarda al cuadrado del largo del texto (medido: exponente 1.90); los
   modelos lineales (Mamba-2, RWKV-7) no tienen ese costo pero no pueden copiar trozos exactos de muy atrás.
2. **La arquitectura**, con todas las fórmulas: búsqueda con hash aprendido, el **reloj de tiempo propio**, la
   **intensidad de Hawkes** por grupos de piezas, la **racha** y la **respuesta no monótona** de la puerta, el escaneo
   asociativo y la complejidad.
3. **Los aportes**, uno por uno y con precisión (sección 1).
4. **Los resultados** con sus figuras: velocidad de una capa, velocidad de entrenamiento, copia, WikiText-103, el
   experimento de citas (la puerta aprende sola cuándo parar) y la historia de velocidad.
5. **Trabajo relacionado, limitaciones**, cómo reproducirlo y quién hizo qué.

## Cómo publicarlo en Zenodo (unos 15 minutos)

1. **Crea una cuenta** en [zenodo.org](https://zenodo.org). Recomendado: crea también un
   [ORCID](https://orcid.org) (gratis): es el identificador de investigador que liga tus publicaciones a tu nombre.
2. **Haz público el código.** El repositorio de GitHub hoy es privado; para que el artículo respalde tu trabajo, la
   gente tiene que poder ver el código. Dos opciones (mejor las dos):
   - En GitHub: **Settings → General → Change repository visibility → Public**.
   - En Zenodo: sube también el ZIP del repositorio (**Code → Download ZIP** en GitHub) en la misma publicación. Así la
     fecha del código queda registrada junto con el artículo.
3. En Zenodo: **New upload**. Sube `ASRN_Calvario_2026_en.pdf`, `ASRN_Calvario_2026_es.pdf` y el ZIP.
4. **Reserve DOI** (botón en el formulario): Zenodo te da el DOI antes de publicar. Si quieres que aparezca impreso en el
   PDF, pásamelo y lo pongo (`\def\zenododoi{...}` al principio de cada `.tex`), o hazlo tú y vuelve a compilar.
5. Llena el formulario con lo que está en `zenodo.json`:
   - **Resource type**: Publication → Preprint.
   - **Title**, **Description** (el resumen), **Keywords**: copia de `zenodo.json`.
   - **Creators**: Calvario, Alexis (con tu ORCID si lo tienes).
   - **License**: Creative Commons Attribution 4.0 (CC BY 4.0).
   - **Related works**: el enlace del repositorio de GitHub ("is supplemented by", software).
6. **Publish**. Desde ese momento hay un DOI permanente. Si después mejoras el artículo, sube una **nueva versión**
   en el mismo registro: las versiones quedan enlazadas y la primera fecha se conserva.

## Qué protege y qué no

- **Sí**: deja una constancia pública, fechada y permanente de que tú describiste ASRN, el reloj de tiempo propio y la
  puerta con Hawkes y racha. Es citable (cualquiera que use o compare ASRN debe citarte), y la licencia CC BY 4.0 obliga
  a darte crédito a quien reutilice el texto o las figuras.
- **No es una patente**: no impide que otros usen las ideas. El código ya tiene licencia Apache 2.0, que permite usarlo,
  incluso con fines comerciales, siempre que se conserve el aviso de autoría. Si algún día quisieras patentar algo de
  ASRN, publicar cuenta como divulgación pública y puede afectar ese derecho: consúltalo con un abogado de propiedad
  industrial **antes** de publicar.
- **Sobre "ser el primero"**: el artículo dice "hasta donde sabemos" y nombra con precisión qué es nuevo y qué ya
  existía (Mamba y RWKV también usan olvidos que dependen de los datos; los procesos de Hawkes ya se han usado con redes
  neuronales para modelar eventos). Lo nuevo de ASRN es **cómo** se combinan: un solo reloj de tiempo propio que gobierna
  a la vez la búsqueda y una intensidad de Hawkes sobre grupos de piezas repetidos, leída por la puerta de copia con una
  respuesta no monótona aprendida. Un reclamo preciso y fechado es lo que de verdad protege la autoría; uno exagerado
  ("el primero en todo") sería fácil de refutar y le quitaría credibilidad al trabajo.
- **Las cifras son honestas**: el artículo dice dónde gana ASRN (velocidad con textos largos, copia, generalización a
  textos más largos) y dónde no (RWKV-7 predice mejor el texto; con textos cortos el Transformer es más rápido). Eso es
  lo que hace que un revisor lo tome en serio.

## Volver a generarlo

```bash
python articulo/hacer_figuras.py                 # las figuras (necesita matplotlib; el diagrama, Playwright)
cd articulo && latexmk -pdf ASRN_Calvario_2026_en.tex && latexmk -pdf ASRN_Calvario_2026_es.tex
```

Si no tienes LaTeX instalado: sube la carpeta `articulo/` a [Overleaf](https://www.overleaf.com) y compila ahí.
