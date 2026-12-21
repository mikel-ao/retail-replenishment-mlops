# Memoria del curso

Memoria del curso (diciembre de 2026). Describe la versión con percentil 0,833; los resultados vigentes están
en el [README del repositorio](../../README.md).

- `memoria.tex`: fuente LaTeX; `memoria.pdf`: la memoria compilada.
- `figuras_resultados.py`: genera `fig/wape_lotes.pdf`, `fig/costes.pdf`, `fig/dif_benchmark.pdf` y
  `resultados.tex` (las cifras que usa `memoria.tex`) a partir de los CSV exportados de Postgres.
- `fig/`: figuras de la memoria; `capturas/`: capturas de pantalla de las herramientas.

Los resultados que describe la memoria (percentil 0,833) están archivados en
[`docs/export/v1_p0833/`](../export/v1_p0833/). `figuras_resultados.py` lee `docs/export/`, que ya contiene la
ejecución con percentil 0,65: ejecutado tal cual, no reproduce las figuras ni las cifras de la memoria.
