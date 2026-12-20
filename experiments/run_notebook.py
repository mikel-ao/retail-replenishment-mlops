"""Convierte un .py con celdas `# %%` / `# %% [markdown]` en un cuaderno y lo ejecuta.

    python experiments/run_notebook.py experiments/nb05_comparativa.py notebooks/05_comparativa_modelos.ipynb

El fuente del cuaderno vive en un .py para poder revisarlo en git; el .ipynb ejecutado es el entregable.
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def to_notebook(src: str) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook()
    nb.metadata = {"kernelspec": {"display_name": "retail-mlops", "language": "python", "name": "retail-mlops"},
                   "language_info": {"name": "python"}}
    for chunk in src.split("# %%")[1:]:
        head, _, body = chunk.partition("\n")
        body = body.strip("\n")
        if head.strip() == "[markdown]":
            text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.splitlines())
            nb.cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            nb.cells.append(nbformat.v4.new_code_cell(body))
    return nb


def main(src: str, out: str, timeout: int = 7200) -> None:
    nb = to_notebook(Path(src).read_text())
    NotebookClient(nb, timeout=timeout, kernel_name="retail-mlops",
                   resources={"metadata": {"path": str(Path(out).parent)}}).execute()
    nbformat.write(nb, out)
    print(f"{out}: {len(nb.cells)} celdas ejecutadas")


if __name__ == "__main__":
    main(*sys.argv[1:3])
