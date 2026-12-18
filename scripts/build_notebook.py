"""Constrói e executa o notebook (Restart & Run All) → notebooks/projeto4_pinn_projetil.ipynb"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import nbformat as nbf
from nbclient import NotebookClient

import build_notebook_parts as bp

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"name": "pinn-venv", "display_name": "pinn-venv", "language": "python"}
for kind, src in bp.CELLS:
    nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
out = ROOT / "notebooks" / "projeto4_pinn_projetil.ipynb"
client = NotebookClient(nb, timeout=1800, kernel_name="pinn-venv", resources={"metadata": {"path": str(ROOT / "notebooks")}})
client.execute()
nbf.write(nb, out)
n_code = sum(c.cell_type == "code" for c in nb.cells)
print(f"Notebook executado: {n_code} células de código → {out}")
