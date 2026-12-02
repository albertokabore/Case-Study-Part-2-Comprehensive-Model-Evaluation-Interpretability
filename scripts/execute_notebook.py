"""Execute the evaluation notebook, checkpointing completed cells and printing progress."""
from pathlib import Path
import os
import time

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks" / "Case_Study_Part2_Evaluation.ipynb"
PATH = (ROOT / "reports/smoke/Case_Study_Part2_Evaluation.ipynb"
        if os.environ.get("RECSYS_SMOKE") == "1" else SOURCE)
PATH.parent.mkdir(parents=True, exist_ok=True)
notebook = nbformat.read(SOURCE, as_version=4)
started = time.monotonic()


def progress(cell, cell_index, **kwargs):
    print(f"Cell {cell_index + 1}/{len(notebook.cells)} completed "
          f"({(time.monotonic() - started) / 60:.1f} min)", flush=True)
    for output in cell.get("outputs", []):
        if output.output_type == "stream":
            print(output.text[-1800:], flush=True)
    nbformat.write(notebook, PATH)


client = NotebookClient(notebook, timeout=7200, kernel_name="python3",
                        resources={"metadata": {"path": str(ROOT)}},
                        on_cell_executed=progress)
try:
    client.execute()
finally:
    nbformat.write(notebook, PATH)
