"""Convert the session sources in src/ to executed notebooks in sessions/.

Each source file is plain text. Cells are separated by marker lines:

    #%% md        a Markdown cell
    #%% code      a code cell
    #%% code hide a code cell whose input is collapsed on the website

Usage:
    python scripts/build_notebooks.py            # all sessions
    python scripts/build_notebooks.py 03 04      # selected sessions
    python scripts/build_notebooks.py --no-exec  # convert only
"""

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "src", ROOT / "sessions"


def parse(text: str):
    cells, kind, buf, tags = [], None, [], []

    def flush():
        if kind is None:
            return
        body = "\n".join(buf).strip("\n")
        if kind == "md":
            cells.append(nbformat.v4.new_markdown_cell(body))
        else:
            c = nbformat.v4.new_code_cell(body)
            if tags:
                c.metadata["tags"] = list(tags)
            cells.append(c)

    for line in text.splitlines():
        if line.startswith("#%% "):
            flush()
            parts = line[4:].split()
            kind, tags, buf = parts[0], [("hide-input" if p == "hide" else p) for p in parts[1:]], []
        else:
            buf.append(line)
    flush()
    return cells


def build(path: Path, execute: bool = True):
    nb = nbformat.v4.new_notebook()
    nb.cells = parse(path.read_text())
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    out = OUT / (path.stem + ".ipynb")
    if execute:
        t0 = time.time()
        NotebookClient(nb, timeout=3600, kernel_name="python3",
                       resources={"metadata": {"path": str(OUT)}}).execute()
        print(f"{path.stem}: executed in {time.time() - t0:.0f}s")
    nbformat.write(nb, out)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    execute = "--no-exec" not in sys.argv
    OUT.mkdir(exist_ok=True)
    for p in sorted(SRC.glob("*.nb")):
        if not args or any(p.stem.startswith(a) for a in args):
            build(p, execute)
