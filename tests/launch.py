"""
How a test runs a pipeline stage or a comparison script, named by its file
("csv2csv.py", "compare_graphs.py"), the way the README does: a stage as
`python3 -m corpus_network.<stage>`, a comparison script by its path in
`scripts/`; and how it imports a corpus-local module such as an annotation
adapter, which lives in its corpus directory rather than on the import path.
"""
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE = REPO_ROOT / "src" / "corpus_network"
SCRIPTS = REPO_ROOT / "scripts"


def script_path(script: str) -> Path:
    """The file behind ``script``: a stage module or a comparison script."""
    for folder in (PACKAGE, SCRIPTS):
        if (folder / script).is_file():
            return folder / script
    raise FileNotFoundError(f"{script} is in neither {PACKAGE} nor {SCRIPTS}")


def command(script: str) -> list[str]:
    """The command line that runs ``script``, before its arguments."""
    found = script_path(script)
    if found.parent == PACKAGE:
        return [sys.executable, "-m", f"corpus_network.{found.stem}"]
    return [sys.executable, str(found)]


def load_module(path: Path):
    """Import the module at ``path``, under its file stem."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
