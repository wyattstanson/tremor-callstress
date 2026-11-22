"""Make the package importable without an editable install or PYTHONPATH.

Convenience for a fresh clone: `pytest -q` works straight away. An editable
install (`pip install -e .`) also works and takes precedence, since a real
entry in sys.path from the install is found before this shim appends.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
