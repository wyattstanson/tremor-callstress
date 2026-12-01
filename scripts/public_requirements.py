"""Print the `public` extra from pyproject.toml, one requirement per line.

The deploy image installs exactly these and nothing else. It does not run
`pip install ".[public]"`, because an extra adds to a project's base
dependencies rather than replacing them: that command installed torch,
transformers, faster-whisper and librosa as well, which is the three
gigabytes the hosted build exists to avoid. It was found on the live Render
service, where /api/health reported every model present and took 22 seconds
to import them.

    python scripts/public_requirements.py > requirements-public.txt
"""
from __future__ import annotations

import sys
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def public_requirements(pyproject: Path = PYPROJECT) -> list[str]:
    """The `public` extra, in file order. Raises if it is missing or empty."""
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    extras = data.get("project", {}).get("optional-dependencies", {})
    reqs = extras.get("public")
    if not reqs:
        raise SystemExit(f"no `public` extra in {pyproject}; the image would install nothing")
    return [str(r).strip() for r in reqs if str(r).strip()]


def main() -> int:
    sys.stdout.write("\n".join(public_requirements()) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
