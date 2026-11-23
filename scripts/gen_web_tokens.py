"""Generate web/app/tokens.css from the Tremor design tokens.

The web app, the HTML report and the study all read one token source
(`callstress/tremor.py`, itself built from the Tremor design system's
tokens.json). Generating rather than retyping is what stops the platform
drifting from the report it sits beside.

Run after changing tokens:

    python scripts/gen_web_tokens.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from callstress import tremor  # noqa: E402

TARGET = ROOT / "web" / "app" / "tokens.css"

HEADER = """/* GENERATED from callstress/tremor.py - do not edit by hand.
   Regenerate:  python scripts/gen_web_tokens.py

   The web app and the HTML report read the same tokens from the same tested
   source, so the platform cannot drift from the design system or from the
   report it sits beside. */

"""


def main() -> int:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(HEADER + tremor.css_variables() + "\n", encoding="utf-8")
    print(f"wrote {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
