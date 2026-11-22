"""Split one batched Alexandria transcript response into per-call JSON files.

    python scripts/split_transcript_batch.py <response.json> TICKER:KEY [TICKER:KEY ...]

The request order is the response order, so the positional arguments name the
results in sequence.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DEST = Path("data/transcripts")


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    payload = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    requested = [a.split(":", 1) for a in argv[2:]]
    results = payload["data"]["alexandria"]
    if len(results) != len(requested):
        print(f"WARNING: {len(results)} results for {len(requested)} requested names")

    DEST.mkdir(parents=True, exist_ok=True)
    saved = 0
    for (ticker, key), res in zip(requested, results):
        if res.get("error"):
            print(f"  FAIL {ticker} {key}: {res['error']}")
            continue
        rec = res.get("data")
        if isinstance(rec, list):
            rec = rec[0] if rec else None
        if not rec or "transcript" not in rec:
            print(f"  FAIL {ticker} {key}: no transcript payload")
            continue
        rec["_meta"] = {"provider": "fiscal-ai", "ticker": ticker, "eventKey": key}
        out = DEST / f"{ticker.lower()}_{key}.json"
        out.write_text(json.dumps(rec), encoding="utf-8")
        ev = rec.get("event", {})
        print(f"  ok {out.name:22} {ev.get('eventDate','?')} "
              f"paras={len(rec['transcript']['paragraphs']):4}")
        saved += 1
    print(f"saved {saved}/{len(requested)} | credits {payload['data'].get('creditsCost')} "
          f"| total on disk {len(list(DEST.glob('*.json')))}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
