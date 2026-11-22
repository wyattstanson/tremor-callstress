"""Assemble the modelling frame: one row per call, feature deltas plus the outcome.

Features come from out/feature_deltas.json, which `callstress analyze` writes
WITHOUT ever touching market data. The outcome is joined here, and only here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

OUT = Path("out")
DEST = Path("ml_pipeline/dataset.csv")


def build() -> pd.DataFrame:
    deltas = json.loads((OUT / "feature_deltas.json").read_text(encoding="utf-8"))
    X = pd.DataFrame.from_dict(deltas, orient="index").sort_index()
    X.index.name = "call_id"

    returns = pd.read_csv(OUT / "returns.csv", index_col="call_id")
    keep = [c for c in ("ticker", "call_date", "timing", "event_day", "beta") if c in returns]
    keep += [c for c in returns.columns if c.startswith("car_")]
    df = X.join(returns[keep], how="inner")

    df = df.reset_index()
    df["call_date"] = pd.to_datetime(df["call_date"])
    return df.sort_values("call_date").reset_index(drop=True)


if __name__ == "__main__":
    df = build()
    DEST.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DEST, index=False)
    print(f"wrote {DEST}: {df.shape[0]} rows x {df.shape[1]} columns")
    print("feature columns:", sum(1 for c in df.columns if c not in
          {"call_id","ticker","call_date","timing","event_day","beta"}
          and not c.startswith("car_")))
