"""Steps 1 to 3: inspect the data, look at it, write the prediction contract.

Open with:  marimo edit ml_pipeline/01_eda.py
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import sys
    import warnings
    from pathlib import Path

    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(Path(__file__).parent))

    import marimo as mo
    import matplotlib
    import numpy as np
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import guard

    return Path, guard, json, mo, np, pd, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Step 1 to 3: earnings call stress, before any model

        The question: does how stressed a CEO sounds predict the stock's move after
        the call? This notebook inspects the data, looks at it, and writes the
        prediction contract. **No model is trained here.**
        """
    )
    return


@app.cell
def _(pd):
    df = pd.read_csv("ml_pipeline/dataset.csv", parse_dates=["call_date"])
    META = {"call_id", "ticker", "call_date", "timing", "event_day", "beta"}
    FEATURES = [
        c for c in df.columns if c not in META and not c.startswith("car_")
    ]
    TARGET = "car_0_1"
    df.shape, len(FEATURES)
    return FEATURES, META, TARGET, df


@app.cell
def _(mo):
    mo.md("## Step 1: data inspection")
    return


@app.cell
def _(TARGET, df, guard):
    # Writes ml_pipeline/data_profile.json. Everything downstream reads that file
    # rather than re-deriving facts from the data.
    profile = guard.profile(
        df, target=TARGET, time_col="call_date", state_dir="ml_pipeline"
    )
    profile["shape"], profile["traits"]
    return (profile,)


@app.cell
def _(mo, profile):
    mo.md(
        f"""
        **{profile['shape']['n_rows']} rows, {profile['shape']['n_cols']} columns.**
        Features outnumber observations by roughly six to one, which is the single
        fact that governs every decision below.

        Constant columns: `{profile['constant_columns']}`. Whisper normalises
        repeated words away, so that feature is identically zero and must go.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        """
        ### The profiler's "leakage suspects" are an artifact

        `data_profile.json` flags four features at |r| of 0.95 to 0.98. Two reasons
        that is not leakage.
        """
    )
    return


@app.cell
def _(TARGET, df, np, pd):
    # Reason 1: with 6 distinct float targets in 6 rows the profiler called the
    # task multiclass, and its leakage check factorizes a non-regression target
    # into integer codes. Here those codes are just calendar order.
    _codes = pd.Series(pd.factorize(df[TARGET])[0]).astype(float)
    comparison = pd.DataFrame(
        {
            "vs factorized codes": [
                abs(np.corrcoef(df[c].astype(float), _codes)[0, 1])
                for c in ["f0_median_st", "f0_iqr_st", "words_per_min_speaking", "negation_rate"]
            ],
            "vs the real return": [
                abs(np.corrcoef(df[c].astype(float), df[TARGET].astype(float))[0, 1])
                for c in ["f0_median_st", "f0_iqr_st", "words_per_min_speaking", "negation_rate"]
            ],
        },
        index=["f0_median_st", "f0_iqr_st", "words_per_min_speaking", "negation_rate"],
    ).round(2)
    comparison
    return (comparison,)


@app.cell
def _(FEATURES, TARGET, df, np):
    # Reason 2: permute the outcome, keep the real feature structure, and ask how
    # large a correlation this feature set produces against a target it cannot
    # possibly relate to.
    _X = df[FEATURES].select_dtypes("number")
    _X = _X.loc[:, _X.std() > 0]
    _y = df[TARGET].to_numpy(float)

    def _max_abs_corr(target):
        return np.nanmax(
            np.abs([np.corrcoef(_X[c].to_numpy(float), target)[0, 1] for c in _X.columns])
        )

    observed = _max_abs_corr(_y)
    _rng = np.random.default_rng(0)
    null = np.array([_max_abs_corr(_rng.permutation(_y)) for _ in range(4000)])
    p_value = float((null >= observed).mean())
    observed, float(np.median(null)), p_value
    return null, observed, p_value


@app.cell
def _(guard, mo, np, null, observed, p_value, plt):
    _f, _ax = plt.subplots(figsize=(8, 4.2))
    _ax.hist(null, bins=40, color="#8094a9", alpha=0.85, label="shuffled outcome")
    _ax.axvline(observed, color="#f4607d", lw=2.4, label=f"observed = {observed:.2f}")
    _ax.set_xlabel("maximum |correlation| between any feature and the outcome")
    _ax.set_ylabel("permutations")
    _ax.set_title("With n=6, near-perfect correlations appear from pure noise")
    _ax.legend()
    _ax.spines[["top", "right"]].set_visible(False)
    guard.fig(
        2,
        "spurious_correlation_null",
        _f,
        f"Largest |correlation| is typically {np.median(null):.2f} under a shuffled "
        f"outcome; the observed {observed:.2f} sits at p={p_value:.2f}. The flagged "
        "suspects are small-sample artifacts, not leakage.",
        state_dir="ml_pipeline",
    )
    mo.md(f"Observed max |r| = **{observed:.2f}**, permutation p = **{p_value:.2f}**.")
    return


@app.cell
def _(mo):
    mo.md("## Step 2: EDA figures")
    return


@app.cell
def _(TARGET, df, guard):
    figure_paths = guard.eda_figures(
        df, target=TARGET, time_col="call_date", state_dir="ml_pipeline"
    )
    [p.name for p in figure_paths]
    return (figure_paths,)


@app.cell
def _(mo):
    mo.md(
        """
        ## Step 3: the prediction contract

        Written for the real study, not for these six synthetic rows. The full
        contract is in `ml_pipeline/PIPELINE.md`.

        | field | value |
        |---|---|
        | target | `car_0_1`, market-model CAR over the event day and the next |
        | unit | one earnings call |
        | prediction time | the moment the call ends |
        | metric | Spearman rank correlation, permutation CI |
        | split | chronological, test read once |

        ### Why this cannot be trained yet

        6 rows against 37 features. A chronological split leaves about 4 train,
        1 validation, 1 test. A single test row yields a metric with no meaning.
        The audio is also text-to-speech with arbitrarily assigned tickers, so any
        relationship would be fabricated by construction.
        """
    )
    return


if __name__ == "__main__":
    app.run()
