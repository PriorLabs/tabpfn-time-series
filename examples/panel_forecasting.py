"""
Example: Panel forecasting with PanelForecaster on real store data

A panel is a set of related time series, for example the weekly number of
transactions in several shops of the same chain. Series in a panel share
patterns: the same holiday peaks, the same trend, similar levels for shops of
the same type.

``PanelForecaster`` pools all series into one table and fits one TabPFN model
per forecast step (direct forecasting). Each training row is one
(series, forecast origin) pair. Its features are lags, rolling means and
same-season means taken at the origin, calendar features, covariates and
static columns (here: city, state, store type and cluster). Because every
series contributes rows, each forecast can use what the model learned from
the other shops.

Data: ``favorita_transactions_1W`` from fev-bench (Corporación Favorita,
Ecuador): weekly transactions of 51 shops, 240 weeks, with the oil price as a
past-only covariate. We use a few shops only, so the example runs in a few
minutes.

This example:
1. loads the data and keeps a few shops;
2. forecasts the last 13 weeks in several rolling windows with the panel
   model and with the stock per-series TabPFN-TS adapter (one fit per series);
3. compares both with a naive baseline (repeat the last week) using MASE and
   weighted quantile loss, and saves a plot of a few shops.

A GPU is strongly recommended.
"""

import numpy as np
import pandas as pd
from datasets import load_dataset

from tabpfn_time_series.panel import PanelForecaster, PanelSpec

DATASET = "favorita_transactions_1W"
TARGET = "transactions"
STATIC_COLS = ["city", "state", "type", "cluster"]
HORIZON = 13  # weeks, as in fev-bench
N_WINDOWS = 3  # rolling evaluation windows at the end of the data
N_SERIES = 10  # number of shops kept
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_panel(n_series: int = N_SERIES, seed: int = 0) -> pd.DataFrame:
    """Load the fev-bench dataset as a long table (one row per shop and week)."""
    ds = load_dataset("autogluon/fev_datasets", DATASET, split="train")
    wide = ds.to_pandas()
    rng = np.random.default_rng(seed)
    keep = rng.choice(wide["id"].to_numpy(), size=n_series, replace=False)
    wide = wide[wide["id"].isin(keep)]
    df = wide.explode(["timestamp", TARGET, "oil_price"], ignore_index=True)
    df = df.rename(columns={"id": "item_id"})
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df[TARGET] = df[TARGET].astype(float)
    df["oil_price"] = df["oil_price"].astype(float)
    df["cluster"] = df["cluster"].astype(int).astype(str)
    cols = ["item_id", "timestamp", TARGET, "oil_price", *STATIC_COLS]
    return df[cols].sort_values(["item_id", "timestamp"], ignore_index=True)


def split_at(df: pd.DataFrame, steps_before_end: int, horizon: int):
    """Cut every series `steps_before_end` steps before its end.

    Returns the context (history), the future frame (no target, no past-only
    covariate) and the true values of the next `horizon` steps.
    """
    steps_from_end = df.groupby("item_id").cumcount(ascending=False)
    context_df = df[steps_from_end >= steps_before_end].reset_index(drop=True)
    is_future = (steps_from_end < steps_before_end) & (
        steps_from_end >= steps_before_end - horizon
    )
    truth = df[is_future].reset_index(drop=True)
    future_df = truth[["item_id", "timestamp"]]
    return context_df, future_df, truth


def naive(context_df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Repeat the last observed value (the usual baseline for weekly data)."""
    last = context_df.groupby("item_id")[TARGET].last()
    return pd.DataFrame(
        {
            "item_id": np.repeat(last.index.to_numpy(), horizon),
            "lead": np.tile(np.arange(1, horizon + 1), len(last)),
            "predictions": np.repeat(last.to_numpy(), horizon),
        }
    )


def window_errors(pred, truth, context_df) -> pd.DataFrame:
    """Per-series errors for one window.

    MASE: mean absolute error of the median, divided by the mean absolute
    error of "repeat the last value" inside the context (1.0 = as good as the
    naive forecast). Quantile loss is kept as a sum, so it can be pooled.
    """
    truth = truth.assign(lead=truth.groupby("item_id").cumcount() + 1)
    qcols = [c for c in map(str, QUANTILES) if c in pred]
    m = truth.merge(
        pred[["item_id", "lead", "predictions", *qcols]], on=["item_id", "lead"]
    )
    rows = []
    for item, g in m.groupby("item_id"):
        hist = context_df.loc[context_df["item_id"] == item, TARGET].to_numpy()
        scale = np.mean(np.abs(np.diff(hist)))
        y = g[TARGET].to_numpy()
        row = {
            "item_id": item,
            "mase": np.mean(np.abs(y - g["predictions"])) / max(scale, 1e-8),
            "abs_y": np.sum(np.abs(y)),
            "qloss": np.nan,
        }
        if len(qcols) == len(QUANTILES):
            loss = 0.0
            for q in QUANTILES:
                diff = y - g[str(q)].to_numpy()
                loss += np.sum(np.maximum(q * diff, (q - 1) * diff))
            row["qloss"] = loss
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(errors: pd.DataFrame) -> tuple[float, float]:
    """Mean MASE over (series, window) and WQL = 2 * pinball / |Q| / sum |y|."""
    wql = 2 * errors["qloss"].sum(min_count=len(errors)) / len(QUANTILES)
    wql /= errors["abs_y"].sum()
    return float(errors["mase"].mean()), float(wql)


def plot(df, preds: dict, items, path="panel_forecasting.png"):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed: skipping the plot)")
        return
    fig, axes = plt.subplots(len(items), 1, figsize=(10, 2.8 * len(items)))
    for ax, item in zip(np.atleast_1d(axes), items):
        s = df[df["item_id"] == item].tail(60)
        ax.plot(s["timestamp"], s[TARGET], color="black", lw=1, label="actual")
        for name, p in preds.items():
            p = p[p["item_id"] == item]
            ax.plot(p["timestamp"], p["predictions"], label=name)
            if "0.1" in p and name == "panel":
                ax.fill_between(p["timestamp"], p["0.1"], p["0.9"], alpha=0.2)
        ax.set_title(f"shop {item}")
    np.atleast_1d(axes)[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"  ✓ Plot saved to {path}")


def main(n_series: int = N_SERIES, n_windows: int = N_WINDOWS, seed: int = 0):
    print("\n" + "=" * 70)
    print("  🛒 Example: Panel forecasting with PanelForecaster (fev-bench data)")
    print("=" * 70)

    # Step 1: data
    print(f"\n📊 [Step 1/4] Loading {DATASET}")
    print("-" * 70)
    df = load_panel(n_series, seed)
    print(
        f"  ✓ {df['item_id'].nunique()} shops, {df.groupby('item_id').size().max()} weeks"
    )
    print(f"  ✓ Horizon: {HORIZON} weeks, {n_windows} rolling windows")

    # Step 2: describe the panel. Columns not given here are inferred:
    # constant within a series -> static, present in future_df -> known,
    # otherwise past-only. We set them explicitly for clarity.
    print("\n🗂️  [Step 2/4] Describing the panel")
    print("-" * 70)
    spec = PanelSpec(
        id_col="item_id",
        timestamp_col="timestamp",
        target_cols=[TARGET],
        horizon=HORIZON,
        past_covariates=["oil_price"],
        known_covariates=[],
        static_cols=STATIC_COLS,
    )
    print(f"  ✓ static: {', '.join(STATIC_COLS)}; past-only: oil_price")

    # Step 3: forecast each window with the three methods
    print("\n🧠 [Step 3/4] Forecasting")
    print("-" * 70)
    forecaster = PanelForecaster(
        tabpfn_model_config={},  # TabPFNRegressor kwargs; {} = package defaults
    )
    methods = ["panel", "per-series", "naive"]
    errors = {m: [] for m in methods}
    seconds = {"panel": 0.0, "per-series": 0.0}
    last_preds = {}
    for w in range(n_windows, 0, -1):
        context_df, future_df, truth = split_at(df, w * HORIZON, HORIZON)
        preds = {
            "panel": forecaster.predict_df(context_df, future_df, spec, QUANTILES),
        }
        seconds["panel"] += forecaster.last_stats["seconds"]
        # Same forecaster, stock TabPFN-TS adapter (one fit per series).
        preds["per-series"] = forecaster.predict_df(
            context_df, future_df, spec, QUANTILES, arm="vanilla"
        )
        seconds["per-series"] += forecaster.last_stats["seconds"]
        preds["naive"] = naive(context_df, HORIZON)
        for m in methods:
            errors[m].append(window_errors(preds[m], truth, context_df))
        print(f"  ✓ window ending {truth['timestamp'].max().date()}")
        last_preds = {m: preds[m] for m in ["panel", "per-series"]}
    print(
        f"  ✓ Time: panel {seconds['panel']:.0f} s, per-series {seconds['per-series']:.0f} s"
    )

    # Step 4: evaluate
    print(f"\n📈 [Step 4/4] Scores over {n_windows} windows (lower is better)")
    print("-" * 70)
    print(f"  {'method':<24}{'MASE':>8}{'WQL':>8}")
    for m, label in [
        ("panel", "panel (PanelForecaster)"),
        ("per-series", "per-series TabPFN-TS"),
        ("naive", "naive (last value)"),
    ]:
        mase, wql = summarise(pd.concat(errors[m]))
        wql_txt = f"{wql:>8.3f}" if np.isfinite(wql) else f"{'-':>8}"
        print(f"  {label:<24}{mase:>8.3f}{wql_txt}")

    plot(df, last_preds, items=sorted(df["item_id"].unique())[:2])
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
