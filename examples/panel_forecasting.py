"""
Example: Panel forecasting with PanelForecaster

A panel is a set of related time series, for example daily sales of several
products in several stores. Series in a panel share patterns: the same weekly
cycle, the same promotion effect, similar levels inside a product category.

``PanelForecaster`` pools all series into one table and fits one TabPFN model
per forecast step (direct forecasting). Each training row is one
(series, forecast origin) pair. Its features are lags, rolling means and
same-season means taken at the origin, calendar features, known covariates
(here: ``promo``) and static columns (here: ``store`` and ``category``).
Because every series contributes rows, a series with a short history can
borrow what the model learned from the others.

This example:
1. builds a synthetic retail panel (24 series, some with a short history,
   a promotion effect shared by all series);
2. forecasts the last 28 days with the panel model and with the stock
   per-series TabPFN-TS adapter (one fit per series, default features);
3. compares both with a seasonal-naive baseline (MASE and weighted quantile
   loss) and saves a plot of a few series.

A GPU is strongly recommended.
"""

import numpy as np
import pandas as pd

from tabpfn_time_series.panel import (
    PanelConfig,
    PanelFeaturizer,
    PanelForecaster,
    PanelSpec,
)

HORIZON = 28
SEASON = 7
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def make_retail_panel(
    n_stores: int = 4,
    n_products: int = 6,
    n_days: int = 400,
    seed: int = 0,
) -> pd.DataFrame:
    """Daily sales counts for every (store, product) pair.

    - level: depends on the product category and the store size;
    - weekly cycle: weekend peak, stronger in "mall" stores;
    - yearly cycle: a mild summer bump;
    - promo (known in advance): multiplies demand by 1.8 for every series;
    - one product per store was launched recently (only ~60 days of history).
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    dow = dates.dayofweek.to_numpy()
    doy = dates.dayofyear.to_numpy()
    categories = ["dairy", "bakery", "drinks"]

    rows = []
    for s in range(n_stores):
        store_type = "mall" if s % 2 == 0 else "street"
        store_size = 1.0 + 0.5 * s
        weekend_lift = 1.6 if store_type == "mall" else 1.2
        for p in range(n_products):
            category = categories[p % len(categories)]
            base = {"dairy": 20.0, "bakery": 12.0, "drinks": 8.0}[category]
            level = base * store_size * rng.uniform(0.7, 1.3)
            weekly = np.where(dow >= 5, weekend_lift, 1.0)
            yearly = 1.0 + 0.15 * np.sin(2 * np.pi * (doy - 100) / 365.25)
            promo = (rng.random(n_days) < 0.12).astype(int)
            mean = level * weekly * yearly * np.where(promo == 1, 1.8, 1.0)
            sales = rng.poisson(mean).astype(float)

            start = n_days - 60 - HORIZON if p == n_products - 1 else 0
            rows.append(
                pd.DataFrame(
                    {
                        "item_id": f"store{s}_product{p}",
                        "timestamp": dates[start:],
                        "target": sales[start:],
                        "promo": promo[start:],
                        "store": f"store{s}_{store_type}",
                        "category": category,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def split_last_window(df: pd.DataFrame, horizon: int):
    """Hold out the last `horizon` days of every series.

    Returns the context (history), the future frame (known covariates only,
    no target) and the true future values.
    """
    df = df.sort_values(["item_id", "timestamp"])
    steps_from_end = df.groupby("item_id").cumcount(ascending=False)
    is_future = steps_from_end < horizon
    context_df = df[~is_future].reset_index(drop=True)
    truth = df[is_future].reset_index(drop=True)
    future_df = truth[["item_id", "timestamp", "promo"]]
    return context_df, future_df, truth


def seasonal_naive(context_df: pd.DataFrame, horizon: int, season: int):
    """Repeat the last observed week (the usual simple baseline)."""
    out = []
    for item, g in context_df.groupby("item_id", sort=False):
        last_season = g["target"].to_numpy()[-season:]
        reps = int(np.ceil(horizon / season))
        out.append(
            pd.DataFrame(
                {
                    "item_id": item,
                    "lead": np.arange(1, horizon + 1),
                    "predictions": np.tile(last_season, reps)[:horizon],
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def scores(pred: pd.DataFrame, truth: pd.DataFrame, context_df: pd.DataFrame):
    """MASE of the median and weighted quantile loss (WQL), over all series.

    MASE divides each series' mean absolute error by the mean absolute
    error of the seasonal-naive forecast inside the context (so 1.0 means
    "as good as repeating last week"). WQL is the quantile (pinball) loss
    summed over all series and quantiles, divided by the sum of |target|.
    """
    truth = truth.assign(lead=truth.groupby("item_id").cumcount() + 1)
    cols = ["item_id", "lead", "predictions"] + [
        c for c in map(str, QUANTILES) if c in pred
    ]
    m = truth.merge(pred[cols], on=["item_id", "lead"], how="left")

    mase = []
    for item, g in m.groupby("item_id"):
        hist = context_df.loc[context_df["item_id"] == item, "target"].to_numpy()
        scale = np.mean(np.abs(hist[SEASON:] - hist[:-SEASON]))
        mae = np.mean(np.abs(g["target"] - g["predictions"]))
        mase.append(mae / max(scale, 1e-8))

    wql = np.nan
    if all(str(q) in m for q in QUANTILES):
        y = m["target"].to_numpy()
        loss = 0.0
        for q in QUANTILES:
            diff = y - m[str(q)].to_numpy()
            loss += np.sum(np.maximum(q * diff, (q - 1) * diff))
        wql = 2 * loss / len(QUANTILES) / np.sum(np.abs(y))
    return float(np.mean(mase)), float(wql)


def plot(context_df, truth, preds: dict, items, path="panel_forecasting.png"):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed: skipping the plot)")
        return
    fig, axes = plt.subplots(len(items), 1, figsize=(10, 2.6 * len(items)))
    for ax, item in zip(np.atleast_1d(axes), items):
        hist = context_df[context_df["item_id"] == item].tail(8 * SEASON)
        fut = truth[truth["item_id"] == item]
        ax.plot(hist["timestamp"], hist["target"], color="black", lw=1)
        ax.plot(fut["timestamp"], fut["target"], color="black", lw=1, ls="--")
        for name, p in preds.items():
            p = p[p["item_id"] == item]
            ax.plot(fut["timestamp"].to_numpy(), p["predictions"], label=name)
            if "0.1" in p and name == "panel":
                ax.fill_between(
                    fut["timestamp"].to_numpy(), p["0.1"], p["0.9"], alpha=0.2
                )
        ax.set_title(item)
    np.atleast_1d(axes)[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"  ✓ Plot saved to {path}")


def main():
    print("\n" + "=" * 70)
    print("  🛒 Example: Panel forecasting with PanelForecaster")
    print("=" * 70)

    # Step 1: data
    print("\n📊 [Step 1/4] Building a synthetic retail panel")
    print("-" * 70)
    df = make_retail_panel()
    context_df, future_df, truth = split_last_window(df, HORIZON)
    lengths = context_df.groupby("item_id").size()
    print(f"  ✓ {lengths.size} series, context length {lengths.min()}-{lengths.max()}")
    print(f"  ✓ Horizon: {HORIZON} days; known covariate: promo")

    print("\n🗂️  [Step 2/4] Describing the panel")
    print("-" * 70)
    # Step 2: describe the panel. Columns not given here are inferred:
    # constant within a series -> static, present in future_df -> known,
    # otherwise past-only. We set them explicitly for clarity.
    spec = PanelSpec(
        id_col="item_id",
        timestamp_col="timestamp",
        target_cols=["target"],
        horizon=HORIZON,
        known_covariates=["promo"],
        static_cols=["store", "category"],
    )
    print("  ✓ static: store, category; known: promo")

    # Step 3: forecast
    print("\n🧠 [Step 3/4] Forecasting")
    print("-" * 70)
    forecaster = PanelForecaster(
        tabpfn_model_config={},  # TabPFNRegressor kwargs; {} = package defaults
        featurizer=PanelFeaturizer(PanelConfig(round_integers=True)),
    )
    panel_pred = forecaster.predict_df(context_df, future_df, spec, QUANTILES)
    print(f"  ✓ Panel model: {forecaster.last_stats['seconds']:.0f} s")

    # Same forecaster, stock TabPFN-TS adapter (one fit per series).
    stock_pred = forecaster.predict_df(
        context_df, future_df, spec, QUANTILES, arm="vanilla"
    )
    print(f"  ✓ Per-series TabPFN-TS: {forecaster.last_stats['seconds']:.0f} s")

    naive_pred = seasonal_naive(context_df, HORIZON, SEASON)

    # Step 4: evaluate
    print("\n📈 [Step 4/4] Scores on the held-out 28 days (lower is better)")
    print("-" * 70)
    new_items = lengths[lengths < 100].index
    print(f"  {'method':<24}{'MASE':>8}{'WQL':>8}{'MASE (new)':>12}")
    for name, pred in [
        ("panel (PanelForecaster)", panel_pred),
        ("per-series TabPFN-TS", stock_pred),
        ("seasonal naive", naive_pred),
    ]:
        mase, wql = scores(pred, truth, context_df)
        mase_new, _ = scores(
            pred[pred["item_id"].isin(new_items)],
            truth[truth["item_id"].isin(new_items)],
            context_df,
        )
        print(f"  {name:<24}{mase:>8.3f}{wql:>8.3f}{mase_new:>12.3f}")
    print("  (new = the recently launched products, ~60 days of history)")

    plot(
        context_df,
        truth,
        {"panel": panel_pred, "per-series": stock_pred},
        items=["store0_product0", "store1_product5"],
    )
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
