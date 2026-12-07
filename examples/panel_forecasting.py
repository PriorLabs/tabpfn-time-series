"""
Panel forecasting with PanelForecaster.

A panel is a set of related series, here the weekly transactions of a few
shops (fev-bench ``favorita_transactions_1W``). PanelForecaster puts all
series into one table and fits one TabPFN model per forecast step, so each
shop's forecast uses what the model learned from the other shops.

We forecast the last 13 weeks in 3 rolling windows and compare the panel
model with per-series TabPFN-TS and a naive forecast (repeat the last week).
A GPU is strongly recommended.
"""

import numpy as np
import pandas as pd
from datasets import load_dataset

from tabpfn_time_series.panel import (
    PanelConfig,
    PanelFeaturizer,
    PanelForecaster,
    PanelSpec,
)

HORIZON = 13
N_WINDOWS = 3
N_SHOPS = 10
QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
STATIC_COLS = ["city", "state", "type", "cluster"]


def load_shops(n_shops: int, seed: int = 0) -> pd.DataFrame:
    """One row per (shop, week)."""
    wide = load_dataset(
        "autogluon/fev_datasets", "favorita_transactions_1W", split="train"
    ).to_pandas()
    shops = np.random.default_rng(seed).choice(wide["id"], n_shops, replace=False)
    df = wide[wide["id"].isin(shops)].explode(
        ["timestamp", "transactions", "oil_price"], ignore_index=True
    )
    df = df.rename(columns={"id": "item_id"}).astype(
        {"transactions": float, "oil_price": float, "cluster": str}
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.drop(columns="store_nbr").sort_values(["item_id", "timestamp"])


def split(df: pd.DataFrame, cutoff: int):
    """History up to `cutoff` steps before the end, and the next HORIZON steps."""
    steps_from_end = df.groupby("item_id").cumcount(ascending=False)
    context = df[steps_from_end >= cutoff]
    truth = df[(steps_from_end < cutoff) & (steps_from_end >= cutoff - HORIZON)]
    truth = truth.assign(lead=truth.groupby("item_id").cumcount() + 1)
    return context, truth


def errors(pred: pd.DataFrame, truth: pd.DataFrame, context: pd.DataFrame):
    """Per-shop MASE (scaled by the naive error in the history) and pinball loss."""
    m = truth.merge(
        pred.drop(columns=["timestamp", "target"], errors="ignore"),
        on=["item_id", "lead"],
    )
    scale = context.groupby("item_id")["transactions"].apply(
        lambda y: y.diff().abs().mean()
    )
    y = m["transactions"]
    m["mase"] = (y - m["predictions"]).abs() / m["item_id"].map(scale)
    m["pinball"] = sum(
        np.maximum(q * (y - m[str(q)]), (q - 1) * (y - m[str(q)]))
        if str(q) in m
        else np.nan
        for q in QUANTILES
    )
    return m[["item_id", "transactions", "mase", "pinball"]]


def main(n_shops: int = N_SHOPS):
    df = load_shops(n_shops)

    # What the data is. Every field is set here; None means "infer it".
    spec = PanelSpec(
        id_col="item_id",
        timestamp_col="timestamp",
        target_cols=["transactions"],
        horizon=HORIZON,
        freq="W-SUN",
        seasonality=52,  # weeks per year
        known_covariates=[],  # known in the future (e.g. promotions, holidays)
        past_covariates=["oil_price"],  # known up to the forecast start only
        static_cols=STATIC_COLS,  # constant within a series
    )

    # How to build features. These are the main settings (shown with their
    # default values); see PanelConfig for the full list.
    config = PanelConfig(
        lead_mode="direct",  # one model per forecast step
        max_short_lag=7,  # lags 1..7
        rolling_mults=(1, 4, 13),  # rolling means over 1, 4, 13 seasons
        same_season_ks=(1, 4, 8, 13),  # mean of the same week over k seasons
        target_transform="signlog",
        round_integers=False,  # round forecasts of count series
    )
    forecaster = PanelForecaster(
        tabpfn_model_config={"fit_mode": "fit_with_cache", "device": "auto"},
        featurizer=PanelFeaturizer(config),
        mode="pooled",
    )

    results = {"panel": [], "per-series": [], "naive": []}
    for w in range(N_WINDOWS, 0, -1):
        context, truth = split(df, w * HORIZON)
        future = truth[["item_id", "timestamp"]]  # known covariates would go here
        last = context.groupby("item_id")["transactions"].last()
        preds = {
            "panel": forecaster.predict_df(context, future, spec, QUANTILES),
            # Same forecaster, stock TabPFN-TS (one fit per series).
            "per-series": forecaster.predict_df(
                context, future, spec, QUANTILES, arm="vanilla"
            ),
            "naive": truth[["item_id", "lead"]].assign(
                predictions=truth["item_id"].map(last)
            ),
        }
        for name, pred in preds.items():
            results[name].append(errors(pred, truth, context))

    print(f"{n_shops} shops, {N_WINDOWS} windows of {HORIZON} weeks")
    print(f"{'method':<12}{'MASE':>8}{'WQL':>8}")
    for name, parts in results.items():
        e = pd.concat(parts)
        pinball = e["pinball"].sum(min_count=len(e))  # NaN for the naive forecast
        wql = 2 * pinball / len(QUANTILES) / e["transactions"].abs().sum()
        print(f"{name:<12}{e['mase'].mean():>8.3f}{wql:>8.3f}")


if __name__ == "__main__":
    main()
