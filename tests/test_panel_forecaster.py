"""PanelForecaster plumbing with a stub regressor (no TabPFN weights needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from tabpfn_time_series.panel import PanelConfig, PanelFeaturizer, PanelSpec
from tabpfn_time_series.panel.forecaster import PanelForecaster, forecast_array


class StubRegressor(BaseEstimator):
    """Predicts the mean training target; quantiles = mean + offset * (q - .5).

    With ``use_col`` it returns that column of X instead (to check row alignment).
    """

    def __init__(
        self,
        categorical_features_indices=None,
        ignore_pretraining_limits=False,
        inference_config=None,
        use_col=None,
        n_estimators=1,
    ):
        self.n_estimators = n_estimators
        self.categorical_features_indices = categorical_features_indices
        self.ignore_pretraining_limits = ignore_pretraining_limits
        self.inference_config = inference_config
        self.use_col = use_col

    def fit(self, X, y):
        self.mu_ = float(np.mean(y))
        StubRegressor.seen.append(
            {
                "n": len(y),
                "cfg": self.inference_config,
                "cats": self.categorical_features_indices,
                "cols": list(X.columns) if hasattr(X, "columns") else None,
                "dtypes": dict(X.dtypes.astype(str)) if hasattr(X, "dtypes") else None,
            }
        )
        return self

    def _out(self, X, quantiles):
        base = (
            np.full(len(X), self.mu_)
            if self.use_col is None
            else np.nan_to_num(np.asarray(X)[:, self.use_col])
        )
        return {"median": base, "quantiles": [base + (q - 0.5) for q in quantiles]}

    def predict(self, X, output_type="main", quantiles=None):
        return self._out(X, quantiles)

    def predict_batched(self, Xs, ys, Xts, output_type="main", quantiles=None):
        outs = []
        for X, y, Xt in zip(Xs, ys, Xts):
            self.fit(X, y)
            outs.append(self._out(Xt, quantiles))
        return outs


StubRegressor.seen = []


def panel_df(n=3, T=150, H=6, seed=0):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2021-01-01", periods=T, freq="D")
    ctx = pd.concat(
        [
            pd.DataFrame(
                {
                    "item_id": f"id{i}",
                    "timestamp": ts[: T - H],
                    "target": 10 * (i + 1) + rng.normal(size=T - H),
                    "promo": rng.integers(0, 2, T - H),
                    "store": f"S{i % 2}",
                }
            )
            for i in range(n)
        ],
        ignore_index=True,
    )
    fut = pd.concat(
        [
            pd.DataFrame(
                {
                    "item_id": f"id{i}",
                    "timestamp": ts[T - H :],
                    "promo": rng.integers(0, 2, H),
                }
            )
            for i in range(n)
        ],
        ignore_index=True,
    )
    return ctx, fut, PanelSpec(horizon=H)


@pytest.mark.parametrize("mode", ["pooled", "per_series"])
@pytest.mark.parametrize("lead_mode", ["feature", "direct", "bucketed"])
def test_output_layout(mode, lead_mode):
    ctx, fut, spec = panel_df()
    StubRegressor.seen = []
    f = PanelFeaturizer(
        PanelConfig(
            lead_mode=lead_mode, n_lead_buckets=2, row_budget=500, row_policy="budget"
        )
    )
    fc = PanelForecaster(model=StubRegressor(), featurizer=f, mode=mode)
    q = [0.1, 0.5, 0.9]
    out = fc.predict_df(ctx, fut, spec, q)
    H = spec.horizon
    assert out["item_id"].tolist() == [f"id{i}" for i in range(3) for _ in range(H)]
    assert out["lead"].tolist() == list(range(1, H + 1)) * 3
    arr = forecast_array(out, H, q)
    assert arr.shape == (3, 4, H) and np.isfinite(arr).all()
    assert (np.diff(arr[:, 1:, :], axis=1) > 0).all()
    # inverse transform puts each series back on its own level (10, 20, 30)
    lv = arr[:, 0, :].mean(axis=1)
    if mode == "per_series":
        np.testing.assert_allclose(lv, [10, 20, 30], rtol=0.15)
    n_fits = {"feature": 1, "direct": H, "bucketed": 2}[lead_mode] * (
        3 if mode == "per_series" else 1
    )
    assert len(StubRegressor.seen) == n_fits
    # native subsampling is requested only above the budget
    budget = 500  # same rule in pooled and per-series mode
    for s in StubRegressor.seen:
        if s["n"] > budget:
            assert s["cfg"]["SUBSAMPLE_SAMPLES"] == budget
        else:
            assert not (s["cfg"] or {}).get("SUBSAMPLE_SAMPLES")


def test_rows_align_with_test_index():
    """Predict log_scale column back through inverse_transform: rows must line up."""
    ctx, fut, spec = panel_df()
    f = PanelFeaturizer(PanelConfig(lead_mode="direct"))
    plan = f.plan(ctx, spec, fut)
    tabs = f.transform_ranges(ctx, fut, plan)
    fc = PanelForecaster(model=StubRegressor(), featurizer=f)
    out = fc.predict_df(ctx, fut, spec, [0.5], plan=plan)
    for t in tabs:
        assert (t.test_index["lead"] == t.train_meta["lead_range"][0]).all()
    assert (
        out.groupby("item_id", sort=False)["lead"].apply(list).tolist()
        == [list(range(1, 7))] * 3
    )


def test_gate_records_choice():
    ctx, fut, spec = panel_df()
    fc = PanelForecaster(model=StubRegressor(), featurizer=PanelFeaturizer(), gate=True)
    out = fc.predict_df(ctx, fut, spec, [0.1, 0.5, 0.9])
    card = fc.last_plan.gate
    assert card["choice"] in ("vanilla", "panel_pooled")
    assert set(card["backtest_sql"]) == {"vanilla", "panel_pooled"}
    assert all(np.isfinite(v) for v in card["backtest_sql"].values())
    assert len(out) == 3 * spec.horizon
    import json

    json.dumps(fc.last_plan.to_dict())


@pytest.mark.parametrize("mode", ["pooled", "per_series"])
def test_forecaster_follows_auto_direct_switch(mode):
    ctx, fut, spec = panel_df()
    StubRegressor.seen = []
    f = PanelFeaturizer(
        PanelConfig(
            max_pooled_rows=150,
            row_budget=100,
            row_policy="budget",
            lead_mode="feature",
        )
    )
    fc = PanelForecaster(model=StubRegressor(), featurizer=f, mode=mode)
    with pytest.warns(UserWarning, match="lead_mode='direct'"):
        out = fc.predict_df(ctx, fut, spec, [0.1, 0.5, 0.9])
    H = spec.horizon
    assert len(StubRegressor.seen) == H * (3 if mode == "per_series" else 1)
    assert all(s["n"] <= 150 for s in StubRegressor.seen)
    assert all(
        s["cfg"]["SUBSAMPLE_SAMPLES"] == 100 for s in StubRegressor.seen if s["n"] > 100
    )
    assert out["lead"].tolist() == list(range(1, H + 1)) * 3
    assert fc.last_plan.layout["pooled"]["effective"] == "direct"


@pytest.mark.parametrize("mode", ["pooled", "per_series"])
def test_raw_ids_statics_and_string_covariates_flagged(mode):
    """X reaching TabPFN carries raw ids / statics / string covariates (no
    encoding by us) and categorical_features_indices point at exactly those."""
    ctx, fut, spec = panel_df()
    rng = np.random.default_rng(1)
    events = np.array(["none", "Carnaval", "Navidad", None], dtype=object)
    ctx["event"] = events[rng.integers(0, 4, len(ctx))]
    fut["event"] = events[rng.integers(0, 4, len(fut))]
    ctx["size"] = ctx["item_id"].str[2:].astype(float) * 100.0  # numeric static
    StubRegressor.seen = []
    fc = PanelForecaster(model=StubRegressor(), featurizer=PanelFeaturizer(), mode=mode)
    fc.predict_df(ctx, fut, spec, [0.5])
    plan = fc.last_plan
    assert set(plan.string_covariates) == {"event", "store"}
    assert "size" in plan.static_cols
    size_col = "static_" + str(plan.static_cols.index("size"))
    assert size_col not in plan.categorical_cols
    event_col = "known_" + str(plan.known_covariates.index("event"))
    store_col = "static_" + str(plan.static_cols.index("store"))
    for s in StubRegressor.seen:
        cols, dtypes = s["cols"], s["dtypes"]
        cats = sorted(cols[i] for i in (s["cats"] or []))
        flagged = sorted(c for c in cols if c in plan.categorical_cols)
        assert cats == flagged
        assert {"series_id", event_col, store_col} <= set(cats)
        assert not any(c.startswith("static_") and c != store_col for c in cats)
        if size_col in cols:  # numeric static: present, numeric, unflagged
            assert dtypes[size_col].startswith("float") and size_col not in cats
        assert "target_id" not in cols  # single target: no target id (all NaN)
        for c in ("series_id", event_col, store_col):
            assert dtypes[c] == "object"  # raw values, not codes
        assert all(
            dtypes[c].startswith(("float", "int"))
            for c in cols
            if dtypes[c] != "object"
        )
    # raw values really are the original ones
    tab = fc.featurizer.transform(ctx, fut, plan)
    assert set(tab.X_train["series_id"]) == {"id0", "id1", "id2"}
    assert set(tab.X_train[store_col]) == {"S0", "S1"}
    assert set(tab.X_train[event_col].dropna()) <= {"none", "Carnaval", "Navidad"}


def test_estimator_rows_rule():
    c = PanelConfig()  # row_policy="split", 300K floor
    assert c.estimator_rows(2_800, 8) == 2_800
    assert c.estimator_rows(300_000, 8) == 300_000
    assert c.estimator_rows(1_000_000, 8) == 300_000
    assert c.estimator_rows(4_000_000, 8) == 500_000
    assert PanelConfig(row_policy="budget").estimator_rows(1_000_000, 8) == 300_000


@pytest.mark.parametrize("panel_features", [False, True])
def test_split_by_series(panel_features):
    """Tables above fit_max_rows are split into ceil(n / cap) fits by whole series."""
    ctx, fut, spec = panel_df(n=5)
    q = [0.1, 0.5, 0.9]
    cfg = {
        "panel_features": panel_features,
        "estimator_min_rows": 50,
        "lead_mode": "feature",
    }
    StubRegressor.seen = []
    one = PanelForecaster(
        model=StubRegressor(n_estimators=8),
        featurizer=PanelFeaturizer(PanelConfig(**cfg)),
    ).predict_df(ctx, fut, spec, q)
    total = StubRegressor.seen[0]["n"]
    assert len(StubRegressor.seen) == 1
    assert StubRegressor.seen[0]["cfg"]["SUBSAMPLE_SAMPLES"] == max(total // 8, 50)
    StubRegressor.seen = []
    cap = 2 * (total // 5)  # two series per fit -> 3 groups (2, 2, 1 series)
    fc = PanelForecaster(
        model=StubRegressor(n_estimators=8),
        featurizer=PanelFeaturizer(PanelConfig(fit_max_rows=cap, **cfg)),
    )
    out = fc.predict_df(ctx, fut, spec, q)
    assert len(StubRegressor.seen) == 3 == fc.last_stats["n_groups"]
    assert sum(s["n"] for s in StubRegressor.seen) == total
    assert all(s["n"] <= cap for s in StubRegressor.seen)
    pooled = fc.featurizer.config.include_ids
    for s in StubRegressor.seen:  # no series split across fits
        assert s["n"] % (total // 5) == 0 or not pooled
    assert out[["item_id", "lead"]].equals(one[["item_id", "lead"]])
    groups = [{d["rows"] for d in [f]} for f in fc.last_stats["fit_details"]]
    assert len(groups) == 3


def test_split_groups_never_exceed_cap():
    """ceil(rows / cap) groups can be too few for whole series: 5 equal series
    with cap just above total / 3 need 5 fits, not 3 (3 would put 2 series,
    0.4 * total rows, in one fit)."""
    ctx, fut, spec = panel_df(n=5)
    cfg = {"estimator_min_rows": 50, "lead_mode": "feature"}
    StubRegressor.seen = []
    PanelForecaster(
        model=StubRegressor(n_estimators=8),
        featurizer=PanelFeaturizer(PanelConfig(**cfg)),
    ).predict_df(ctx, fut, spec, [0.5])
    total = StubRegressor.seen[0]["n"]
    StubRegressor.seen = []
    cap = total // 3 + 1
    fc = PanelForecaster(
        model=StubRegressor(n_estimators=8),
        featurizer=PanelFeaturizer(PanelConfig(fit_max_rows=cap, **cfg)),
    )
    fc.predict_df(ctx, fut, spec, [0.5])
    assert fc.last_stats["n_groups"] == 5 == len(StubRegressor.seen)
    assert all(s["n"] <= cap for s in StubRegressor.seen)
    assert sum(s["n"] for s in StubRegressor.seen) == total


def test_vanilla_ignores_input_row_order():
    """vanilla_forecast sorts each series by time: shuffled input rows give the
    same forecasts, in lead order, as chronological input (the gate scores both
    arms against time-sorted truth)."""
    from tabpfn_time_series.panel.forecaster import vanilla_forecast

    ctx, fut, spec = panel_df()
    q = [0.1, 0.5, 0.9]
    ref = vanilla_forecast(StubRegressor(use_col=0), ctx, fut, spec, ["promo"], q)
    shuf = vanilla_forecast(
        StubRegressor(use_col=0),
        # time order shuffled within each series; series order kept
        ctx.sample(frac=1, random_state=0).sort_values("item_id", kind="stable"),
        fut.sample(frac=1, random_state=1).sort_values("item_id", kind="stable"),
        spec,
        ["promo"],
        q,
    )
    pd.testing.assert_frame_equal(ref, shuf)
    for _, g in ref.groupby("item_id"):
        assert g["timestamp"].is_monotonic_increasing


def test_target_anchored_lags_and_phase_origins():
    ctx, fut, spec = panel_df(n=2, T=120, H=6)
    spec.seasonality = 7
    f = PanelFeaturizer(PanelConfig(lag_anchor="target", origin_period="phase"))
    plan = f.plan(ctx, spec, fut)
    tab = f.transform(ctx, fut, plan)
    meta = tab.train_meta
    C = int(ctx.groupby("item_id").size().max())
    p = 7  # s * ceil(H / s)
    assert ((C - 1 - meta["origin"]) % p == 0).all()
    # each destination reached by at most one origin
    dest = pd.DataFrame({"i": meta["series"], "d": meta["origin"] + meta["lead"]})
    assert not dest.duplicated().any()
    y = np.stack(
        [g["target"].to_numpy() for _, g in ctx.groupby("item_id", sort=False)]
    )
    X = tab.X_train
    scale = np.exp(X["log_scale"].to_numpy())
    i, o, h = meta["series"], meta["origin"], meta["lead"]
    d = o + h
    for k in (1, 2, 7):
        col = f"lag_{k}" if k <= 6 else "lag_s"
        if col not in X or X[col].isna().all():
            continue
        v = X[col].to_numpy() * scale
        ok = k >= h
        np.testing.assert_allclose(v[ok], y[i[ok], d[ok] - k], rtol=1e-5)
        assert np.isnan(v[~ok]).all()  # would read after the origin
    np.testing.assert_allclose(X["last_value"].to_numpy() * scale, y[i, o], rtol=1e-5)


def test_detrend_signatures_cutoff_index_roundtrip():
    from tabpfn_time_series.panel.core import (
        SIGNATURE_COLUMNS,
        PanelEngine,
        derive_rules,
        inverse_target,
    )

    rng = np.random.default_rng(1)
    n, C, H = 3, 120, 10
    t = np.arange(C + H)
    target = np.stack(
        [50 + k * 2.0 * t + rng.normal(size=t.size) for k in range(1, n + 1)]
    )
    cfg = PanelConfig(
        panel_features=False, detrend="linear", index_anchor="cutoff", signatures=True
    )
    rules = derive_rules(C, H, 7, None, cfg)
    assert rules.guard
    eng = PanelEngine(target, C, H, rules, cfg)
    out = eng.build(None)
    back = inverse_target(
        out["y_test"], out["scale_test"], "signlog", offset=out["offset_test"]
    )
    np.testing.assert_allclose(
        back, eng.y_future[out["test_rows"][0], out["test_rows"][2] - 1], rtol=1e-9
    )
    cols = eng.columns
    ri = out["X_test"][:, cols.index("running_index")]
    np.testing.assert_array_equal(ri, np.tile(np.arange(1, H + 1), n))
    assert out["X_train"][:, cols.index("running_index")].max() == 0
    sig = out["X_train"][:, [cols.index(c) for c in SIGNATURE_COLUMNS]]
    assert np.isfinite(sig[:, [0, 1, 2, 4, 6, 7, 8, 9]]).all()
    # residuals after removing each series' own line are small
    assert np.abs(out["y_train"]).mean() < 0.05


def test_detrend_forecast_continues_each_series_trend():
    """Stub predicts ~0 residual -> forecasts follow each series' own line."""
    n, T, H = 3, 150, 6
    ts = pd.date_range("2021-01-01", periods=T, freq="D")
    slopes = [1.0, -0.5, 3.0]
    ctx = pd.concat(
        [
            pd.DataFrame(
                {
                    "item_id": f"id{i}",
                    "timestamp": ts[: T - H],
                    "target": 200 + slopes[i] * np.arange(T - H),
                }
            )
            for i in range(n)
        ],
        ignore_index=True,
    )
    fut = pd.concat(
        [
            pd.DataFrame({"item_id": f"id{i}", "timestamp": ts[T - H :]})
            for i in range(n)
        ],
        ignore_index=True,
    )
    cfg = PanelConfig(
        panel_features=False, detrend="linear", index_anchor="cutoff", signatures=True
    )
    fc = PanelForecaster(model=StubRegressor(), featurizer=PanelFeaturizer(cfg))
    out = fc.predict_df(ctx, fut, PanelSpec(horizon=H), [0.5])
    for i in range(n):
        pred = out.loc[out.item_id == f"id{i}", "predictions"].to_numpy()
        truth = 200 + slopes[i] * np.arange(T - H, T)
        np.testing.assert_allclose(pred, truth, rtol=0.01)


def test_direct_is_default_lead_mode():
    assert PanelConfig().lead_mode == "direct"


def test_postprocess_rounding_threshold_zero_guard():
    from tabpfn_time_series.panel.core import postprocess

    out = np.array([[0.2, 0.4, 1.6], [2.4, 2.6, 3.5], [-0.3, 0.1, 0.2]])
    post = {
        "integer": np.array([True, False, False]),
        "nonneg": np.array([True, True, False]),
        "zero_run": np.array([False, True, False]),
    }
    np.testing.assert_array_equal(postprocess(out, None, {}), out)
    got = postprocess(out, post, {"round_integers": True})
    np.testing.assert_array_equal(got[0], [0.0, 0.0, 2.0])
    np.testing.assert_array_equal(got[1:], out[1:])
    got = postprocess(out, post, {"zero_threshold": 0.5})
    np.testing.assert_array_equal(got[0], [0.0, 0.0, 1.6])
    np.testing.assert_array_equal(got[2], out[2])  # negative series untouched
    got = postprocess(out, post, {"zero_guard_steps": 3})
    np.testing.assert_array_equal(got[1], [0.0, 0.0, 0.0])


def test_post_flags_and_end_to_end_rounding():
    ctx, fut, spec = panel_df(n=3)
    ctx["target"] = np.round(np.abs(ctx["target"]))
    last = ctx.groupby("item_id").cumcount(ascending=False) < 10
    ctx.loc[(ctx["item_id"] == "id2") & last, "target"] = 0.0
    q = [0.1, 0.5, 0.9]
    cfg = PanelConfig(round_integers=True, zero_guard_steps=10)
    fc = PanelForecaster(model=StubRegressor(), featurizer=PanelFeaturizer(cfg))
    arr = forecast_array(fc.predict_df(ctx, fut, spec, q), spec.horizon, q)
    np.testing.assert_array_equal(arr, np.rint(arr))
    assert (arr[2] == 0).all() and (arr[:2, 0] > 0).all()
    assert (np.diff(arr[:, 1:, :], axis=1) >= 0).all()


def test_direct_split_counts_one_lead_table():
    """Under lead_mode="direct" the split cap applies to one per-lead table,
    not to the rows of all leads together."""
    ctx, fut, spec = panel_df(n=4)
    q = [0.5]
    StubRegressor.seen = []
    PanelForecaster(
        model=StubRegressor(),
        featurizer=PanelFeaturizer(PanelConfig(lead_mode="feature")),
    ).predict_df(ctx, fut, spec, q)
    all_leads = StubRegressor.seen[0]["n"]
    StubRegressor.seen = []
    cap = all_leads // 2  # > one per-lead table, < all leads together
    fc = PanelForecaster(
        model=StubRegressor(),
        featurizer=PanelFeaturizer(PanelConfig(fit_max_rows=cap)),
    )
    fc.predict_df(ctx, fut, spec, q)
    assert fc.last_stats["n_groups"] == 1
    assert len(StubRegressor.seen) == spec.horizon


def test_forecaster_rejects_config_and_model_together():
    with pytest.raises(ValueError):
        PanelForecaster(tabpfn_model_config={}, model=StubRegressor())


def test_estimator_rows_with_auto_n_estimators():
    c = PanelConfig()
    assert (
        c.estimator_rows(4_000_000, "auto") == c.estimator_rows(4_000_000, 8) == 500_000
    )
    assert c.estimator_rows(4_000_000, None) == 500_000


def test_kv_cache_fit_mode_is_default_and_overridable():
    from tabpfn_time_series.panel.forecaster import PANEL_FIT_MODE, PanelForecaster

    assert PANEL_FIT_MODE == "fit_with_cache"
    fc = PanelForecaster(tabpfn_model_config={"model_path": "unused.ckpt"})
    assert fc.model.get_params()["fit_mode"] == "fit_with_cache"
    reg = fc._regressor(100, [], 100)
    assert reg.get_params()["fit_mode"] == "fit_with_cache"
    fc = PanelForecaster(
        tabpfn_model_config={"model_path": "unused.ckpt", "fit_mode": "low_memory"}
    )
    assert fc.model.get_params()["fit_mode"] == "low_memory"
