"""PanelFeaturizer: leakage, fixed schema, parity, transforms, ordering, guard, plan."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tabpfn_time_series.panel import (
    PanelConfig,
    PanelFeaturizer,
    PanelPlan,
    PanelSpec,
    build_columns,
    inverse_target,
    season_from_freq,
)
from tabpfn_time_series.panel.calendar import steps_per_year
from tabpfn_time_series.panel.core import (
    PanelEngine,
    derive_rules,
    forward_target,
    median_history,
)


def toy(n=6, T=200, H=14, season=7, seed=0, ragged=True):
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    level = rng.uniform(1, 50, size=(n, 1))
    y = level * (1 + 0.3 * np.sin(2 * np.pi * t / season)[None]) + rng.normal(
        size=(n, T)
    )
    y[1] = -y[1]  # a negative series
    y[2, rng.random(T) < 0.6] = 0.0  # intermittent
    if ragged:
        y[3, :60] = np.nan
    y[4, 100] = np.nan
    known = rng.normal(size=(n, T, 2))
    past = rng.normal(size=(n, T, 1))
    static = rng.normal(size=(n, 2))
    ts = np.datetime64("2021-03-01") + np.arange(T).astype("timedelta64[D]")
    return y, known, past, static, ts, T - H, H


def to_frames(y, known, past, static, ts, C, H, ids=None):
    n, T = y.shape
    ids = ids or [f"s{i}" for i in range(n)]
    rows = []
    for i in range(n):
        for t in range(C):
            if t < C and not np.isfinite(y[i, : t + 1]).any():
                continue  # leading NaNs -> absent rows (ragged start)
            rows.append(
                {
                    "item_id": ids[i],
                    "timestamp": ts[t],
                    "target": y[i, t],
                    "k0": known[i, t, 0],
                    "k1": known[i, t, 1],
                    "p0": past[i, t, 0],
                    "st0": static[i, 0],
                    "st1": static[i, 1],
                }
            )
    ctx = pd.DataFrame(rows)
    fut = pd.DataFrame(
        [
            {
                "item_id": ids[i],
                "timestamp": ts[t],
                "k0": known[i, t, 0],
                "k1": known[i, t, 1],
            }
            for i in range(n)
            for t in range(C, C + H)
        ]
    )
    return ctx, fut


def engine_tables(
    target,
    cutoff,
    horizon,
    season,
    known,
    past,
    static,
    timestamps,
    config,
    *,
    lead=None,
    lead_range=None,
):
    """Run the array engine behind ``PanelFeaturizer.transform`` directly.

    Returns (X_train, y_train, X_test, y_test, info) on all valid rows.
    """
    if lead is not None:
        lead_range = (int(lead), int(lead))
    if lead_range is None and config.lead_mode == "direct":
        raise ValueError('lead_mode="direct" needs `lead` (one model per lead)')
    target = np.asarray(target, dtype=np.float64)
    hist = median_history(target[:, :cutoff])
    spy = None if timestamps is None else steps_per_year(timestamps[:cutoff])
    rules = derive_rules(hist, horizon, season, spy, config)
    eng = PanelEngine(
        target,
        cutoff,
        horizon,
        rules,
        config,
        known=known,
        past=past,
        static=static,
        timestamps=timestamps,
    )
    out = eng.build(None, lead_range=lead_range)
    info = {
        "columns": list(eng.columns),
        "scale": out["scale_test"],
        "clip": out["clip_test"],
        "train_rows": out["train_rows"],
        "test_rows": out["test_rows"],
    }
    return out["X_train"], out["y_train"], out["X_test"], out["y_test"], info


def explicit_spec(H, season=7):
    return PanelSpec(
        horizon=H,
        seasonality=season,
        known_covariates=["k0", "k1"],
        past_covariates=["p0"],
        static_cols=["st0", "st1"],
    )


# ---------------------------------------------------------------- leakage


@pytest.mark.parametrize(
    "lead_mode,lead", [("feature", None), ("direct", 3), ("bucketed", None)]
)
def test_no_leakage_past_cutoff_engine(lead_mode, lead):
    y, known, past, static, ts, C, H = toy()
    cfg = PanelConfig(lead_mode=lead_mode)
    lr = (1, 5) if lead_mode == "bucketed" else None
    a = engine_tables(
        y,
        C,
        H,
        7,
        known,
        past,
        static,
        ts,
        cfg,
        lead=lead,
        lead_range=lr,
    )
    y2, p2 = y.copy(), past.copy()
    y2[:, C:] = 1e6 * np.random.default_rng(9).normal(size=y2[:, C:].shape)
    p2[:, C:] = -1e6
    b = engine_tables(
        y2,
        C,
        H,
        7,
        known,
        p2,
        static,
        ts,
        cfg,
        lead=lead,
        lead_range=lr,
    )
    np.testing.assert_array_equal(a[0], b[0])  # X_train
    np.testing.assert_array_equal(a[1], b[1])  # y_train
    np.testing.assert_array_equal(a[2], b[2])  # X_test
    assert not np.array_equal(a[3], b[3])  # y_test is the truth and must change


def test_no_leakage_past_cutoff_dataframe():
    y, known, past, static, ts, C, H = toy()
    f = PanelFeaturizer(PanelConfig(lead_mode="feature"))
    ctx, fut = to_frames(y, known, past, static, ts, C, H)
    spec = PanelSpec(horizon=H)  # fully inferred plan
    plan = f.plan(ctx, spec, fut)
    t1 = f.transform(ctx, fut, plan)
    # future frames never carry targets or past covariates; perturbing the
    # context beyond the cutoff is impossible here, so check the frames used
    # contain no post-cutoff target/past information by construction:
    assert "target" not in fut.columns and "p0" not in fut.columns
    y2, p2 = y.copy(), past.copy()
    y2[:, C:] = 1e6
    p2[:, C:] = 1e6
    ctx2, fut2 = to_frames(y2, known, p2, static, ts, C, H)
    t2 = f.transform(ctx2, fut2, f.plan(ctx2, spec, fut2))
    pd.testing.assert_frame_equal(t1.X_train, t2.X_train)
    pd.testing.assert_frame_equal(t1.X_test, t2.X_test)


def test_row_features_depend_only_on_data_up_to_origin():
    """Causality: perturb everything after origin o* -> rows at o <= o* unchanged.

    Uses scale_floor_ref="origin"; the default "context" floor reference is a
    per-series constant over the whole context (no post-cutoff data).
    """
    y, known, past, static, ts, C, H = toy(ragged=False)
    cfg = PanelConfig(scale_floor_ref="origin", lead_mode="feature")
    rules = derive_rules(median_history(y[:, :C]), H, 7, 365, cfg)
    periods = np.full((y.shape[0], cfg.seasonal_slots), np.nan)
    periods[:, 0] = 7.0  # whole-context AutoSeasonal periods held fixed
    e1 = PanelEngine(y, C, H, rules, cfg, known, past, static, ts, periods=periods)
    ii, oo, hh, _ = e1.enumerate_panel(None)
    o_star = C - 40
    y2, p2 = y.copy(), past.copy()
    rng = np.random.default_rng(1)
    y2[:, o_star + 1 :] += 100 * rng.normal(size=y2[:, o_star + 1 :].shape)
    p2[:, o_star + 1 :] += 100
    e2 = PanelEngine(y2, C, H, rules, cfg, known, p2, static, ts, periods=periods)
    sel = oo <= o_star
    X1, s1 = e1.features(ii[sel], oo[sel], hh[sel], False)
    X2, s2 = e2.features(ii[sel], oo[sel], hh[sel], False)
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(s1, s2)
    # and rows after o* do change (the test is not vacuous)
    X3, _ = e1.features(ii[~sel], oo[~sel], hh[~sel], False)
    X4, _ = e2.features(ii[~sel], oo[~sel], hh[~sel], False)
    assert not np.array_equal(X3, X4)


# ---------------------------------------------------------------- schema


def test_fixed_schema_across_seasonalities_and_data():
    cfg = PanelConfig(lead_mode="feature")
    cols = None
    for season, period in [(7, 7), (24, 24), (12, 5), (52, 52), (1, 3)]:
        rng = np.random.default_rng(season)
        n, T, H = 5, 400, 10
        t = np.arange(T)
        y = np.stack(
            [
                np.sin(2 * np.pi * t / (period + i)) * 10 + 20 + rng.normal(size=T)
                for i in range(n)
            ]
        )
        X, _, Xt, _, info = engine_tables(
            y,
            T - H,
            H,
            season,
            None,
            None,
            None,
            None,
            cfg,
        )
        assert X.shape[1] == Xt.shape[1] == len(info["columns"])
        cols = cols or info["columns"]
        assert info["columns"] == cols == build_columns(cfg)


def test_fixed_schema_dataframe_pool_with_mixed_periods():
    # one series weekly-periodic, one 30-periodic, one noise: AutoSeasonal detects
    # different periods per series but the pooled table has one schema
    rng = np.random.default_rng(0)
    T, H = 300, 7
    t = np.arange(T)
    ys = [np.sin(2 * np.pi * t / 7), np.sin(2 * np.pi * t / 30), rng.normal(size=T)]
    ts = pd.date_range("2020-01-01", periods=T, freq="D")
    ctx = pd.concat(
        [
            pd.DataFrame(
                {
                    "item_id": f"x{i}",
                    "timestamp": ts[: T - H],
                    "target": 10 + y[: T - H],
                }
            )
            for i, y in enumerate(ys)
        ]
    )
    f = PanelFeaturizer(PanelConfig(lead_mode="feature"))
    plan = f.plan(ctx, PanelSpec(horizon=H))
    tab = f.transform(ctx, None, plan)
    assert (
        list(tab.X_train.columns)
        == list(tab.X_test.columns)
        == plan.columns
        == build_columns(PanelConfig(lead_mode="feature"))
    )
    assert {"series_id", "target_id"} <= set(tab.columns)
    assert set(tab.X_train["series_id"]) == {"x0", "x1", "x2"}  # raw ids


def test_lead_mode_schemas():
    base = build_columns(PanelConfig(lead_mode="feature"))
    direct = build_columns(PanelConfig(lead_mode="direct"))
    bucket = build_columns(PanelConfig(lead_mode="bucketed"))
    assert bucket == base
    assert [c for c in base if c not in ("lead", "lead_frac")] == direct
    assert PanelConfig(lead_mode="bucketed", n_lead_buckets=4).lead_ranges(10) == [
        (1, 3),
        (4, 6),
        (7, 8),
        (9, 10),
    ]
    assert PanelConfig(lead_mode="direct").lead_ranges(3) == [(1, 1), (2, 2), (3, 3)]
    with pytest.raises(ValueError):
        y, known, past, static, ts, C, H = toy()
        engine_tables(
            y,
            C,
            H,
            7,
            None,
            None,
            None,
            ts,
            PanelConfig(lead_mode="direct"),
        )


def test_direct_rows_cover_only_requested_lead():
    y, known, past, static, ts, C, H = toy()
    X, yv, Xt, yt, info = engine_tables(
        y,
        C,
        H,
        7,
        known,
        past,
        static,
        ts,
        PanelConfig(lead_mode="direct"),
        lead=5,
    )
    assert set(info["train_rows"][2].tolist()) == {5}
    assert set(info["test_rows"][2].tolist()) == {5}
    assert Xt.shape[0] == y.shape[0]


# ---------------------------------------------------------------- parity


@pytest.mark.parametrize("lead_mode", ["feature", "bucketed"])
def test_parity_engine_vs_dataframe(lead_mode):
    y, known, past, static, ts, C, H = toy()
    cfg = PanelConfig(lead_mode=lead_mode)
    f = PanelFeaturizer(cfg)
    ctx, fut = to_frames(y, known, past, static, ts, C, H)
    plan = f.plan(ctx, explicit_spec(H), fut)
    lr = (1, 4) if lead_mode == "bucketed" else None
    tab = f.transform(ctx, fut, plan, lead_range=lr)
    X, yt, Xt, ytest, info = engine_tables(
        y,
        C,
        H,
        plan.season,
        known,
        past,
        static,
        ts,
        cfg,
        lead_range=lr,
    )
    assert info["columns"] == tab.columns
    # ids: raw values in the DataFrame path, row indices 0..n-1 in the engine
    ids = np.array([f"s{i}" for i in range(y.shape[0])], dtype=object)
    sid = tab.columns.index("series_id")
    np.testing.assert_array_equal(
        tab.X_train["series_id"].to_numpy(), ids[X[:, sid].astype(int)]
    )
    np.testing.assert_array_equal(
        tab.X_test["series_id"].to_numpy(), ids[Xt[:, sid].astype(int)]
    )
    num = [c for c in tab.columns if c != "series_id"]
    keep = [tab.columns.index(c) for c in num]
    np.testing.assert_allclose(
        tab.X_train[num].to_numpy(np.float64),
        X[:, keep],
        rtol=1e-6,
        atol=1e-6,
        equal_nan=True,
    )
    np.testing.assert_allclose(tab.y_train, yt, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        tab.X_test[num].to_numpy(np.float64),
        Xt[:, keep],
        rtol=1e-6,
        atol=1e-6,
        equal_nan=True,
    )
    np.testing.assert_allclose(tab.scale_test, info["scale"], rtol=1e-12)


# ---------------------------------------------------------------- transforms


def test_inverse_transform_round_trip():
    rng = np.random.default_rng(0)
    yv = np.concatenate([rng.normal(size=100) * 1e3, [0.0, -1e-9, 1e-9, 5e5, -7.0]])
    scale = np.abs(rng.normal(size=yv.size)) + 1e-3
    t = forward_target(yv, scale, "signlog")
    np.testing.assert_allclose(inverse_target(t, scale), yv, rtol=1e-10, atol=1e-12)
    q = np.stack([t - 0.1, t, t + 0.1], axis=1)
    back = inverse_target(q, scale)
    assert (np.diff(back, axis=1) > 0).all()  # monotone: quantiles stay ordered

    y, known, past, static, ts, C, H = toy()
    f = PanelFeaturizer(PanelConfig(lead_mode="feature"))
    ctx, fut = to_frames(y, known, past, static, ts, C, H)
    plan = f.plan(ctx, explicit_spec(H), fut)
    tab = f.transform(ctx, fut, plan)
    _, _, _, ytest, info = engine_tables(
        y,
        C,
        H,
        plan.season,
        known,
        past,
        static,
        ts,
        PanelConfig(lead_mode="feature"),
    )
    truth = y[:, C:].reshape(-1)
    np.testing.assert_allclose(
        tab.inverse_transform(ytest.astype(np.float64)), truth, rtol=1e-5, atol=1e-5
    )


def test_scale_is_robust():
    y, known, past, static, ts, C, H = toy()
    y[5, :C] = 0.0  # all-zero history -> scale 1
    _, ytr, _, _, info = engine_tables(
        y,
        C,
        H,
        7,
        None,
        None,
        None,
        ts,
        PanelConfig(lead_mode="feature"),
    )
    assert np.isfinite(ytr).all()
    s = info["scale"].reshape(y.shape[0], H)
    assert (s > 0).all() and np.allclose(s[5], 1.0)
    assert s[1, 0] > 1  # negative series still gets a positive scale ~ level


# ---------------------------------------------------------------- ordering


def test_multitarget_source_major_and_lexical_ids():
    rng = np.random.default_rng(0)
    T, H = 120, 5
    ids = ["2", "10", "1"]  # lexical order differs from appearance order
    targets = ["b", "a", "c"]
    ts = pd.date_range("2022-01-01", periods=T, freq="h")
    frames = []
    for k, sid in enumerate(ids):
        d = {"item_id": sid, "timestamp": ts[: T - H]}
        for j, tg in enumerate(targets):
            d[tg] = 100 * k + 10 * j + rng.normal(size=T - H) * 0.01
        frames.append(pd.DataFrame(d))
    ctx = pd.concat(frames, ignore_index=True)
    f = PanelFeaturizer(PanelConfig(lead_mode="feature"))
    spec = PanelSpec(target_cols=targets, horizon=H)
    plan = f.plan(ctx, spec)
    tab = f.transform(ctx, None, plan)
    ti = tab.test_index
    expect_items = [s for s in ids for _ in targets for _ in range(H)]
    expect_tgts = [t for _ in ids for t in targets for _ in range(H)]
    assert ti["item_id"].tolist() == expect_items
    assert ti["target"].tolist() == expect_tgts
    assert ti["lead"].tolist() == list(range(1, H + 1)) * (len(ids) * len(targets))
    # raw ids / target names as categorical columns, same source-major order
    assert tab.X_test["series_id"].tolist() == expect_items
    assert tab.X_test["target_id"].tolist() == expect_tgts
    assert {"series_id", "target_id"} <= set(tab.categorical_cols)
    # level of each pooled series is visible through log_scale in that order
    lv = np.exp(tab.X_test["log_scale"].to_numpy()[::H])
    expect = np.array(
        [abs(100 * k + 10 * j) for k in range(3) for j in range(3)], dtype=float
    )
    # (pooled series 0 has level ~0, so its scale is noise-sized: skip it)
    np.testing.assert_allclose(lv[1:], expect[1:], rtol=0.05)

    # fev combiner: predictions laid out source-major must land on the right targets
    pytest.importorskip("fev")
    from tabpfn_time_series.panel.forecaster import pack_fev_predictions

    pred = ti.copy()
    code = np.array(
        [
            100 * ids.index(i) + targets.index(t)
            for i, t in zip(ti["item_id"], ti["target"])
        ],
        float,
    )
    pred["predictions"] = code
    pred["0.5"] = code
    dd = pack_fev_predictions(pred, spec, [0.5])
    for j, tg in enumerate(targets):
        got = np.array(dd[tg]["predictions"])[:, 0]
        np.testing.assert_array_equal(got, [100 * k + j for k in range(3)])


# ---------------------------------------------------------------- guard & plan


def test_guard_triggers_on_short_series():
    rng = np.random.default_rng(0)
    n, T, H = 4, 60, 13  # weekly: s = 52 -> need 3 * 65 = 195 steps
    ts = pd.date_range("2020-01-05", periods=T, freq="W-SUN")
    ctx = pd.concat(
        [
            pd.DataFrame(
                {"item_id": i, "timestamp": ts, "target": rng.normal(size=T) + 10}
            )
            for i in range(n)
        ]
    )
    f = PanelFeaturizer(PanelConfig(lead_mode="feature"))
    plan = f.plan(ctx, PanelSpec(horizon=H))
    assert plan.freq.startswith("W") and plan.season == 52
    assert plan.guard and "<" in plan.guard_reason
    assert not any(plan.lags) and not any(plan.windows)
    tab = f.transform(ctx, None, plan)
    assert len(tab.X_train) == n * T  # one row per observed step (default layout)
    assert tab.X_train["lag_1"].isna().all() and tab.X_train["lead"].isna().all()
    assert f.lead_ranges(plan) == [(1, H)]
    # long history -> no guard
    ts2 = pd.date_range("2000-01-02", periods=400, freq="W-SUN")
    ctx2 = pd.DataFrame(
        {"item_id": 0, "timestamp": ts2, "target": rng.normal(size=400)}
    )
    assert not f.plan(ctx2, PanelSpec(horizon=H)).guard


def test_plan_card_roles_and_serialisation():
    y, known, past, static, ts, C, H = toy()
    ctx, fut = to_frames(y, known, past, static, ts, C, H)
    ctx["flag"] = "x"  # constant string -> static, passed raw, flagged categorical
    f = PanelFeaturizer(PanelConfig(lead_mode="feature"))
    plan = f.plan(ctx, PanelSpec(horizon=H), fut)
    assert set(plan.known_covariates) == {"k0", "k1"}
    assert plan.past_covariates == ["p0"]
    assert set(plan.static_cols) == {"st0", "st1", "flag"}
    assert plan.string_covariates == ["flag"]
    assert (
        plan.freq == "D"
        and plan.season == 7
        and plan.season_source.startswith("freq_table")
    )
    card = json.loads(json.dumps(plan.to_dict()))
    assert PanelPlan.from_dict(card).to_dict() == card
    flag_col = "static_" + str(plan.static_cols.index("flag"))
    # only the string static is flagged; numeric statics st0/st1 stay numeric
    assert card["columns"] == plan.columns
    assert card["categorical_cols"] == [flag_col, "series_id", "target_id"]
    tab = f.transform(ctx, fut, plan)
    assert tab.categorical_cols == card["categorical_cols"]
    assert set(tab.X_train[flag_col]) == {"x"} and set(tab.X_test[flag_col]) == {"x"}


def test_season_table():
    assert season_from_freq("D") == 7
    assert season_from_freq("h") == 24
    assert season_from_freq("15min") == 96
    assert season_from_freq("min") == 1440
    assert season_from_freq("W-SUN") == 52
    assert season_from_freq("MS") == 12 and season_from_freq("ME") == 12
    assert season_from_freq("QS-DEC") == 4
    assert season_from_freq("YE-DEC") == 1


# ---------------------------------------------------------------- large tables


def test_auto_switch_to_direct_and_thinning_with_warnings():
    y, known, past, static, ts, C, H = toy()
    ctx, fut = to_frames(y, known, past, static, ts, C, H)
    spec = explicit_spec(H)
    spec.name = "toy_task w0"
    # no switch at the default threshold
    plan0 = PanelFeaturizer(PanelConfig(lead_mode="feature")).plan(ctx, spec, fut)
    assert plan0.lead_mode_effective == "feature" and "lead" in plan0.columns
    n_cand = plan0.layout["pooled"]["candidate_rows"]
    per_lead = plan0.layout["pooled"]["per_lead_max_rows"]
    assert per_lead < n_cand

    # feature table > max_pooled_rows -> direct, warning names task and count
    f = PanelFeaturizer(
        PanelConfig(
            max_pooled_rows=per_lead + 1, row_policy="budget", lead_mode="feature"
        )
    )
    with pytest.warns(UserWarning, match=r"toy_task w0.*lead_mode='direct'") as rec:
        plan = f.plan(ctx, spec, fut)
    assert str(n_cand) in str(rec[0].message)
    assert plan.lead_mode == "feature" and plan.lead_mode_effective == "direct"
    assert plan.lead_mode_reason.startswith("candidate_rows>")
    assert not plan.layout["pooled"]["thinning"]
    assert "lead" not in plan.columns
    tabs = f.transform_ranges(ctx, fut, plan)
    assert len(tabs) == H and all("lead" not in t.columns for t in tabs)
    assert sum(len(t.y_train) for t in tabs) <= n_cand
    card = json.loads(json.dumps(plan.to_dict()))
    assert card["lead_mode_effective"] == "direct"

    # a single per-lead table still too big -> also thinned, second warning
    cap = per_lead // 3
    f2 = PanelFeaturizer(
        PanelConfig(max_pooled_rows=cap, row_policy="budget", lead_mode="feature")
    )
    with pytest.warns(UserWarning) as rec2:
        plan2 = f2.plan(ctx, spec, fut)
    msgs = " | ".join(str(w.message) for w in rec2)
    assert "switching to lead_mode='direct'" in msgs and "thinning" in msgs
    assert (
        plan2.layout["pooled"]["thinning"]
        and "origin thinning" in plan2.lead_mode_reason
    )
    tabs2 = f2.transform_ranges(ctx, fut, plan2)
    assert all(len(t.y_train) <= cap for t in tabs2)
    assert all((t.train_meta or {}).get("stride", 1) > 1 for t in tabs2[:3])


def test_auto_switch_respects_buckets_and_direct():
    y, known, past, static, ts, C, H = toy()
    ctx, fut = to_frames(y, known, past, static, ts, C, H)
    plan0 = PanelFeaturizer(PanelConfig(lead_mode="feature")).plan(
        ctx, explicit_spec(H), fut
    )
    total = plan0.layout["pooled"]["candidate_rows"]
    # buckets of ~total/4 rows each fit under total/2 -> stay bucketed
    f = PanelFeaturizer(
        PanelConfig(
            lead_mode="bucketed", max_pooled_rows=total // 2, row_policy="budget"
        )
    )
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plan = f.plan(ctx, explicit_spec(H), fut)
    assert plan.lead_mode_effective == "bucketed"
    # configured direct never "switches"
    plan_d = PanelFeaturizer(PanelConfig(lead_mode="direct", row_policy="budget")).plan(
        ctx, explicit_spec(H), fut
    )
    assert plan_d.lead_mode_effective == "direct" and plan_d.lead_mode_reason == ""


def test_scale_survives_closure_zero_runs_and_inverse_is_clipped():
    """Rossmann-style closures: long zero runs, then normal sales."""
    rng = np.random.default_rng(0)
    n, T, H = 4, 400, 48
    t = np.arange(T)
    sales = (
        5000 * (1 + 0.3 * np.sin(2 * np.pi * t / 7))[None] * rng.uniform(0.5, 2, (n, 1))
    )
    sales = sales + rng.normal(0, 200, (n, T))
    sales[:, t % 7 == 6] = 0.0  # closed on Sundays
    sales[0, 200:300] = 0.0  # 100-day refurbishment
    sales[1, 300:352] = 0.0  # closed right up to the cutoff
    sales[2, :120] = 0.0  # opens late
    sales[3, 330:352] = 0.0
    C = T - H
    ts = np.datetime64("2014-01-01") + t.astype("timedelta64[D]")
    for ref in ("context", "origin"):
        cfg = PanelConfig(scale_floor_ref=ref, lead_mode="feature")
        X, ytr, Xt, yte, info = engine_tables(
            sales,
            C,
            H,
            7,
            None,
            None,
            None,
            ts,
            cfg,
        )
        nz_mean = np.array([np.abs(r[:C][r[:C] != 0]).mean() for r in sales])
        sc = info["scale"].reshape(n, H)[:, 0]
        if ref == "context":
            assert (sc >= 0.1 * nz_mean - 1e-9).all()
            # with a context floor every z is bounded by ~ max/(0.1 * nonzero mean)
            assert np.abs(ytr).max() < np.log1p(10 * sales.max() / nz_mean.min()) + 1e-6
        assert np.isfinite(ytr).all() and np.isfinite(yte).all()
        # series 1 is closed at the cutoff: its test scale must not collapse
        assert sc[1] >= 0.1 * nz_mean[1] - 1e-9
    # inverse of absurd predictions is clipped to the context band, non-negative
    lo, hi = info["clip"]
    huge = np.stack([np.full(n * H, -50.0), np.zeros(n * H), np.full(n * H, 50.0)], 1)
    back = inverse_target(huge, info["scale"], clip=info["clip"])
    assert np.isfinite(back).all()
    assert (back[:, 0] >= 0).all()  # context non-negative -> floor at 0
    rng_ = sales[:, :C].max(1) - sales[:, :C].min(1)
    np.testing.assert_allclose(
        back[:, 2].reshape(n, H)[:, 0], sales[:, :C].max(1) + rng_
    )
    # truthful predictions pass through unchanged
    np.testing.assert_allclose(
        inverse_target(yte, info["scale"], clip=info["clip"]),
        sales[:, C:].reshape(-1),
        rtol=1e-4,
        atol=1e-2,
    )


# ------------------------------------------------- split row counts / future


@pytest.mark.parametrize("origin_period", [None, 1, 5, "phase"])
def test_count_panel_rows_matches_enumeration(origin_period):
    """Per-(series, lead) row counts from prefix sums equal the full enumeration."""
    y, known, past, static, ts, C, H = toy(n=5, T=120, H=9)
    y[0, 30:35] = np.nan  # gaps inside the context
    cfg = PanelConfig(lead_mode="direct", origin_period=origin_period)
    hist = median_history(y[:, :C])
    rules = derive_rules(hist, H, 7, steps_per_year(ts[:C]), cfg)
    eng = PanelEngine(y, C, H, rules, cfg, timestamps=ts)
    counts = eng.count_panel_rows()
    eng.set_lead_range(None)
    ii, _, hh, _ = eng.enumerate_panel(None)
    expected = np.zeros((y.shape[0], H), dtype=np.int64)
    np.add.at(expected, (ii, hh - 1), 1)
    np.testing.assert_array_equal(counts, expected)


def _short_future_frames(fut_days):
    ctx = pd.DataFrame(
        {
            "item_id": "a",
            "timestamp": pd.date_range("2024-01-01", "2024-01-20", freq="D"),
            "target": np.arange(20.0),
            "promo": np.arange(20.0),
        }
    )
    fts = pd.to_datetime([f"2024-01-{d:02d}" for d in fut_days])
    fut = pd.DataFrame({"item_id": "a", "timestamp": fts, "promo": fts.day * 1.0})
    return ctx, fut


def test_incomplete_future_keeps_covariates_on_their_dates():
    """Future rows for Jan 21 and 23 (H=3): Jan 23's promo stays on Jan 23."""
    ctx, fut = _short_future_frames([21, 23])
    spec = PanelSpec(horizon=3, known_covariates=["promo"])
    dense = PanelFeaturizer(PanelConfig())._dense(
        ctx, fut, spec, ["promo"], [], [], "D"
    )
    C = dense.C
    got_ts = pd.to_datetime(dense.ts[0, C:])
    assert list(got_ts) == list(pd.date_range("2024-01-21", periods=3, freq="D"))
    promo = dense.known[0, C:, 0]
    assert promo[0] == 21.0 and np.isnan(promo[1]) and promo[2] == 23.0


def test_incomplete_future_rejects_off_grid_or_unknown_freq():
    spec = PanelSpec(horizon=3, known_covariates=["promo"])
    fz = PanelFeaturizer(PanelConfig())
    ctx, fut = _short_future_frames([21, 25])  # Jan 25 is beyond the horizon
    with pytest.raises(ValueError, match="not one of the 3 steps"):
        fz._dense(ctx, fut, spec, ["promo"], [], [], "D")
    ctx, fut = _short_future_frames([21, 23])
    with pytest.raises(ValueError, match="frequency is unknown"):
        fz._dense(ctx, fut, spec, ["promo"], [], [], None)
