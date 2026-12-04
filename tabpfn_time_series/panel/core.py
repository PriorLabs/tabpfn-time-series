"""Array engine behind ``PanelFeaturizer.transform``.

Row layout ("panel"): one training row per (pooled series i, origin o, lead h)
predicting y[i, o + h], where o is the *last observed index* of the row's
history. Test rows use o = cutoff - 1 and h = 1..H. Every feature of a row is
computed from y[i, :o + 1], past covariates up to o, known covariates and the
calendar at the destination d = o + h, and per-series static values. Nothing
at or after ``cutoff`` is ever read except known covariates / timestamps.

Guard layout (short histories, or ``panel_features=False``): one training row
per observed context step (d = t), lead and panel columns NaN, scale fixed per
series at the test origin. This is the default-features table, pooled.

Column schema is fixed by ``PanelConfig`` (``build_columns``); inapplicable
slots are NaN (AutoSeasonal slots 0 as in the vanilla featuriser).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tabpfn_time_series.panel.calendar import CALENDAR_COLUMNS, calendar_features
from tabpfn_time_series.panel.config import PanelConfig

_NAT = np.iinfo(np.int64).min

# Scale-free per-series statics (``config.signatures``), on z = y / series scale.
SIGNATURE_COLUMNS = [
    "sig_slope_full",  # Theil-Sen slope over the context, per max(s, H) steps
    "sig_slope_recent",  # OLS slope over the recent window, per max(s, H) steps
    "sig_level_ratio",  # mean z over the recent window / mean |z| over the context
    "sig_season_strength",  # 1 - var(residual of phase means) / var, period s
    "sig_acf1_diff",  # lag-1 autocorrelation of first differences
    "sig_acfs_diff",  # lag-s autocorrelation of first differences
    "sig_noise",  # std of first differences
    "sig_cv",  # std(z) / mean |z|
    "sig_zero_frac",  # share of zero observations
    "sig_log_len",  # log1p(number of observations)
]

# --------------------------------------------------------------------------
# schema


def _mult_name(m: int) -> str:
    return "s" if m == 1 else f"{m}s"


def build_columns(
    config: PanelConfig,
    known_slots: int | None = None,
    past_slots: int | None = None,
    static_slots: int | None = None,
) -> list[str]:
    """Fixed column schema for ``config`` (slot counts default to the config)."""
    ks = config.known_slots if known_slots is None else known_slots
    ps = config.past_slots if past_slots is None else past_slots
    ss = config.static_slots if static_slots is None else static_slots
    cols: list[str] = []
    if config.default_features:
        cols.append("running_index")
        cols += CALENDAR_COLUMNS
        for i in range(config.seasonal_slots):
            cols += [f"sin_#{i}", f"cos_#{i}"]
    if config.lead_mode != "direct":
        cols += ["lead", "lead_frac"]
    cols += [f"lag_{k}" for k in range(1, config.max_short_lag + 1)]
    cols += ["lag_s", "lag_2s", "lag_year"]
    if config.lag_anchor == "target":
        cols.append("last_value")
    for m in config.rolling_mults:
        n = _mult_name(m)
        cols += [f"rmean_{n}", f"rstd_{n}", f"rnz_{n}"]
    cols += [f"ssmean_{k}" for k in config.same_season_ks]
    cols += ["since_nz", "log_scale"]
    cols += [f"known_{j}" for j in range(ks)]
    for j in range(ps):
        cols += [f"past_{j}_lag1", f"past_{j}_lags", f"past_{j}_rmean_s"]
    cols += [f"static_{j}" for j in range(ss)]
    if config.signatures:
        cols += SIGNATURE_COLUMNS
    if config.include_ids:
        cols += ["series_id", "target_id"]
    return cols


def categorical_columns(
    config: PanelConfig,
    static_idx: list[int] | tuple[int, ...] = (),
    known_idx: list[int] | tuple[int, ...] = (),
    past_idx: list[int] | tuple[int, ...] = (),
) -> list[str]:
    """Columns flagged via ``categorical_features_indices``: string statics,
    string known covariates, the two lag columns of string past covariates, and
    the series / target ids. Their values are passed raw; TabPFN encodes them.
    Numeric statics (incl. numeric codes such as store numbers) stay numeric."""
    cols = [f"known_{j}" for j in known_idx]
    for j in past_idx:
        cols += [f"past_{j}_lag1", f"past_{j}_lags"]
    cols += [f"static_{j}" for j in static_idx]
    if config.include_ids:
        cols += ["series_id", "target_id"]
    return cols


# --------------------------------------------------------------------------
# rules


@dataclass
class Rules:
    """Data-dependent feasibility decisions (identical in both paths)."""

    season: int
    horizon: int
    steps_per_year: int | None
    median_history: float
    guard: bool
    guard_reason: str
    lags: list[int]  # one per lag slot (short lags, s, 2s, year); 0 = disabled
    windows: list[int]  # one per rolling slot; 0 = disabled
    same_season_ks: list[int]  # one per same-season slot; 0 = disabled
    past_lag_s: int
    past_window: int
    scale_window: int
    min_origin_history: int


def median_history(target_ctx: np.ndarray) -> float:
    """Median over series of (cutoff - first observed index); 0 if all empty."""
    obs = np.isfinite(target_ctx)
    has = obs.any(axis=1)
    if not has.any():
        return 0.0
    first = np.argmax(obs, axis=1)
    spans = target_ctx.shape[1] - first[has]
    return float(np.median(spans))


def derive_rules(
    hist: float,
    horizon: int,
    season: int,
    steps_per_year: int | None,
    config: PanelConfig,
    guard: bool | None = None,
) -> Rules:
    s = max(int(season), 1)
    H = int(horizon)
    limit = config.lag_feasible_frac * hist
    reason = ""
    if guard is None:
        need = config.guard_k * (H + s)
        guard = bool(hist < need)
        reason = (
            f"median history {hist:.0f} < {config.guard_k:g}*(H+s)={need:.0f}"
            if guard
            else f"median history {hist:.0f} >= {config.guard_k:g}*(H+s)={need:.0f}"
        )
    else:
        reason = "forced"
    if not config.panel_features:
        guard, reason = True, "panel_features=False"

    short_max = min(s, config.max_short_lag)
    short = [
        k if (k <= short_max and k <= limit) else 0
        for k in range(1, config.max_short_lag + 1)
    ]
    taken = set(range(1, short_max + 1))
    lag_s = s if (s not in taken and s <= limit) else 0
    lag_2s = 2 * s if (2 * s not in taken and 2 * s <= limit) else 0
    lag_y = 0
    P = steps_per_year
    if P and P > 1 and P not in taken | {s, 2 * s} and hist >= 2 * P and P <= limit:
        lag_y = int(P)
    lags = short + [lag_s, lag_2s, lag_y]
    windows = [
        m * s if (m * s >= 2 and m * s <= limit) else 0 for m in config.rolling_mults
    ]
    ss_ks = [k if (s >= 2 and k * s <= limit) else 0 for k in config.same_season_ks]
    past_lag_s = s if (s >= 2 and s <= limit) else 0
    past_window = s if (s >= 2 and s <= limit) else 0
    mh = config.min_origin_history or max(2, min(s, 7))
    if guard:
        lags = [0] * len(lags)
        windows = [0] * len(windows)
        ss_ks = [0] * len(ss_ks)
        past_lag_s = past_window = 0
    return Rules(
        season=s,
        horizon=H,
        steps_per_year=int(P) if P else None,
        median_history=float(hist),
        guard=bool(guard),
        guard_reason=reason,
        lags=[int(v) for v in lags],
        windows=[int(v) for v in windows],
        same_season_ks=[int(v) for v in ss_ks],
        past_lag_s=int(past_lag_s),
        past_window=int(past_window),
        scale_window=max(s, config.scale_window_min),
        min_origin_history=int(mh),
    )


# --------------------------------------------------------------------------
# large-table layout decision


def candidate_counts(target_ctx: np.ndarray, rules: Rules) -> np.ndarray:
    """[n_series, H] upper bound on training rows per (series, lead):
    #origins o in [first + min_hist - 1, C - 1 - h] (NaN targets ignored)."""
    C = target_ctx.shape[1]
    obs = np.isfinite(target_ctx)
    has = obs.any(axis=1)
    first = np.where(has, np.argmax(obs, axis=1), C)
    lo = first + rules.min_origin_history - 1
    h = np.arange(1, rules.horizon + 1)
    return np.maximum(C - h[None, :] - lo[:, None], 0).astype(np.int64)


def decide_layout(
    counts: np.ndarray,
    guard_rows: int,
    rules: Rules,
    config: PanelConfig,
    label: str = "",
) -> dict:
    """Pick the effective lead layout for one table from candidate row counts.

    ``counts`` is [series_in_table, H]. Rule (``max_pooled_rows`` = M):
    lead-as-feature / bucket table > M -> lead_mode "direct"; a single per-lead
    table > M -> deterministic origin thinning. Guard-layout tables (one row
    per observed step) > M are thinned. Each switch emits a warning.
    """
    import warnings

    M = int(config.max_pooled_rows)
    mode = config.lead_mode
    per_lead = (
        counts.sum(axis=0) if counts.size else np.zeros(rules.horizon, dtype=np.int64)
    )
    p = config.origin_step(rules.season, rules.horizon)
    per_lead = -(-per_lead // p)
    total = int(per_lead.sum())
    if config.row_policy == "split":
        # tables > fit_max_rows are split by series at fit time; never switch
        # lead mode or thin here
        rows = int(guard_rows) if rules.guard else total
        return {
            "lead_mode": mode,
            "effective": mode,
            "reason": "row_policy=split",
            "candidate_rows": total,
            "per_lead_max_rows": int(per_lead.max()) if per_lead.size else 0,
            "guard_rows": int(guard_rows),
            "thinning": False,
            "row_policy": "split",
            "fit_max_rows": int(config.fit_max_rows),
            "n_fits": max(1, -(-rows // int(config.fit_max_rows))),
        }
    out = {
        "lead_mode": mode,
        "effective": mode,
        "reason": "",
        "candidate_rows": total,
        "per_lead_max_rows": int(per_lead.max()) if per_lead.size else 0,
        "guard_rows": int(guard_rows),
        "thinning": False,
        "max_pooled_rows": M,
    }
    tag = f"[panel {label}] " if label else "[panel] "
    if rules.guard:
        out["reason"] = "guard layout"
        if guard_rows > M:
            out["thinning"] = True
            out["reason"] = (
                f"guard layout; guard_rows={guard_rows}>{M}: origin thinning"
            )
            warnings.warn(
                f"{tag}guard table has {guard_rows} rows > {M}; thinning deterministically",
                stacklevel=2,
            )
        return out
    if mode == "feature":
        biggest = total
    elif mode == "bucketed":
        ranges = config.lead_ranges(rules.horizon)
        biggest = max(int(per_lead[a - 1 : b].sum()) for a, b in ranges)
    else:
        biggest = 0
    if mode != "direct" and biggest > M:
        out["effective"] = "direct"
        out["reason"] = f"candidate_rows>{M}"
        warnings.warn(
            f"{tag}lead_mode={mode!r} table would have {biggest} candidate rows > {M}; "
            "switching to lead_mode='direct' (one model per lead)",
            stacklevel=2,
        )
    if out["effective"] == "direct" and out["per_lead_max_rows"] > M:
        out["thinning"] = True
        out["reason"] = (out["reason"] + "; " if out["reason"] else "") + (
            f"per_lead_rows={out['per_lead_max_rows']}>{M}: origin thinning"
        )
        warnings.warn(
            f"{tag}per-lead table has {out['per_lead_max_rows']} rows > {M}; thinning origins deterministically",
            stacklevel=2,
        )
    return out


# --------------------------------------------------------------------------
# target transform


def forward_target(
    y: np.ndarray,
    scale: np.ndarray,
    transform: str,
    offset: np.ndarray | None = None,
) -> np.ndarray:
    z = y / scale
    if offset is not None:
        z = z - offset
    if transform == "none":
        return z
    return np.sign(z) * np.log1p(np.abs(z))


def inverse_target(
    t: np.ndarray,
    scale: np.ndarray,
    transform: str = "signlog",
    clip: tuple[np.ndarray, np.ndarray] | None = None,
    offset: np.ndarray | None = None,
) -> np.ndarray:
    """Transformed predictions [n, ...] -> original scale; optional per-row
    trend ``offset`` (z units, added before rescaling) and (lo, hi) clip band
    (applied after inversion, keeps quantiles monotone)."""
    t = np.asarray(t, dtype=np.float64)
    shape = (-1,) + (1,) * (t.ndim - 1)
    scale = np.asarray(scale, dtype=np.float64).reshape(shape)
    if transform == "none":
        z = t
    else:
        with np.errstate(over="ignore"):
            z = np.sign(t) * np.expm1(np.minimum(np.abs(t), 700.0))
    if offset is not None:
        z = z + np.asarray(offset, dtype=np.float64).reshape(shape)
    out = z * scale
    if clip is not None:
        lo, hi = (np.asarray(c, dtype=np.float64).reshape(shape) for c in clip)
        out = np.clip(out, lo, hi)
    return out


def postprocess(out: np.ndarray, post: dict | None, config: dict) -> np.ndarray:
    """Optional postprocessing of original-scale predictions [n, ...] (see
    ``PanelConfig.round_integers`` / ``zero_threshold`` / ``zero_guard_steps``).
    Every step is monotone, so quantiles stay ordered."""
    if post is None:
        return out
    out = np.array(out, dtype=np.float64)
    shape = (-1,) + (1,) * (out.ndim - 1)
    if config.get("round_integers"):
        rows = np.asarray(post["integer"]).reshape(shape)
        out = np.where(rows, np.rint(out), out)
    thr = config.get("zero_threshold")
    if thr is not None:
        rows = np.asarray(post["nonneg"]).reshape(shape)
        out = np.where(rows & (out < float(thr)), 0.0, out)
    if config.get("zero_guard_steps"):
        rows = np.asarray(post["zero_run"]).reshape(shape)
        out = np.where(rows, 0.0, out)
    return out


# --------------------------------------------------------------------------
# engine


def _cumsum0(a: np.ndarray) -> np.ndarray:
    """Cumulative sum along axis 1 with a leading zero column."""
    out = np.zeros((a.shape[0], a.shape[1] + 1) + a.shape[2:], dtype=np.float64)
    np.cumsum(a, axis=1, out=out[:, 1:])
    return out


def _seasonal_cumsum(a: np.ndarray, s: int) -> np.ndarray:
    """S[:, t] = a[:, t] + a[:, t - s] + a[:, t - 2s] + ... (axis 1)."""
    n, C = a.shape
    B = -(-C // s)
    pad = np.zeros((n, B * s), dtype=np.float64)
    pad[:, :C] = a
    return np.cumsum(pad.reshape(n, B, s), axis=1).reshape(n, B * s)[:, :C]


def detect_periods(values_by_series: list[np.ndarray], slots: int) -> np.ndarray:
    """Per-series AutoSeasonal periods (vanilla detector), NaN padded."""
    from tabpfn_time_series.features import AutoSeasonalFeature

    feat = AutoSeasonalFeature(config={"max_top_k": slots})
    out = np.full((len(values_by_series), slots), np.nan)
    for i, v in enumerate(values_by_series):
        v = v[np.isfinite(v)]
        if v.size < 4:
            continue
        with np.errstate(all="ignore"):
            periods = [p for p, _ in feat.find_seasonal_periods(v, **feat.config)]
        for j, p in enumerate(periods[:slots]):
            out[i, j] = p
    return out


def _theil_sen(
    t: np.ndarray, z: np.ndarray, max_points: int = 256
) -> tuple[float, float]:
    """Median pairwise slope on <= max_points evenly spaced points, and the
    median intercept at t = 0. (0, median z) for fewer than 3 points."""
    if z.size < 3:
        return 0.0, float(np.median(z)) if z.size else 0.0
    if z.size > max_points:
        k = np.linspace(0, z.size - 1, max_points).round().astype(np.int64)
        t, z = t[k], z[k]
    i, j = np.triu_indices(z.size, k=1)
    dt = t[j] - t[i]
    ok = dt != 0
    b = float(np.median((z[j] - z[i])[ok] / dt[ok])) if ok.any() else 0.0
    return b, float(np.median(z - b * t))


def fit_trends(
    y: np.ndarray, obs: np.ndarray, scale: np.ndarray, C: int, kind: str
) -> np.ndarray:
    """[n, 2] (intercept at index C - 1, slope per step) of z = y / scale."""
    if kind != "linear":
        raise ValueError(f"unknown detrend {kind!r}")
    out = np.zeros((y.shape[0], 2))
    for i in range(y.shape[0]):
        idx = np.flatnonzero(obs[i])
        if idx.size == 0:
            continue
        t = (idx - (C - 1)).astype(np.float64)
        b, a = _theil_sen(t, y[i, idx] / scale[i])
        out[i] = (a, b)
    return out


def _acf(d: np.ndarray, k: int) -> float:
    if k < 1 or d.size <= k + 2:
        return np.nan
    a, b = d[:-k], d[k:]
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return np.nan
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def series_signatures(
    y: np.ndarray,
    obs: np.ndarray,
    scale: np.ndarray,
    C: int,
    season: int,
    horizon: int,
    max_recent: int = 4096,
) -> np.ndarray:
    """[n, len(SIGNATURE_COLUMNS)] scale-free statistics from the context."""
    s, H = max(int(season), 1), int(horizon)
    unit = float(max(s, H))
    W = max(4 * s, 2 * H, 8)
    out = np.full((y.shape[0], len(SIGNATURE_COLUMNS)), np.nan)
    for i in range(y.shape[0]):
        idx = np.flatnonzero(obs[i])
        if idx.size == 0:
            continue
        z_all = y[i, idx] / scale[i]
        t_all = (idx - (C - 1)).astype(np.float64)
        rec = idx >= idx[-1] - max_recent + 1
        z, t = z_all[rec], t_all[rec]
        mabs = float(np.mean(np.abs(z_all)))
        b_full, _ = _theil_sen(t_all, z_all)
        w = t >= t[-1] - W + 1
        zr, tr = z[w], t[w]
        b_rec = (
            float(np.polyfit(tr, zr, 1)[0]) if zr.size >= 3 and np.ptp(tr) > 0 else 0.0
        )
        ss = np.nan
        if s >= 2 and z.size >= 2 * s:
            zz, ph = z[-8 * s :], (idx[rec][-8 * s :] % s)
            means = np.bincount(ph, weights=zz, minlength=s) / np.maximum(
                np.bincount(ph, minlength=s), 1
            )
            v = zz.var()
            ss = float(np.clip(1 - (zz - means[ph]).var() / v, 0, 1)) if v > 0 else 0.0
        d = np.diff(z)
        out[i] = [
            b_full * unit,
            b_rec * unit,
            float(np.mean(zr)) / mabs if mabs > 0 else np.nan,
            ss,
            _acf(d, 1),
            _acf(d, s) if s >= 2 else np.nan,
            float(d.std()) if d.size else np.nan,
            float(z.std() / mabs) if mabs > 0 else np.nan,
            float(np.mean(z_all == 0)),
            float(np.log1p(idx.size)),
        ]
    return out


class PanelEngine:
    """Precomputes prefix statistics for one window and emits feature rows."""

    def __init__(
        self,
        target: np.ndarray,
        cutoff: int,
        horizon: int,
        rules: Rules,
        config: PanelConfig,
        known: np.ndarray | None = None,
        past: np.ndarray | None = None,
        static: np.ndarray | None = None,
        timestamps: np.ndarray | None = None,
        known_slots: int | None = None,
        past_slots: int | None = None,
        static_slots: int | None = None,
        periods: np.ndarray | None = None,
        past_nonnumeric: tuple[int, ...] | list[int] = (),
        series_ids: np.ndarray | None = None,
        target_ids: np.ndarray | None = None,
    ) -> None:
        self.config = config
        self.rules = rules
        self.C = C = int(cutoff)
        self.H = H = int(horizon)
        self.h_lo, self.h_hi = 1, H
        target = np.asarray(target, dtype=np.float64)
        self.n = n = target.shape[0]
        # Only the context is ever read for target-derived features.
        y = np.array(target[:, :C], dtype=np.float64)
        self.y = y
        Ttot = target.shape[1]
        fut = np.full((n, H), np.nan)
        m = min(H, max(Ttot - C, 0))
        fut[:, :m] = target[:, C : C + m]
        self.y_future = fut
        self.known_slots = config.known_slots if known_slots is None else known_slots
        self.past_slots = config.past_slots if past_slots is None else past_slots
        self.static_slots = (
            config.static_slots if static_slots is None else static_slots
        )
        self.columns = build_columns(
            config, self.known_slots, self.past_slots, self.static_slots
        )
        self.col_index = {c: j for j, c in enumerate(self.columns)}
        self.past_nonnumeric = set(past_nonnumeric)
        # Series / target identity (values as given; NaN target id = single target)
        self.series_ids = (
            np.arange(n, dtype=np.float64)
            if series_ids is None
            else np.asarray(series_ids, dtype=np.float64)
        )
        self.target_ids = (
            np.full(n, np.nan)
            if target_ids is None
            else np.asarray(target_ids, dtype=np.float64)
        )

        obs = np.isfinite(y)
        self.obs = obs
        has = obs.any(axis=1)
        first = np.where(has, np.argmax(obs, axis=1), C)
        self.first = first
        y0 = np.where(obs, y, 0.0)
        center = np.where(
            has, y[np.arange(n), np.minimum(first, C - 1)] if C > 0 else 0.0, 0.0
        )
        center = np.where(np.isfinite(center), center, 0.0)
        yc = np.where(obs, y - center[:, None], 0.0)
        self.cs_cnt = _cumsum0(obs.astype(np.float64))
        self.cs_abs = _cumsum0(np.abs(y0))
        self.cs_c = _cumsum0(yc)
        self.cs_c2 = _cumsum0(yc * yc)
        self.cs_nz = _cumsum0((obs & (y0 != 0)).astype(np.float64))
        self.center = center
        tidx = np.arange(C)
        lnz = np.where(obs & (y0 != 0), tidx[None, :], -1)
        self.last_nz = np.maximum.accumulate(lnz, axis=1) if C > 0 else lnz
        s = rules.season
        if any(rules.same_season_ks):
            self.ss_sum = _seasonal_cumsum(y0, s)
            self.ss_cnt = _seasonal_cumsum(obs.astype(np.float64), s)

        # covariates
        self.known = None if known is None else np.asarray(known, dtype=np.float64)
        self.past = None
        if past is not None and self.past_slots > 0:
            p = np.asarray(past, dtype=np.float64)[:, :C, : self.past_slots]
            self.past = p
            pobs = np.isfinite(p)
            self.past_cs = _cumsum0(np.where(pobs, p, 0.0))
            self.past_cn = _cumsum0(pobs.astype(np.float64))
        self.static = None if static is None else np.asarray(static, dtype=np.float64)

        # timestamps: None, shared [Ttot], or per series [n, Ttot] (int64 ns / datetime64)
        self.ts = None
        if timestamps is not None:
            ts = np.asarray(timestamps)
            if ts.dtype.kind == "M":
                ts = ts.astype("datetime64[ns]").astype(np.int64)
            self.ts = ts.astype(np.int64)

        # AutoSeasonal periods on the (truncated) context, as the vanilla featuriser
        if config.default_features and config.seasonal_slots > 0:
            if periods is None:
                maxc = config.max_context_length
                vals = [y[i, max(first[i], C - maxc) :] for i in range(n)]
                periods = detect_periods(vals, config.seasonal_slots)
            self.periods = periods
        else:
            self.periods = None

        # per-series scale at the test origin (guard-layout scale), trend, signatures
        self.trend = self.signatures = None
        if config.detrend or config.signatures:
            ss_ = (
                self.scale_at(np.arange(n), np.full(n, C - 1, dtype=np.int64))
                if C > 0
                else np.ones(n)
            )
            if config.detrend:
                self.trend = fit_trends(y, obs, ss_, C, config.detrend)
            if config.signatures:
                self.signatures = series_signatures(y, obs, ss_, C, rules.season, H)

    def trend_at(self, ii: np.ndarray, dd: np.ndarray) -> np.ndarray | None:
        """Per-row trend (z units) at destination index dd, or None."""
        if self.trend is None:
            return None
        a, b = self.trend[ii, 0], self.trend[ii, 1]
        return a + b * (dd - (self.C - 1))

    # ---------------------------------------------------------------- stats
    def _win(
        self, cs: np.ndarray, ii: np.ndarray, oo: np.ndarray, w: int
    ) -> np.ndarray:
        return cs[ii, oo + 1] - cs[ii, np.maximum(oo + 1 - w, 0)]

    def scale_at(self, ii: np.ndarray, oo: np.ndarray) -> np.ndarray:
        """Robust per-row scale.

        recent = mean|y| over the last max(s, 7) observed steps ending at o
        (zeros included). ref = mean |y| over the *nonzero* observations of the
        series - over the whole context (``scale_floor_ref="context"``, default)
        or up to o (``"origin"``, strictly origin-local). scale =
        max(recent, scale_floor_frac * ref); recent -> ref when the window has no
        observations; scale = 1 when the series has no nonzero observation.

        Using |y| keeps the scale positive for negative / zero-crossing series.
        The nonzero-based floor stops zero runs (store closures, intermittent
        demand) from collapsing the scale: z = y / scale stays <= ~1/frac times
        the typical nonzero level. The context reference is a per-series
        constant over the context (like AutoSeasonal's periods); it never reads
        past the cutoff.
        """
        w = self.rules.scale_window
        rc = self._win(self.cs_cnt, ii, oo, w)
        ra = self._win(self.cs_abs, ii, oo, w)
        if self.config.scale_floor_ref == "origin":
            na = self.cs_abs[ii, oo + 1]
            nn = self.cs_nz[ii, oo + 1]
        else:
            na = self.cs_abs[ii, -1]
            nn = self.cs_nz[ii, -1]
        with np.errstate(divide="ignore", invalid="ignore"):
            ref = np.where(nn > 0, na / np.maximum(nn, 1), 0.0)
            recent = np.where(rc > 0, ra / np.maximum(rc, 1), ref)
        scale = np.maximum(recent, self.config.scale_floor_frac * ref)
        scale = np.where((ref > 0) & np.isfinite(scale), scale, 1.0)
        return np.maximum(scale, 1e-12)

    def clip_band(self, ii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-row sane band for inverse-transformed predictions from the series'
        context: [min - k*range, max + k*range], floored at 0 when the context
        is non-negative. +-inf when disabled or the series has no observations."""
        k = self.config.clip_k
        n = self.n
        lo = np.full(n, -np.inf)
        hi = np.full(n, np.inf)
        if k is not None and self.C > 0:
            with np.errstate(all="ignore"):
                has = self.obs.any(axis=1)
                mn = np.where(
                    has, np.nanmin(np.where(self.obs, self.y, np.inf), axis=1), np.nan
                )
                mx = np.where(
                    has, np.nanmax(np.where(self.obs, self.y, -np.inf), axis=1), np.nan
                )
            rng_ = np.maximum(mx - mn, 0.0)
            rng_ = np.where(rng_ > 0, rng_, np.maximum(np.abs(mx), 1.0))
            lo = np.where(has, mn - k * rng_, -np.inf)
            hi = np.where(has, mx + k * rng_, np.inf)
            lo = np.where(has & (mn >= 0), np.maximum(lo, 0.0), lo)
        return lo[ii], hi[ii]

    # ---------------------------------------------------------------- rows
    def features(
        self, ii: np.ndarray, oo: np.ndarray, hh: np.ndarray, guard_layout: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Feature matrix [rows, cols] (float32) and per-row scale.

        Panel layout: rows (i, o, h), d = o + h. Guard layout: ``oo`` is the
        destination d itself and the scale origin is cutoff - 1.
        """
        cfg, r = self.config, self.rules
        ci = self.col_index
        ii = np.asarray(ii, dtype=np.int64)
        oo = np.asarray(oo, dtype=np.int64)
        hh = np.asarray(hh, dtype=np.int64)
        R = ii.size
        X = np.full((R, len(self.columns)), np.nan, dtype=np.float32)
        C = self.C
        if guard_layout:
            dd = oo
            so = np.full(R, C - 1, dtype=np.int64)
        else:
            dd = oo + hh
            so = oo
        so = np.maximum(so, 0)
        scale = self.scale_at(ii, so) if C > 0 else np.ones(R)

        if cfg.default_features:
            if cfg.index_anchor == "cutoff":
                ri = (dd - (C - 1)).astype(np.float64)
            elif cfg.index_anchor == "first":
                ri = (dd - self.first[ii]).astype(np.float64)
            else:
                raise ValueError(f"unknown index_anchor {cfg.index_anchor!r}")
            X[:, ci["running_index"]] = ri
            if self.ts is not None:
                if self.ts.ndim == 1:
                    tsr = self.ts[dd]
                else:
                    tsr = self.ts[ii, dd]
                cal = calendar_features(tsr.astype("datetime64[ns]"))
                j0 = ci["year"]
                X[:, j0 : j0 + cal.shape[1]] = cal
            if self.periods is not None:
                per = self.periods[ii]
                with np.errstate(divide="ignore", invalid="ignore"):
                    ang = 2 * np.pi * ri[:, None] / per
                ok = np.isfinite(per)
                sn = np.where(ok, np.sin(ang), 0.0)
                cs = np.where(ok, np.cos(ang), 0.0)
                j0 = ci["sin_#0"]
                X[:, j0 : j0 + 2 * per.shape[1] : 2] = sn
                X[:, j0 + 1 : j0 + 2 * per.shape[1] : 2] = cs

        if not guard_layout:
            if "lead" in ci:
                X[:, ci["lead"]] = hh
                X[:, ci["lead_frac"]] = hh / float(self.H)
            y = self.y
            first = self.first[ii]
            # target lags: lag_k = y[o - k + 1] (origin-anchored) or
            # y[d - k] if d - k <= o (target-anchored)
            names = [f"lag_{k}" for k in range(1, cfg.max_short_lag + 1)] + [
                "lag_s",
                "lag_2s",
                "lag_year",
            ]
            target_anchor = cfg.lag_anchor == "target"
            for name, k in zip(names, r.lags):
                if k <= 0:
                    continue
                idx = dd - k if target_anchor else oo - k + 1
                ok = (idx >= 0) & (idx <= oo)
                v = np.full(R, np.nan)
                v[ok] = y[ii[ok], idx[ok]]
                X[:, ci[name]] = v / scale
            if target_anchor:
                ok = oo >= 0
                v = np.full(R, np.nan)
                v[ok] = y[ii[ok], oo[ok]]
                X[:, ci["last_value"]] = v / scale
            # rolling stats over full windows ending at o
            for m, w in zip(cfg.rolling_mults, r.windows):
                if w <= 0:
                    continue
                n_ = _mult_name(m)
                full = oo + 1 - w >= first
                cnt = self._win(self.cs_cnt, ii, oo, w)
                ok = full & (cnt >= 1)
                sc = self._win(self.cs_c, ii, oo, w)
                sc2 = self._win(self.cs_c2, ii, oo, w)
                nz = self._win(self.cs_nz, ii, oo, w)
                with np.errstate(divide="ignore", invalid="ignore"):
                    mc = sc / cnt
                    mean = mc + self.center[ii]
                    var = np.maximum(sc2 / cnt - mc * mc, 0.0)
                    std = np.sqrt(var * cnt / np.maximum(cnt - 1, 1))
                    share = nz / cnt
                X[:, ci[f"rmean_{n_}"]] = np.where(ok, mean / scale, np.nan)
                X[:, ci[f"rstd_{n_}"]] = np.where(ok & (cnt >= 2), std / scale, np.nan)
                X[:, ci[f"rnz_{n_}"]] = np.where(ok, share, np.nan)
            # same-season-position means at the destination, using only <= o
            if any(r.same_season_ks):
                s = r.season
                j0 = -(-hh // s)  # ceil(h / s)
                p0 = dd - j0 * s  # most recent same-position index (<= o)
                for k in r.same_season_ks:
                    if k <= 0:
                        continue
                    lo = p0 - k * s
                    ok = (p0 >= 0) & (p0 - (k - 1) * s >= first)
                    p0c = np.clip(p0, 0, C - 1)
                    loc = np.clip(lo, 0, C - 1)
                    tot = self.ss_sum[ii, p0c] - np.where(
                        lo >= 0, self.ss_sum[ii, loc], 0.0
                    )
                    cnt = self.ss_cnt[ii, p0c] - np.where(
                        lo >= 0, self.ss_cnt[ii, loc], 0.0
                    )
                    ok &= cnt >= 1
                    with np.errstate(divide="ignore", invalid="ignore"):
                        X[:, ci[f"ssmean_{k}"]] = np.where(
                            ok, tot / cnt / scale, np.nan
                        )
            # steps since last nonzero observation
            lnz = self.last_nz[ii, np.clip(oo, 0, C - 1)] if C > 0 else np.full(R, -1)
            X[:, ci["since_nz"]] = np.where(lnz >= 0, oo - lnz, np.nan)
            # past-only covariates: origin-anchored lag 1, lag s, rolling mean s
            if self.past is not None:
                kp = self.past.shape[2]
                for j in range(min(kp, self.past_slots)):
                    X[:, ci[f"past_{j}_lag1"]] = self.past[ii, oo, j]
                    if r.past_lag_s > 0:
                        idx = oo - r.past_lag_s + 1
                        ok = idx >= 0
                        v = np.full(R, np.nan)
                        v[ok] = self.past[ii[ok], idx[ok], j]
                        X[:, ci[f"past_{j}_lags"]] = v
                    if r.past_window > 0 and j not in self.past_nonnumeric:
                        w = r.past_window
                        tot = self._win(self.past_cs[..., j], ii, oo, w)
                        cnt = self._win(self.past_cn[..., j], ii, oo, w)
                        ok = (oo + 1 - w >= 0) & (cnt >= 1)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            X[:, ci[f"past_{j}_rmean_s"]] = np.where(
                                ok, tot / cnt, np.nan
                            )

        if cfg.include_ids:
            X[:, ci["series_id"]] = self.series_ids[ii]
            X[:, ci["target_id"]] = self.target_ids[ii]
        X[:, ci["log_scale"]] = np.log(scale)
        if self.known is not None:
            kk = self.known.shape[2]
            for j in range(min(kk, self.known_slots)):
                X[:, ci[f"known_{j}"]] = self.known[ii, dd, j]
        if self.static is not None:
            for j in range(min(self.static.shape[1], self.static_slots)):
                X[:, ci[f"static_{j}"]] = self.static[ii, j]
        if self.signatures is not None:
            j0 = ci[SIGNATURE_COLUMNS[0]]
            X[:, j0 : j0 + len(SIGNATURE_COLUMNS)] = self.signatures[ii]
        return X, scale

    # ------------------------------------------------------------ enumerate
    def set_lead_range(self, lead_range: tuple[int, int] | None) -> None:
        """Restrict train/test rows to leads h_lo..h_hi (inclusive)."""
        if lead_range is None:
            lead_range = (1, self.H)
        a, b = int(lead_range[0]), int(lead_range[1])
        if not 1 <= a <= b <= self.H:
            raise ValueError(f"lead_range {lead_range} outside 1..{self.H}")
        self.h_lo, self.h_hi = a, b

    def _origin_bounds(self) -> tuple[np.ndarray, int]:
        lo = self.first + self.rules.min_origin_history - 1
        hi = self.C - 1 - self.h_lo  # last origin with an in-context destination
        return lo, hi

    def enumerate_panel(
        self, max_rows: int | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """All valid (i, o, h) in canonical order, origin-thinned above max_rows.

        Thinning rule: if the number of candidate rows exceeds ``max_rows``,
        keep origin o of series i iff (o_max - o + i) % r == 0 with
        r = ceil(total / max_rows). The newest origin of series 0 is always kept,
        and the per-series phase shift spreads kept origins over season phases.
        With ``config.origin_period`` only origins o with (C - 1 - o) % p == 0
        are candidates (test-origin phase; applied before any thinning).
        """
        lo, hi = self._origin_bounds()
        n_o = np.maximum(hi - lo + 1, 0)
        p = self.config.origin_step(self.rules.season, self.H)
        # candidate rows = #{(o, h): lo_i <= o, h_lo <= h <= h_hi, o + h <= C - 1}
        total = 0
        for h in range(self.h_lo, self.h_hi + 1):
            total += int(np.maximum(self.C - 1 - h - lo + 1, 0).sum())
        total = -(-total // p)
        stride = 1
        if max_rows is not None and total > max_rows:
            stride = int(math.ceil(total / max_rows))
        ii_l, oo_l = [], []
        for i in range(self.n):
            if n_o[i] <= 0:
                continue
            o = np.arange(lo[i], hi + 1, dtype=np.int64)
            if p > 1:
                o = o[((self.C - 1 - o) % p) == 0]
            if stride > 1:
                o = o[((hi - o + i) % stride) == 0]
            ii_l.append(np.full(o.size, i, dtype=np.int64))
            oo_l.append(o)
        if not ii_l:
            e = np.zeros(0, dtype=np.int64)
            return e, e, e, {"candidates": int(total), "stride": stride}
        io = np.concatenate(ii_l)
        oo = np.concatenate(oo_l)
        h = np.arange(self.h_lo, self.h_hi + 1, dtype=np.int64)
        valid = (oo[:, None] + h[None, :]) <= self.C - 1
        dd = np.minimum(oo[:, None] + h[None, :], self.C - 1)
        valid &= self.obs[io[:, None], dd]
        r_, c_ = np.nonzero(valid)
        ii, oo, hh = io[r_], oo[r_], h[c_]
        info = {"candidates": int(total), "stride": stride}
        return ii, oo, hh, info

    def count_panel_rows(self) -> np.ndarray:
        """Unthinned training-row counts per (series, lead), shape (n, H).

        Equals ``np.bincount`` over ``enumerate_panel(None)`` with all leads
        (and the same ``origin_period`` filter), but uses prefix sums over the
        observed mask, so memory stays O(n * C) instead of O(rows)."""
        H, C = self.H, self.C
        out = np.zeros((self.n, H), dtype=np.int64)
        if C <= 0 or self.n == 0:
            return out
        lo = self.first + self.rules.min_origin_history - 1
        p = self.config.origin_step(self.rules.season, H)
        d = np.arange(C)
        cache: dict[int, np.ndarray] = {}
        rows = np.arange(self.n)
        for h in range(1, H + 1):
            # destination d = o + h is observed, o >= lo_i, o + h <= C - 1 and
            # (C - 1 - o) % p == 0, i.e. (C - 1 - d) % p == (-h) % p
            r = (-h) % p
            cs = cache.get(r)
            if cs is None:
                if p == 1:
                    cs = self.cs_cnt
                else:
                    cs = _cumsum0(self.obs & (((C - 1 - d) % p) == r)[None, :])
                cache[r] = cs
            start = np.clip(lo + h, 0, C)
            out[:, h - 1] = (cs[:, C] - cs[rows, start]).astype(np.int64)
        return out

    def enumerate_guard(self, max_rows: int | None) -> tuple[np.ndarray, np.ndarray]:
        """Observed context steps (i, t), thinned with a fixed stride above max_rows."""
        ii, tt = np.nonzero(self.obs)
        if max_rows is None or ii.size <= max_rows:
            return ii, tt
        stride = int(math.ceil(ii.size / max_rows))
        keep = ((self.C - 1 - tt + ii) % stride) == 0
        return ii[keep], tt[keep]

    # ---------------------------------------------------------------- build
    def build(
        self,
        max_rows: int | None,
        lead_range: tuple[int, int] | None = None,
    ) -> dict:
        """Train/test matrices: full enumeration with deterministic thinning
        above max_rows.
        ``lead_range`` restricts training and test rows to those leads (direct /
        bucketed layouts); guard-layout training rows do not depend on it."""
        self.set_lead_range(lead_range)
        guard = self.rules.guard
        if self.trend is not None and not guard:
            raise ValueError("detrend requires the guard / default-features layout")
        info: dict = {}
        if guard:
            ii, oo = self.enumerate_guard(max_rows)
            hh = np.zeros_like(ii)
        else:
            ii, oo, hh, info = self.enumerate_panel(max_rows)
        X_train, scale_tr = self.features(ii, oo, hh, guard)
        d = oo if guard else oo + hh
        y_raw = self.y[ii, d] if ii.size else np.zeros(0)
        off_tr = self.trend_at(ii, d)
        y_train = forward_target(y_raw, scale_tr, self.config.target_transform, off_tr)
        # test rows: origin cutoff - 1, all leads, source-major (i, h)
        nh = self.h_hi - self.h_lo + 1
        ti = np.repeat(np.arange(self.n, dtype=np.int64), nh)
        th = np.tile(np.arange(self.h_lo, self.h_hi + 1, dtype=np.int64), self.n)
        to = np.full(ti.size, self.C - 1, dtype=np.int64)
        if guard:
            X_test, scale_te = self.features(ti, to + th, th, True)
        else:
            X_test, scale_te = self.features(ti, to, th, False)
        y_test_raw = self.y_future[ti, th - 1]
        off_te = self.trend_at(ti, to + th)
        y_test = forward_target(
            y_test_raw, scale_te, self.config.target_transform, off_te
        )
        return {
            "X_train": X_train,
            "y_train": y_train,
            "X_test": X_test,
            "y_test": y_test,
            "scale_train": scale_tr,
            "scale_test": scale_te,
            "clip_test": self.clip_band(ti),
            "offset_test": off_te,
            "post_test": self.post_flags(ti),
            "train_rows": (ii, oo, hh),
            "test_rows": (ti, to, th),
            "info": info,
        }

    def post_flags(self, ii: np.ndarray) -> dict | None:
        """Per-row postprocessing flags from each series' observed context:
        "integer" (integer-valued, >= 7 positive values), "nonneg" (no
        negative value) and "zero_run" (last ``zero_guard_steps`` observed
        values all 0). None when no postprocessing is configured."""
        cfg = self.config
        if not (
            cfg.round_integers or cfg.zero_threshold is not None or cfg.zero_guard_steps
        ):
            return None
        y = np.where(self.obs, self.y, np.nan)
        with np.errstate(invalid="ignore"):
            frac = np.abs(y - np.round(y))
            integer = np.nanmax(np.where(self.obs, frac, 0.0), axis=1) <= 1e-6
            integer &= (np.where(self.obs, y, 0.0) > 0).sum(axis=1) >= 7
            nonneg = ~(np.where(self.obs, y, 0.0) < 0).any(axis=1)
        zero_run = np.zeros(self.n, dtype=bool)
        k = int(cfg.zero_guard_steps or 0)
        if k > 0:
            for i in range(self.n):
                v = self.y[i, self.obs[i]]
                zero_run[i] = v.size >= k and bool(np.all(v[-k:] == 0))
        return {"integer": integer[ii], "nonneg": nonneg[ii], "zero_run": zero_run[ii]}
