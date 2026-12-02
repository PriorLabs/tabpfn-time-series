"""Spec, config, plan and table containers for the panel featuriser."""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class PanelSpec:
    """What the data is. ``None`` fields are inferred by ``PanelFeaturizer.plan``.

    Attributes:
        id_col: Series identifier column.
        timestamp_col: Timestamp column.
        target_cols: One or more target columns. Each (series, target) pair is a
            pooled series; pooled order is source-major (all targets of the first
            series, then the next series), which is the order fev's
            ``combine_univariate_predictions_to_multivariate`` expects.
        horizon: Forecast horizon H.
        freq: Pandas frequency string; inferred from timestamps when ``None``.
        seasonality: Season length s in steps. When ``None`` it is taken from a
            frequency table and checked by FFT on the pooled target.
        past_covariates / known_covariates / static_cols: Covariate roles. When
            ``None`` they are inferred: constant within every series -> static,
            observed in ``future_df`` -> known, otherwise past-only.
    """

    id_col: str = "item_id"
    timestamp_col: str = "timestamp"
    target_cols: list[str] = field(default_factory=lambda: ["target"])
    horizon: int = 1
    freq: str | None = None
    seasonality: int | None = None
    past_covariates: list[str] | None = None
    known_covariates: list[str] | None = None
    static_cols: list[str] | None = None
    name: str | None = None  # label used in warnings / the card (e.g. task name)


@dataclass
class PanelConfig:
    """How to featurise. Every field that shapes the column schema is here, so
    the schema is determined by the config alone.

    The default is direct forecasting: one model per lead
    (``lead_mode="direct"``) on lags anchored at the forecast origin.

    Schema-shaping fields: ``lead_mode`` (only "direct" drops the two lead
    columns), ``lag_anchor`` ("target" adds ``last_value``),
    ``default_features``, ``seasonal_slots``,
    ``max_short_lag``, ``rolling_mults``, ``same_season_ks``, ``known_slots``,
    ``past_slots``, ``static_slots``.
    """

    # --- default (vanilla TabPFN-TS) block -------------------------------
    default_features: bool = True  # running index + calendar + AutoSeasonal
    seasonal_slots: int = 12  # AutoSeasonal sin/cos pairs (vanilla max_top_k)

    # --- panel block ------------------------------------------------------
    panel_features: bool = True  # False = default-features table (guard layout)
    # Horizon layout: "direct" (default) = one model per lead h, trained on rows
    # (origin o, destination o + h), no lead columns; "feature" = one model,
    # lead (and lead/H) are features; "bucketed" = one model per contiguous
    # lead bucket (n_lead_buckets), lead a feature within the bucket.
    lead_mode: str = "direct"
    n_lead_buckets: int = 4
    max_short_lag: int = 7  # lags 1..min(s, max_short_lag)
    rolling_mults: tuple[int, ...] = (1, 4, 13)  # windows m * s
    same_season_ks: tuple[int, ...] = (1, 4, 8, 13)  # k-season means
    # Lag anchoring. "origin": lag_k = y[o - k + 1] (k steps back from the
    # origin). "target": lag_k = y[d - k] for destination d = o + h, NaN unless
    # d - k <= o, so a column means the same at every lead (lag_s = same phase
    # one season before the target); adds ``last_value`` = y[o].
    lag_anchor: str = "origin"
    # Training origins. None: every origin. "phase": only o with
    # (cutoff - 1 - o) % p == 0, p = s * ceil(H / s): origins share the test
    # origin's season phase and each destination is reached by at most one
    # origin. An int sets p directly.
    origin_period: int | str | None = None
    lag_feasible_frac: float = 0.5  # drop lags/windows > frac * history
    guard_k: float = 3.0  # guard if median history < guard_k * (H + s)
    min_origin_history: int | None = None  # None -> max(2, min(s, 7))

    # --- covariate slots (fixed schema; NaN padded) -----------------------
    known_slots: int = 8
    past_slots: int = 4
    static_slots: int = 8
    expand_slots: bool = True  # DataFrame path widens slots to fit the data

    # --- scaling ----------------------------------------------------------
    scale_window_min: int = 7  # scale = mean|y| over last max(s, 7) obs
    scale_floor_frac: float = 0.1  # ... floored at 0.1 * mean |y| of nonzero obs
    scale_floor_ref: str = "context"  # nonzero mean over "context" or up to "origin"
    clip_k: float | None = 1.0  # clip inverse to [min - k*range, max + k*range]
    target_transform: str = "signlog"  # "signlog" or "none"
    # Optional postprocessing of the inverse-transformed median and quantiles
    # (all keep the quantiles ordered; off by default):
    # round_integers: round series whose observed context is integer-valued
    #   with at least 7 positive values (count data).
    # zero_threshold: values below it become 0 on non-negative series.
    # zero_guard_steps: a series whose last k observed values are all 0 is
    #   forecast as 0.
    round_integers: bool = False
    zero_threshold: float | None = None
    zero_guard_steps: int | None = None
    # Per-series trend removal (guard / default-features layout only).
    # "linear": robust Theil-Sen line on z = y / series scale over the
    # context, subtracted from the training targets before the transform and
    # added back to every predicted quantile (each series keeps its own trend
    # extrapolation while the pooled model learns the residual).
    detrend: str | None = None

    # --- rows -------------------------------------------------------------
    # row_policy="split" (default): a table of n <= fit_max_rows rows is one
    # fit whose estimators each see min(n, max(n // n_estimators,
    # estimator_min_rows)) rows (native SUBSAMPLE_SAMPLES, only when < n); a
    # larger table is split into ceil(n / fit_max_rows) fits by whole series
    # (no series is split across fits). No lead-mode switch, no thinning.
    # row_policy="budget" (legacy): SUBSAMPLE_SAMPLES = row_budget above
    # row_budget, with the max_pooled_rows direct switch / thinning below.
    row_policy: str = "split"
    fit_max_rows: int = 4_000_000
    estimator_min_rows: int = 300_000
    # Legacy ("budget") rows TabPFN sees per fit: native inference_config
    # SUBSAMPLE_SAMPLES = min(row_budget, n_rows).
    row_budget: int = 300_000
    # Legacy ("budget"): largest table we materialise. If the lead-as-feature
    # (or bucket) table would exceed it, the window switches to
    # lead_mode="direct" (warning + card entry); if a single per-lead table
    # still exceeds it, origins are thinned deterministically.
    max_pooled_rows: int = 2_000_000
    max_context_length: int = 32768  # per-series context truncation

    # --- plan -------------------------------------------------------------
    fft_check: bool = True  # FFT season check when no explicit seasonality
    include_ids: bool = True  # raw series_id / target_id columns (categorical)
    # running_index origin: "first" = steps since the series' first
    # observation (vanilla); "cutoff" = t - (cutoff - 1), so every series is
    # aligned at the forecast origin (context <= 0, test rows 1..H). The
    # AutoSeasonal sin/cos use the same index.
    index_anchor: str = "first"
    # Scale-free per-series signature statics (SIGNATURE_COLUMNS), computed per
    # window from the context only.
    signatures: bool = False

    def to_dict(self) -> dict:
        return _jsonable(dataclasses.asdict(self))

    def estimator_rows(self, n_rows: int, n_estimators: int | str | None) -> int:
        """Rows each estimator sees under ``row_policy`` (== n_rows: no subsampling).

        ``n_estimators="auto"`` (or None) counts as TabPFN's default ensemble size."""
        n = int(n_rows)
        if self.row_policy == "split":
            k = _resolve_n_estimators(n_estimators)
            per = max(n // max(k, 1), int(self.estimator_min_rows))
            return min(n, per)
        if self.row_policy == "budget":
            return min(n, int(self.row_budget))
        raise ValueError(f"unknown row_policy {self.row_policy!r}")

    def origin_step(self, season: int, horizon: int) -> int:
        """Origin period p for ``origin_period`` (1 = every origin)."""
        if self.origin_period is None:
            return 1
        if self.origin_period == "phase":
            s = max(int(season), 1)
            return s * math.ceil(int(horizon) / s)
        p = int(self.origin_period)
        if p < 1:
            raise ValueError(f"origin_period must be >= 1, got {p}")
        return p

    def lead_ranges(self, horizon: int) -> list[tuple[int, int]]:
        """Inclusive lead ranges, one model each, for ``lead_mode``."""
        H = int(horizon)
        if self.lead_mode == "feature":
            return [(1, H)]
        if self.lead_mode == "direct":
            return [(h, h) for h in range(1, H + 1)]
        if self.lead_mode == "bucketed":
            parts = np.array_split(
                np.arange(1, H + 1), max(1, min(self.n_lead_buckets, H))
            )
            return [(int(p[0]), int(p[-1])) for p in parts if len(p)]
        raise ValueError(f"unknown lead_mode {self.lead_mode!r}")


@dataclass
class PanelPlan:
    """The per-task "card": everything inferred, JSON-serialisable."""

    id_col: str
    timestamp_col: str
    target_cols: list[str]
    horizon: int
    freq: str | None
    season: int
    season_source: str
    steps_per_year: int | None
    known_covariates: list[str]
    past_covariates: list[str]
    static_cols: list[str]
    string_covariates: list[str]  # non-numeric covariates, passed raw
    role_source: dict[str, str]
    n_series: int
    n_targets: int
    n_pooled: int
    median_history: float
    guard: bool
    guard_reason: str
    lags: list[int]
    windows: list[int]
    same_season_ks: list[int]
    past_lag_s: int
    past_window: int
    scale_window: int
    min_origin_history: int
    known_slots: int
    past_slots: int
    static_slots: int
    columns: list[str]
    categorical_cols: list[str]
    config: dict
    fft: dict | None = None
    layout: dict | None = None  # large-table decisions (pooled + per-series)
    lead_mode: str = "feature"  # configured
    lead_mode_effective: str = "feature"  # used for pooled tables
    lead_mode_reason: str = ""
    per_series_lead_mode_effective: str = "feature"
    gate: dict | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return _jsonable(dataclasses.asdict(self))

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_dict(cls, d: dict) -> "PanelPlan":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class PanelTables:
    """Model-ready tables for one window.

    ``y_train`` is in transformed space (``sign(z) * log1p(|z|)``, z = y / scale);
    ``inverse_transform`` maps predictions for ``X_test`` rows back to the
    original scale. Row order of ``X_test`` / ``test_index`` is source-major:
    series (first-appearance order) -> target -> lead.
    """

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    test_index: pd.DataFrame
    categorical_cols: list[str]
    columns: list[str]
    scale_test: np.ndarray
    plan: PanelPlan | None = None
    clip_test: tuple[np.ndarray, np.ndarray] | None = None
    train_meta: dict | None = None
    offset_test: np.ndarray | None = None  # per-row trend (z units) added back
    # Per test row flags for postprocessing: "integer", "nonneg", "zero_run".
    post_test: dict | None = None

    def inverse_transform(self, pred: np.ndarray) -> np.ndarray:
        """Map predictions [n_test, ...] in transformed space to original scale."""
        from tabpfn_time_series.panel.core import inverse_target, postprocess

        config = self.plan.config if self.plan else {}
        out = inverse_target(
            np.asarray(pred, dtype=np.float64),
            self.scale_test,
            config.get("target_transform", "signlog"),
            clip=self.clip_test,
            offset=self.offset_test,
        )
        return postprocess(out, self.post_test, config)

    @property
    def categorical_idx(self) -> list[int]:
        """Positions of ``categorical_cols`` (``categorical_features_indices``)."""
        return [self.columns.index(c) for c in self.categorical_cols]


DEFAULT_N_ESTIMATORS = 8  # TabPFN's ensemble size for n_estimators="auto"


def _resolve_n_estimators(n_estimators: int | str | None) -> int:
    if n_estimators is None or n_estimators == "auto":
        try:
            from tabpfn.preprocessing.ensemble import DEFAULT_N_ESTIMATORS as k

            return int(k)
        except ImportError:  # pragma: no cover - older tabpfn layouts
            return DEFAULT_N_ESTIMATORS
    return int(n_estimators)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, float):
        return None if not np.isfinite(obj) else obj
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj
