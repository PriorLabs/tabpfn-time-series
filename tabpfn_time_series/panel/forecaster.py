"""TabPFN forecaster on panel tables: pooled / per-series fits, optional gate,
and the stock default-features adapter ("vanilla") for comparison/gating."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from tabpfn_time_series.defaults import DEFAULT_QUANTILE_CONFIG
from tabpfn_time_series.panel.config import PanelPlan, PanelSpec, PanelTables
from tabpfn_time_series.panel.featurizer import PanelFeaturizer


def _key(p: int) -> str:
    # Zero-padded so lexical order == pooled (source-major) order.
    return f"{p:09d}"


def _scaled_ql(
    truth: np.ndarray, qpred: np.ndarray, quantiles: list[float], scale: np.ndarray
) -> float:
    """Mean over series of (mean pinball loss / seasonal-naive MAE) (fev SQL style).

    truth [n, H], qpred [n, Q, H], scale [n]."""
    q = np.asarray(quantiles)[None, :, None]
    diff = truth[:, None, :] - qpred
    loss = np.maximum(q * diff, (q - 1) * diff)
    per = 2 * np.nanmean(loss, axis=(1, 2))
    ok = np.isfinite(per) & np.isfinite(scale) & (scale > 0)
    if not ok.any():
        return float("nan")
    return float(np.mean(per[ok] / scale[ok]))


# KV-cache fit mode for the pooled fits; override with tabpfn_model_config.
PANEL_FIT_MODE = "fit_with_cache"


class PanelForecaster:
    """Forecast a window with TabPFN on panel tables.

    By default all series are pooled into one table per lead (direct
    forecasting, see ``PanelConfig``) and fitted with the package's pinned
    TabPFN checkpoint, with ``fit_mode="fit_with_cache"`` (KV cache: the
    training rows are encoded once at fit time and test rows are chunked
    automatically at predict time). The forecaster is checkpoint-agnostic: any ``model_path``
    accepted by ``TabPFNRegressor`` (as for ``TabPFNTSPipeline``) can be set in
    ``tabpfn_model_config``.

    Args:
        tabpfn_model_config: ``TabPFNRegressor`` keyword arguments (for example
            ``{"model_path": ..., "n_estimators": 8}``). A missing
            ``model_path`` resolves to ``TABPFN_MODEL_VERSION``; a missing
            ``fit_mode`` defaults to ``PANEL_FIT_MODE`` ("fit_with_cache").
        featurizer: ``PanelFeaturizer`` (default config if ``None``).
        gate: if True, backtest the default-features adapter against the panel
            arm on the last H steps of the context (one extra run each) and use
            the arm with the lower scaled quantile loss (ties -> default).
        mode: "pooled" (one fit per window and lead range) or "per_series"
            (one fit per pooled series, batched with ``predict_batched``).
        mase_seasonality: season for the gate's scale (default: plan season).
        model: a ready ``TabPFNRegressor`` (or compatible object), used as a
            template and cloned per fit; overrides ``tabpfn_model_config``.
    """

    def __init__(
        self,
        tabpfn_model_config: dict | None = None,
        featurizer: PanelFeaturizer | None = None,
        gate: bool = False,
        mode: str = "pooled",
        max_batch_rows: int = 65536,
        vanilla_context_length: int = 32768,
        mase_seasonality: int | None = None,
        model: Any = None,
    ) -> None:
        if model is None:
            from tabpfn import TabPFNRegressor

            from tabpfn_time_series.defaults import (
                TABPFN_DEFAULT_CONFIG,
                resolve_default_model_path,
            )

            config = (
                TABPFN_DEFAULT_CONFIG
                if tabpfn_model_config is None
                else tabpfn_model_config
            )
            config = {"fit_mode": PANEL_FIT_MODE, **config}
            model = TabPFNRegressor(**resolve_default_model_path(config, client=False))
        elif tabpfn_model_config is not None:
            raise ValueError("pass either tabpfn_model_config or model, not both")
        if mode not in ("pooled", "per_series"):
            raise ValueError(f"mode must be 'pooled' or 'per_series', got {mode!r}")
        self.model = model
        self.featurizer = featurizer or PanelFeaturizer()
        self.gate = gate
        self.mode = mode
        self.max_batch_rows = max_batch_rows
        self.vanilla_context_length = vanilla_context_length
        self.mase_seasonality = mase_seasonality
        self.last_plan: PanelPlan | None = None
        self.last_stats: dict = {}

    # ------------------------------------------------------------ regressors
    def _regressor(self, n_train: int, cat_idx: list[int], budget: int) -> Any:
        from sklearn.base import clone

        reg = clone(self.model)
        params = reg.get_params()
        ic = dict(params.get("inference_config") or {})
        # Native SUBSAMPLE_SAMPLES only when estimators see fewer than all rows.
        # "split": min(n, max(n // n_estimators, estimator_min_rows));
        # "budget" (legacy): min(n, budget).
        ic.pop("SUBSAMPLE_SAMPLES", None)
        cfg = self.featurizer.config
        if cfg.row_policy == "split":
            k = cfg.estimator_rows(n_train, params.get("n_estimators"))
        else:
            k = min(int(n_train), int(budget))
        if k < n_train:
            ic["SUBSAMPLE_SAMPLES"] = int(k)
        reg.set_params(
            categorical_features_indices=list(cat_idx) or None,
            ignore_pretraining_limits=True,
            inference_config=ic or None,
        )
        return reg

    @staticmethod
    def _keep_columns(Xs: list[pd.DataFrame]) -> list[str]:
        """Columns that are not entirely missing in every training table of a
        group (unused slots, guard-disabled features)."""
        keep = np.zeros(Xs[0].shape[1], dtype=bool)
        for X in Xs:
            keep |= X.notna().any(axis=0).to_numpy()
        return [c for c, k in zip(Xs[0].columns, keep) if k]

    @staticmethod
    def _cat_idx(cols: list[str], categorical_cols: list[str]) -> list[int]:
        """Positions of the raw categorical columns (string statics / covariates)
        among the columns passed to TabPFN; values are passed unencoded."""
        return [cols.index(c) for c in categorical_cols if c in cols]

    def _fit_predict(
        self, tables: PanelTables, quantiles: list[float], budget: int
    ) -> np.ndarray:
        """[n_test, 1 + Q] (median, quantiles) in transformed space."""
        y = np.asarray(tables.y_train, dtype=np.float64)
        n_q = len(quantiles)
        if len(y) == 0:
            return np.zeros((len(tables.X_test), 1 + n_q))
        cols = self._keep_columns([tables.X_train])
        reg = self._regressor(
            len(y), self._cat_idx(cols, tables.categorical_cols), budget
        )
        reg.fit(tables.X_train[cols], y)
        out = reg.predict(tables.X_test[cols], output_type="main", quantiles=quantiles)
        return np.column_stack([out["median"], *out["quantiles"]])

    # ------------------------------------------------------------------ arms
    def _assemble(
        self, tables_list: list[PanelTables], preds: list[np.ndarray], quantiles
    ) -> pd.DataFrame:
        """Inverse-transform and order rows source-major (pooled series, lead)."""
        frames, pools = [], []
        for t, p in zip(tables_list, preds):
            orig = t.inverse_transform(p)
            df = t.test_index.copy()
            df["predictions"] = orig[:, 0]
            for k, q in enumerate(quantiles):
                df[str(q)] = orig[:, k + 1]
            frames.append(df)
            pools.append(np.asarray(t.train_meta["test_pool"]))
        out = pd.concat(frames, ignore_index=True)
        order = np.lexsort((out["lead"].to_numpy(), np.concatenate(pools)))
        return out.iloc[order].reset_index(drop=True)

    def _panel_pooled(self, context_df, future_df, plan, quantiles) -> pd.DataFrame:
        if self.featurizer.config.row_policy == "split":
            return self._panel_pooled_split(context_df, future_df, plan, quantiles)
        tables_list = self.featurizer.transform_ranges(context_df, future_df, plan)
        budget = self.featurizer.config.row_budget
        preds = [self._fit_predict(t, quantiles, budget) for t in tables_list]
        self.last_stats.update(
            n_train=int(sum(len(t.y_train) for t in tables_list)),
            n_test=int(sum(len(t.X_test) for t in tables_list)),
            stride=max(
                int((t.train_meta or {}).get("stride") or 1) for t in tables_list
            ),
            fits=len(tables_list),
            lead_ranges=len(tables_list),
        )
        return self._assemble(tables_list, preds, quantiles)

    def _panel_pooled_split(
        self, context_df, future_df, plan, quantiles
    ) -> pd.DataFrame:
        """row_policy="split": one fit per (series group, lead range); training
        tables are dropped after each fit."""
        budget = self.featurizer.config.row_budget
        done, preds, fits = [], [], []
        n_train = n_test = 0
        for t in self.featurizer.iter_group_tables(context_df, future_df, plan):
            n = len(t.y_train)
            t0 = time.monotonic()
            preds.append(self._fit_predict(t, quantiles, budget))
            n_est = self.model.get_params().get("n_estimators")
            fits.append(
                {
                    "rows": n,
                    "test_rows": len(t.X_test),
                    "estimator_rows": self.featurizer.config.estimator_rows(n, n_est),
                    "group": t.train_meta.get("group", 0),
                    "n_groups": t.train_meta.get("n_groups", 1),
                    "seconds": round(time.monotonic() - t0, 1),
                }
            )
            n_train += n
            n_test += len(t.X_test)
            t.X_train = t.X_train.iloc[:0]
            t.y_train = t.y_train[:0]
            done.append(t)
        self.last_stats.update(
            n_train=n_train,
            n_test=n_test,
            fits=len(fits),
            n_groups=max((f["n_groups"] for f in fits), default=1),
            fit_details=fits,
        )
        return self._assemble(done, preds, quantiles)

    def _panel_per_series(self, context_df, future_df, plan, quantiles) -> pd.DataFrame:
        """Streamed: series tables are built lazily and flushed to
        ``predict_batched`` as soon as a same-shape batch is full, so memory is
        bounded by one batch per distinct shape. Each table is first thinned to
        ``config.max_pooled_rows`` (deterministic origin stride, after the
        direct-mode switch), then TabPFN subsamples ``config.row_budget``
        rows natively."""
        budget = self.featurizer.config.row_budget
        q1 = 1 + len(quantiles)
        done_tables: list[PanelTables] = []  # test-side only (X_train dropped)
        preds: list[np.ndarray | None] = []
        pending: dict = defaultdict(list)
        stats = {"n_train": 0, "n_test": 0, "fits": 0, "calls": 0}

        def flush(shape) -> None:
            batch = pending.pop(shape, [])
            if not batch:
                return
            Xs = [x for _, x, _, _ in batch]
            cols = self._keep_columns(Xs)
            t0 = done_tables[batch[0][0]]
            reg = self._regressor(
                shape[0], self._cat_idx(cols, t0.categorical_cols), budget
            )
            outs = reg.predict_batched(
                [x[cols] for x in Xs],
                [y for _, _, y, _ in batch],
                [xt[cols] for _, _, _, xt in batch],
                output_type="main",
                quantiles=quantiles,
            )
            stats["calls"] += 1
            for (k, *_), out in zip(batch, outs):
                preds[k] = np.column_stack([out["median"], *out["quantiles"]])

        for per_range in self.featurizer.iter_series_tables(
            context_df, future_df, plan
        ):
            for t in per_range:
                k = len(done_tables)
                X, Xt = t.X_train, t.X_test
                y = np.asarray(t.y_train, dtype=np.float64)
                stats["n_train"] += len(y)
                stats["n_test"] += len(Xt)
                stats["fits"] += 1
                t.X_train = t.X_train.iloc[:0]
                done_tables.append(t)
                preds.append(None)
                if len(y) == 0:
                    preds[k] = np.zeros((len(Xt), q1))
                    continue
                shape = (len(y), len(Xt))
                pending[shape].append((k, X, y, Xt))
                per_call = max(
                    1, self.max_batch_rows // (min(shape[0], budget) + shape[1])
                )
                if len(pending[shape]) >= per_call:
                    flush(shape)
        for shape in list(pending):
            flush(shape)
        self.last_stats.update(stats)
        return self._assemble(done_tables, preds, quantiles)

    def _vanilla(self, context_df, future_df, spec, plan, quantiles) -> pd.DataFrame:
        frame = vanilla_forecast(
            self.model,
            context_df,
            future_df,
            spec,
            plan.known_covariates,
            quantiles,
            max_context_length=self.vanilla_context_length,
            max_batch_rows=self.max_batch_rows,
        )
        return frame

    def run_arm(
        self, arm: str, context_df, future_df, spec, plan, quantiles
    ) -> pd.DataFrame:
        if arm == "vanilla":
            return self._vanilla(context_df, future_df, spec, plan, quantiles)
        if arm == "panel_pooled":
            return self._panel_pooled(context_df, future_df, plan, quantiles)
        if arm == "panel_per_series":
            return self._panel_per_series(context_df, future_df, plan, quantiles)
        raise ValueError(arm)

    @property
    def panel_arm(self) -> str:
        return "panel_pooled" if self.mode == "pooled" else "panel_per_series"

    # ------------------------------------------------------------------ gate
    def gate_choice(
        self, context_df, future_df, spec: PanelSpec, plan: PanelPlan, quantiles
    ) -> dict:
        """Backtest vanilla vs the panel arm on the last H context steps."""
        H = int(spec.horizon)
        idc, tsc = spec.id_col, spec.timestamp_col
        ctx = context_df.copy()
        ctx["__ts"] = pd.to_datetime(ctx[tsc])
        ctx["__pos"] = (
            ctx.sort_values("__ts").groupby(idc, sort=False).cumcount(ascending=False)
        )
        bt_future = ctx[ctx["__pos"] < H].drop(columns=["__ts", "__pos"])
        bt_ctx = ctx[ctx["__pos"] >= H].drop(columns=["__ts", "__pos"])
        long_enough = bt_ctx.groupby(idc, sort=False).size()
        long_enough = long_enough[long_enough >= 2].index
        card: dict = {"arms": ["vanilla", self.panel_arm]}
        if len(long_enough) == 0:
            card.update(choice="vanilla", reason="no series long enough for a backtest")
            return card
        bt_ctx = bt_ctx[bt_ctx[idc].isin(long_enough)]
        bt_future = bt_future[bt_future[idc].isin(long_enough)]
        truth = bt_future.sort_values([idc, tsc])
        fut_in = bt_future.drop(
            columns=[
                c
                for c in spec.target_cols + list(plan.past_covariates)
                if c in bt_future.columns
            ]
        )
        try:
            bt_plan = self.featurizer.plan(bt_ctx, _spec_from_plan(spec, plan), fut_in)
        except Exception as exc:  # pragma: no cover - defensive
            card.update(choice="vanilla", reason=f"backtest plan failed: {exc!r}")
            return card
        m = self.mase_seasonality or plan.season
        # truth and scales in source-major (series, target) order
        src = pd.unique(bt_ctx[idc])
        truth_arr, scales = [], []
        for sid in src:
            g = truth[truth[idc] == sid]
            c = bt_ctx[bt_ctx[idc] == sid].sort_values(tsc)
            for tcol in spec.target_cols:
                v = pd.to_numeric(g[tcol], errors="coerce").to_numpy(float)[:H]
                v = np.pad(v, (0, H - len(v)), constant_values=np.nan)
                truth_arr.append(v)
                hist = pd.to_numeric(c[tcol], errors="coerce").to_numpy(float)
                mm = m if len(hist) > m else 1
                d = (
                    np.abs(hist[mm:] - hist[:-mm])
                    if len(hist) > mm
                    else np.array([np.nan])
                )
                scales.append(np.nanmean(d) if np.isfinite(d).any() else np.nan)
        truth_arr = np.asarray(truth_arr)
        scales = np.asarray(scales)
        scores, secs = {}, {}
        for arm in card["arms"]:
            t0 = time.monotonic()
            try:
                pred = self.run_arm(arm, bt_ctx, fut_in, spec, bt_plan, quantiles)
                q = np.stack([pred[str(qq)].to_numpy() for qq in quantiles], axis=0)
                q = q.reshape(len(quantiles), -1, H).transpose(1, 0, 2)
                scores[arm] = _scaled_ql(truth_arr, q, quantiles, scales)
            except Exception as exc:  # pragma: no cover - defensive
                scores[arm] = float("nan")
                card.setdefault("errors", {})[arm] = repr(exc)
            secs[arm] = time.monotonic() - t0
        a, b = card["arms"]
        sa, sb = scores[a], scores[b]
        choice = b if (np.isfinite(sb) and (not np.isfinite(sa) or sb < sa)) else a
        card.update(
            choice=choice,
            backtest_sql=scores,
            backtest_seconds=secs,
            mase_seasonality=int(m),
        )
        return card

    # ---------------------------------------------------------------- public
    def predict_df(
        self,
        context_df: pd.DataFrame,
        future_df: pd.DataFrame | None,
        spec: PanelSpec,
        quantiles: list[float] | None = None,
        plan: PanelPlan | None = None,
        arm: str | None = None,
    ) -> pd.DataFrame:
        """Forecast; returns test_index columns + ``predictions`` + one column per
        quantile (str(q)), rows in source-major (series, target, lead) order."""
        quantiles = [float(q) for q in (quantiles or DEFAULT_QUANTILE_CONFIG)]
        self.last_stats = {}
        plan = plan or self.featurizer.plan(context_df, spec, future_df)
        if arm is None:
            arm = self.panel_arm
            if self.gate:
                card = self.gate_choice(context_df, future_df, spec, plan, quantiles)
                plan.gate = card
                arm = card["choice"]
        plan.notes = list(plan.notes) + [f"arm={arm}"]
        self.last_plan = plan
        t0 = time.monotonic()
        out = self.run_arm(arm, context_df, future_df, spec, plan, quantiles)
        self.last_stats.update(arm=arm, seconds=time.monotonic() - t0)
        return out

    def predict_fev(
        self,
        window: Any,
        quantiles: list[float] | None = None,
        seasonality: int | None = None,
        arm: str | None = None,
    ):
        """Forecast a ``fev.EvaluationWindow``; returns fev's multivariate
        ``datasets.DatasetDict`` (via ``combine_univariate_predictions_to_multivariate``)."""
        context_df, future_df, spec = fev_window_frames(window, seasonality)
        quantiles = [float(q) for q in (quantiles or DEFAULT_QUANTILE_CONFIG)]
        pred = self.predict_df(context_df, future_df, spec, quantiles, arm=arm)
        return pack_fev_predictions(pred, spec, quantiles)


def _spec_from_plan(spec: PanelSpec, plan: PanelPlan) -> PanelSpec:
    """Spec for a backtest window: same roles/season as the real window."""
    return PanelSpec(
        id_col=spec.id_col,
        timestamp_col=spec.timestamp_col,
        target_cols=list(spec.target_cols),
        horizon=spec.horizon,
        freq=plan.freq,
        seasonality=plan.season,
        past_covariates=list(plan.past_covariates),
        known_covariates=list(plan.known_covariates),
        static_cols=list(plan.static_cols),
        name=(spec.name + " backtest") if spec.name else "backtest",
    )


# ---------------------------------------------------------------------- fev


def fev_window_frames(
    window: Any, seasonality: int | None = None, name: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, PanelSpec]:
    """fev window -> (context_df with statics merged, future_df, PanelSpec).

    Series order is fev's dataset order (first appearance); roles come from the
    task metadata, so nothing is inferred.
    """
    import fev

    past_df, future_df, static_df = fev.convert_input_data(window, adapter="pandas")
    idc = window.id_column
    statics = list(window.static_columns or [])
    if static_df is not None and statics:
        past_df = past_df.merge(static_df, on=idc, how="left", sort=False)
    spec = PanelSpec(
        id_col=idc,
        timestamp_col=window.timestamp_column,
        target_cols=list(window.target_columns),
        horizon=int(window.horizon),
        seasonality=seasonality,
        known_covariates=list(window.known_dynamic_columns or []),
        past_covariates=list(window.past_dynamic_columns or []),
        static_cols=statics,
        name=name,
    )
    return past_df, future_df, spec


def pack_fev_predictions(pred: pd.DataFrame, spec: PanelSpec, quantiles: list[float]):
    """Source-major prediction frame -> fev DatasetDict."""
    import datasets
    import fev

    H = int(spec.horizon)
    n = len(pred) // H
    cols = {"predictions": pred["predictions"].to_numpy().reshape(n, H)}
    for q in quantiles:
        cols[str(q)] = pred[str(q)].to_numpy().reshape(n, H)
    ds = datasets.Dataset.from_dict({k: v.tolist() for k, v in cols.items()})
    return fev.combine_univariate_predictions_to_multivariate(ds, spec.target_cols)


def forecast_array(
    pred: pd.DataFrame, horizon: int, quantiles: list[float]
) -> np.ndarray:
    """[n_pooled, 1 + Q, H] (median first), source-major."""
    n = len(pred) // horizon
    cols = ["predictions"] + [str(q) for q in quantiles]
    arr = np.stack([pred[c].to_numpy().reshape(n, horizon) for c in cols], axis=1)
    return arr


# ------------------------------------------------------------------ vanilla


def vanilla_forecast(
    regressor: Any,
    context_df: pd.DataFrame,
    future_df: pd.DataFrame | None,
    spec: PanelSpec,
    known_cols: list[str],
    quantiles: list[float],
    max_context_length: int = 32768,
    max_batch_rows: int = 65536,
    chunk_rows: int = 500_000,
) -> pd.DataFrame:
    """The stock TabPFN-TS adapter (default features, target + known covariates,
    one fit per univariate series) with same-shape series fused per
    ``predict_batched`` call — the fev30 runner's batched path.

    Returns rows in source-major (series, target, lead) order.
    """
    from tabpfn_time_series import FeatureTransformer, TABPFN_TS_DEFAULT_FEATURES
    from tabpfn_time_series.pipeline import _featurize_context_future
    from tabpfn_time_series.ts_dataframe import TimeSeriesDataFrame

    idc, tsc = spec.id_col, spec.timestamp_col
    targets = list(spec.target_cols)
    H = int(spec.horizon)
    uniq = pd.unique(context_df[idc])
    codes = pd.Index(uniq).get_indexer(context_df[idc])
    known = [c for c in known_cols if c in context_df.columns]
    fcodes = (
        pd.Index(uniq).get_indexer(future_df[idc]) if future_df is not None else None
    )
    n_t = len(targets)
    ctx_parts, fut_parts = [], []
    for j, t in enumerate(targets):
        part = pd.DataFrame(
            {
                "item_id": [_key(c * n_t + j) for c in codes],
                "timestamp": pd.to_datetime(context_df[tsc]).to_numpy(),
                "target": pd.to_numeric(context_df[t], errors="coerce").to_numpy(float),
            }
        )
        for c in known:
            part[c] = context_df[c].to_numpy()
        ctx_parts.append(part)
        if future_df is not None:
            fp = pd.DataFrame(
                {
                    "item_id": [_key(c * n_t + j) for c in fcodes],
                    "timestamp": pd.to_datetime(future_df[tsc]).to_numpy(),
                }
            )
            for c in known:
                fp[c] = future_df[c].to_numpy() if c in future_df.columns else np.nan
            fut_parts.append(fp)
    # sorted by (item, timestamp): the features and the output lead order assume
    # chronological rows, whatever the input order (keys sort in pooled order)
    ctx = TimeSeriesDataFrame.from_data_frame(
        pd.concat(ctx_parts, ignore_index=True)
    ).sort_index()
    if future_df is not None:
        fut = TimeSeriesDataFrame.from_data_frame(
            pd.concat(fut_parts, ignore_index=True)
        ).sort_index()
    else:
        from tabpfn_time_series.data_preparation import generate_test_X

        fut = generate_test_X(ctx, prediction_length=H)
    transformer = FeatureTransformer(TABPFN_TS_DEFAULT_FEATURES)
    order = [_key(p) for p in range(len(uniq) * n_t)]
    forecasts: dict[str, np.ndarray] = {}
    rows = ctx.num_timesteps_per_item().clip(upper=max_context_length)
    chunks, chunk, total = [], [], 0
    for item, n in rows.items():
        if chunk and total + n > chunk_rows:
            chunks.append(chunk)
            chunk, total = [], 0
        chunk.append(item)
        total += n
    if chunk:
        chunks.append(chunk)
    for chunk in chunks:
        train, test = _featurize_context_future(
            ctx.loc[chunk], fut.loc[chunk], transformer, max_context_length
        )
        groups = defaultdict(list)
        for item in chunk:
            tr, te = train.loc[item], test.loc[item]
            X = tr.drop(columns="target").to_numpy()
            y = tr["target"].to_numpy()
            Xt = te.drop(columns="target").to_numpy()
            groups[X.shape, Xt.shape].append((item, X, y, Xt))
        for (trs, tes), members in groups.items():
            per_call = max(1, max_batch_rows // (trs[0] + tes[0]))
            for s in range(0, len(members), per_call):
                batch = members[s : s + per_call]
                outs = regressor.predict_batched(
                    [m[1] for m in batch],
                    [m[2] for m in batch],
                    [m[3] for m in batch],
                    output_type="main",
                    quantiles=quantiles,
                )
                for (item, *_), out in zip(batch, outs):
                    forecasts[item] = np.stack([out["median"], *out["quantiles"]])
    arr = np.stack([forecasts[k] for k in order])  # [n_pool, 1+Q, H]
    # index frame
    tgt_names = np.asarray(targets, dtype=object)
    pool_src = np.repeat(np.arange(len(uniq)), n_t)
    pool_tgt = np.tile(np.arange(n_t), len(uniq))
    fut_ts = fut.reset_index()
    ts_by_item = {
        k: g["timestamp"].to_numpy()[:H]
        for k, g in fut_ts.groupby("item_id", sort=False)
    }
    out = pd.DataFrame(
        {
            "item_id": np.repeat(np.asarray(uniq, dtype=object)[pool_src], H),
            "target": np.repeat(tgt_names[pool_tgt], H),
            "timestamp": np.concatenate([ts_by_item[k] for k in order]),
            "lead": np.tile(np.arange(1, H + 1), len(order)),
            "predictions": arr[:, 0, :].reshape(-1),
        }
    )
    for k, q in enumerate(quantiles):
        out[str(q)] = arr[:, k + 1, :].reshape(-1)
    return out
