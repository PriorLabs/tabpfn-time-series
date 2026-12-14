"""DataFrame front-end: automatic plan + transform into fixed-schema tables."""

from __future__ import annotations

import dataclasses
from collections import Counter
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from tabpfn_time_series.panel.calendar import steps_per_year
from tabpfn_time_series.panel.config import (
    PanelConfig,
    PanelPlan,
    PanelSpec,
    PanelTables,
)
from tabpfn_time_series.panel.core import (
    PanelEngine,
    candidate_counts,
    decide_layout,
    Rules,
    build_columns,
    categorical_columns,
    derive_rules,
    detect_periods,
    median_history,
)

# Season length by pandas frequency (base unit, multiplier 1). Sub-daily
# frequencies use the daily cycle; k-multiples divide it when exact.
_FREQ_SEASON = {
    "min": 1440,
    "T": 1440,
    "s": 86400,
    "S": 86400,
    "h": 24,
    "H": 24,
    "D": 7,
    "B": 5,
    "W": 52,
    "M": 12,
    "ME": 12,
    "MS": 12,
    "SM": 24,
    "SMS": 24,
    "Q": 4,
    "QE": 4,
    "QS": 4,
    "Y": 1,
    "YE": 1,
    "YS": 1,
    "A": 1,
    "AS": 1,
}


def season_from_freq(freq: str | None) -> int:
    """Default season for a frequency: min->1440/k, 15min->96, h->24, D->7,
    B->5, W->52, M->12, Q->4, Y->1; unknown -> 1."""
    if not freq:
        return 1
    try:
        off = pd.tseries.frequencies.to_offset(freq)
    except ValueError:
        return 1
    code = off.rule_code.split("-")[0]
    base = None
    for key in (code, code.rstrip("E"), code.upper(), code.lower()):
        if key in _FREQ_SEASON:
            base = _FREQ_SEASON[key]
            break
    if base is None:
        return 1
    n = max(int(off.n), 1)
    if code in ("s", "S") and base // n > 10000:
        base = 3600  # hourly cycle for second-level data
    if base % n == 0:
        return max(base // n, 1)
    return 1 if base // n < 2 else int(round(base / n))


def _infer_freq(ts: np.ndarray) -> str | None:
    t = pd.DatetimeIndex(ts)
    t = t[~t.isna()]
    if len(t) < 3:
        return None
    try:
        f = pd.infer_freq(t[-min(len(t), 2000) :])
    except (ValueError, TypeError):
        f = None
    if f:
        return f
    d = pd.Series(np.diff(t.asi8)).mode()
    if d.empty or d.iloc[0] <= 0:
        return None
    try:
        return pd.tseries.frequencies.to_offset(pd.Timedelta(int(d.iloc[0]))).freqstr
    except ValueError:
        return None


def _carry(values: pd.Series) -> tuple[np.ndarray, np.ndarray | None]:
    """Numeric/bool -> float values (uniques None). Non-numeric -> float row
    pointers into ``uniques`` so the values can ride through the numeric
    engine's gathers; ``_restore`` puts the raw values back in the output
    DataFrame, so TabPFN only ever sees raw values (it does the encoding)."""
    if pd.api.types.is_bool_dtype(values) or pd.api.types.is_numeric_dtype(values):
        return pd.to_numeric(values, errors="coerce").astype(float).to_numpy(), None
    num = pd.to_numeric(values, errors="coerce")
    if num.notna().sum() == values.notna().sum():
        return num.astype(float).to_numpy(), None
    ptr, uniques = pd.factorize(values, sort=False)
    out = ptr.astype(float)
    out[ptr < 0] = np.nan
    return out, np.asarray(uniques, dtype=object)


def _restore(col: np.ndarray, uniques: np.ndarray) -> np.ndarray:
    out = np.full(col.shape, None, dtype=object)
    ok = np.isfinite(col)
    out[ok] = uniques[col[ok].astype(np.int64)]
    return out


@dataclass
class _Dense:
    """Right-aligned dense arrays for one window (pooled, source-major)."""

    src_ids: list
    C: int
    H: int
    target: np.ndarray  # [n_pool, C + H]
    ts: np.ndarray  # [n_pool, C + H] int64 ns (NaT = int64 min)
    known: np.ndarray | None
    past: np.ndarray | None
    static: np.ndarray | None
    static_raw: dict[int, np.ndarray]
    known_raw: dict[int, np.ndarray]
    past_raw: dict[int, np.ndarray]
    pool_src: np.ndarray
    pool_tgt: np.ndarray


class PanelFeaturizer:
    """Hybrid default + panel featuriser for pooled multi-series windows."""

    def __init__(self, config: PanelConfig | None = None) -> None:
        self.config = config or PanelConfig()

    # ------------------------------------------------------------------ roles
    def _roles(
        self, context_df: pd.DataFrame, spec: PanelSpec, future_df: pd.DataFrame | None
    ) -> tuple[list[str], list[str], list[str], dict[str, str]]:
        reserved = {spec.id_col, spec.timestamp_col, *spec.target_cols}
        cand = [c for c in context_df.columns if c not in reserved]
        source: dict[str, str] = {}
        known = (
            list(spec.known_covariates) if spec.known_covariates is not None else None
        )
        past = list(spec.past_covariates) if spec.past_covariates is not None else None
        static = list(spec.static_cols) if spec.static_cols is not None else None
        for lst, role in ((known, "known"), (past, "past"), (static, "static")):
            for c in lst or []:
                source[c] = f"{role}:spec"
        assigned = set(source)
        rest = [c for c in cand if c not in assigned]
        k_out, p_out, s_out = list(known or []), list(past or []), list(static or [])
        if rest:
            g = context_df.groupby(spec.id_col, sort=False)
            nun = (
                g[rest].nunique(dropna=True).max(axis=0)
                if len(context_df)
                else pd.Series(0, index=rest)
            )
            for c in rest:
                if static is None and nun.get(c, 0) <= 1:
                    s_out.append(c)
                    source[c] = "static:constant_within_series"
                elif (
                    known is None
                    and future_df is not None
                    and c in future_df.columns
                    and future_df[c].notna().any()
                ):
                    k_out.append(c)
                    source[c] = "known:present_in_future"
                elif past is None:
                    p_out.append(c)
                    source[c] = "past:absent_in_future"
                else:
                    source[c] = "dropped:unassigned"
        k_out = [c for c in k_out if c in context_df.columns]
        p_out = [c for c in p_out if c in context_df.columns]
        s_out = [c for c in s_out if c in context_df.columns]
        return k_out, p_out, s_out, source

    # ------------------------------------------------------------------ dense
    def _dense(
        self,
        context_df: pd.DataFrame,
        future_df: pd.DataFrame | None,
        spec: PanelSpec | PanelPlan,
        known_cols: list[str],
        past_cols: list[str],
        static_cols: list[str],
        freq: str | None,
    ) -> _Dense:
        cfg = self.config
        idc, tsc = spec.id_col, spec.timestamp_col
        targets = list(spec.target_cols)
        H = int(spec.horizon)
        ids = context_df[idc].to_numpy()
        codes, uniq = pd.factorize(ids, sort=False)
        n_src = len(uniq)
        ts = (
            pd.to_datetime(context_df[tsc])
            .to_numpy()
            .astype("datetime64[ns]")
            .astype(np.int64)
        )
        order = np.lexsort((ts, codes))
        codes_s = codes[order]
        counts = np.bincount(codes_s, minlength=n_src)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        pos = np.arange(len(codes_s)) - starts[codes_s]
        L = np.minimum(counts, cfg.max_context_length)
        keep = pos >= (counts - L)[codes_s]
        C = int(L.max()) if n_src else 0
        col = C - L[codes_s] + (pos - (counts - L)[codes_s])
        rows = order[keep]
        rc, cc = codes_s[keep], col[keep]
        T = C + H

        n_t = len(targets)
        tgt = np.full((n_src, n_t, T), np.nan)
        for j, t in enumerate(targets):
            v = pd.to_numeric(context_df[t], errors="coerce").to_numpy(dtype=float)
            tgt[rc, j, cc] = v[rows]
        tsa = np.full((n_src, T), np.iinfo(np.int64).min, dtype=np.int64)
        tsa[rc, cc] = ts[rows]

        # future rows
        fut_rows = None
        if future_df is not None and len(future_df):
            fcodes = pd.Index(uniq).get_indexer(future_df[idc].to_numpy())
            fts = (
                pd.to_datetime(future_df[tsc])
                .to_numpy()
                .astype("datetime64[ns]")
                .astype(np.int64)
            )
            ok = fcodes >= 0
            forder = np.lexsort((fts, fcodes))
            forder = forder[ok[forder]]
            fc = fcodes[forder]
            fcount = np.bincount(fc, minlength=n_src)
            fstart = np.concatenate([[0], np.cumsum(fcount)[:-1]])
            fpos = np.arange(len(fc)) - fstart[fc]
            # A series with fewer than H future rows has gaps: place its rows by
            # timestamp on the expected grid (not by position), so each
            # covariate stays on its own date.
            short = np.flatnonzero((fcount > 0) & (fcount < H))
            if short.size:
                if not freq:
                    raise ValueError(
                        f"future_df has fewer than horizon={H} rows for "
                        f"{short.size} series and the frequency is unknown; "
                        "pass freq or provide complete future rows"
                    )
                off = pd.tseries.frequencies.to_offset(freq)
                for i in short:
                    sl = slice(fstart[i], fstart[i] + fcount[i])
                    last = pd.Timestamp(tsa[i, C - 1])
                    grid = pd.date_range(last, periods=H + 1, freq=off)[1:].asi8
                    t_i = fts[forder[sl]]
                    k = np.searchsorted(grid, t_i)
                    on_grid = (k < H) & (grid[np.minimum(k, H - 1)] == t_i)
                    if not on_grid.all():
                        bad = pd.Timestamp(t_i[~on_grid][0])
                        raise ValueError(
                            f"future_df timestamp {bad} of series {uniq[i]!r} is "
                            f"not one of the {H} steps after the last context "
                            f"timestamp {last} at frequency {freq}"
                        )
                    if np.unique(k).size != k.size:
                        raise ValueError(
                            f"future_df has duplicate timestamps for series {uniq[i]!r}"
                        )
                    fpos[sl] = k
            fk = fpos < H
            fut_rows = (forder[fk], fc[fk], C + fpos[fk])
            tsa[fut_rows[1], fut_rows[2]] = fts[fut_rows[0]]
        missing = tsa[:, C:] == np.iinfo(np.int64).min
        if missing.any() and freq:
            off = pd.tseries.frequencies.to_offset(freq)
            for i in np.flatnonzero(missing.any(axis=1)):
                if L[i] == 0:
                    continue
                last = pd.Timestamp(tsa[i, C - 1])
                rng_ = pd.date_range(last, periods=H + 1, freq=off)[1:]
                tsa[i, C:] = rng_.asi8

        def dyn(cols: list[str], with_future: bool, raw_out: dict) -> np.ndarray | None:
            if not cols:
                return None
            arr = np.full((n_src, T, len(cols)), np.nan)
            for j, c in enumerate(cols):
                if with_future and fut_rows is not None and c in future_df.columns:
                    both = pd.concat(
                        [context_df[c].iloc[rows], future_df[c].iloc[fut_rows[0]]],
                        ignore_index=True,
                    )
                    enc, uniq_ = _carry(both)
                    arr[rc, cc, j] = enc[: len(rows)]
                    arr[fut_rows[1], fut_rows[2], j] = enc[len(rows) :]
                else:
                    enc, uniq_ = _carry(context_df[c].iloc[rows].reset_index(drop=True))
                    arr[rc, cc, j] = enc
                if uniq_ is not None:
                    raw_out[j] = uniq_
            return arr

        known_raw: dict = {}
        past_raw: dict = {}
        known = dyn(known_cols, True, known_raw)
        past = dyn(past_cols, False, past_raw)
        static = None
        static_raw: dict = {}
        if static_cols:
            static = np.full((n_src, len(static_cols)), np.nan)
            for j, c in enumerate(static_cols):
                vals = context_df[c].groupby(codes, sort=True).first()
                vals = vals.reindex(range(n_src))
                enc, uniq_ = _carry(vals.reset_index(drop=True))
                static[:, j] = enc
                if uniq_ is not None:
                    static_raw[j] = uniq_

        # pool: source-major (series, target)
        pool_src = np.repeat(np.arange(n_src), n_t)
        pool_tgt = np.tile(np.arange(n_t), n_src)
        return _Dense(
            src_ids=list(uniq),
            C=C,
            H=H,
            target=tgt.reshape(n_src * n_t, T),
            ts=tsa[pool_src],
            known=None if known is None else known[pool_src],
            past=None if past is None else past[pool_src],
            static=None if static is None else static[pool_src],
            static_raw=static_raw,
            known_raw=known_raw,
            past_raw=past_raw,
            pool_src=pool_src,
            pool_tgt=pool_tgt,
        )

    # ------------------------------------------------------------------- plan
    def plan(
        self,
        context_df: pd.DataFrame,
        spec: PanelSpec,
        future_df: pd.DataFrame | None = None,
    ) -> PanelPlan:
        """Infer roles, frequency, season, feasibility and the guard."""
        cfg = self.config
        notes: list[str] = []
        known, past, static, role_source = self._roles(context_df, spec, future_df)
        ts_all = pd.to_datetime(context_df[spec.timestamp_col])
        freq = spec.freq
        if freq is None:
            # longest series decides
            sizes = context_df.groupby(spec.id_col, sort=False).size()
            longest = sizes.idxmax() if len(sizes) else None
            sel = (
                context_df[spec.id_col] == longest
                if longest is not None
                else slice(None)
            )
            freq = _infer_freq(np.sort(ts_all[sel].to_numpy()))
        dense = self._dense(context_df, future_df, spec, known, past, static, freq)
        C = dense.C
        hist = median_history(dense.target[:, :C])
        longest_row = (
            int(np.argmax(np.isfinite(dense.target[:, :C]).sum(axis=1)))
            if dense.target.shape[0]
            else 0
        )
        spy = steps_per_year(dense.ts[longest_row, :C]) if C else None

        fft_card = None
        if spec.seasonality is not None:
            season, source = int(spec.seasonality), "spec"
        else:
            season = season_from_freq(freq)
            source = "freq_table"
            if cfg.fft_check and C >= 8:
                season, source, fft_card = self._fft_season(dense, season, hist)
        season = max(int(season), 1)
        rules = derive_rules(hist, spec.horizon, season, spy, cfg)

        ks = max(cfg.known_slots, len(known)) if cfg.expand_slots else cfg.known_slots
        ps = max(cfg.past_slots, len(past)) if cfg.expand_slots else cfg.past_slots
        ss = (
            max(cfg.static_slots, len(static)) if cfg.expand_slots else cfg.static_slots
        )
        for name, n_, s_ in (
            ("known", len(known), ks),
            ("past", len(past), ps),
            ("static", len(static), ss),
        ):
            if n_ > s_:
                notes.append(f"{n_ - s_} {name} covariates beyond {s_} slots dropped")
        counts = candidate_counts(dense.target[:, :C], rules)
        obs_rows = np.isfinite(dense.target[:, :C]).sum(axis=1)
        label = spec.name or ""
        pooled = decide_layout(counts, int(obs_rows.sum()), rules, cfg, label)
        if counts.shape[0] > 1:
            worst = int(np.argmax(counts.sum(axis=1)))
            per_series = decide_layout(
                counts[worst : worst + 1],
                int(obs_rows.max()),
                rules,
                cfg,
                label + " per-series",
            )
        else:
            per_series = dict(pooled)
        eff_cfg = dataclasses.replace(cfg, lead_mode=pooled["effective"])
        columns = build_columns(eff_cfg, ks, ps, ss)
        cats = categorical_columns(
            cfg,
            [j for j in dense.static_raw if j < ss],
            [j for j in dense.known_raw if j < ks],
            [j for j in dense.past_raw if j < ps],
        )
        return PanelPlan(
            id_col=spec.id_col,
            timestamp_col=spec.timestamp_col,
            target_cols=list(spec.target_cols),
            horizon=int(spec.horizon),
            freq=freq,
            season=season,
            season_source=source,
            steps_per_year=spy,
            known_covariates=known,
            past_covariates=past,
            static_cols=static,
            string_covariates=[known[j] for j in dense.known_raw]
            + [past[j] for j in dense.past_raw]
            + [static[j] for j in dense.static_raw],
            role_source=role_source,
            n_series=len(dense.src_ids),
            n_targets=len(spec.target_cols),
            n_pooled=int(dense.target.shape[0]),
            median_history=hist,
            guard=rules.guard,
            guard_reason=rules.guard_reason,
            lags=rules.lags,
            windows=rules.windows,
            same_season_ks=rules.same_season_ks,
            past_lag_s=rules.past_lag_s,
            past_window=rules.past_window,
            scale_window=rules.scale_window,
            min_origin_history=rules.min_origin_history,
            known_slots=ks,
            past_slots=ps,
            static_slots=ss,
            columns=columns,
            categorical_cols=cats,
            config=cfg.to_dict(),
            fft=fft_card,
            layout={"pooled": pooled, "per_series": per_series},
            lead_mode=cfg.lead_mode,
            lead_mode_effective=pooled["effective"],
            lead_mode_reason=pooled["reason"],
            per_series_lead_mode_effective=per_series["effective"],
            notes=notes,
        )

    def _fft_season(
        self, dense: _Dense, table: int, hist: float
    ) -> tuple[int, str, dict]:
        """Confirm/override the table season by FFT + ACF on up to 64 pooled series.

        Confirm if the table season is testable (2 <= s <= history / 2) and either
        among the top-3 FFT periods of >= 30% of the checked series or its mean
        autocorrelation is >= 0.2. Override with the majority top-1 FFT period p
        only if >= 50% of series agree on it, 2 <= p <= history / 3, its mean
        autocorrelation is >= 0.3 and beats the table season's by >= 0.1.
        Otherwise keep the table season.
        """
        n = dense.target.shape[0]
        pick = np.unique(np.linspace(0, n - 1, num=min(n, 64)).astype(int))
        C = dense.C
        vals = [dense.target[i, max(0, C - 4096) : C] for i in pick]
        per = detect_periods(vals, 3)
        top1 = [int(p[0]) for p in per if np.isfinite(p[0])]
        checked = len(top1)
        card: dict = {"table": int(table), "checked": int(checked)}

        def mean_acf(lag: int) -> float:
            out = []
            for v in vals:
                v = v[np.isfinite(v)]
                if lag < 1 or v.size < lag + 8:
                    continue
                x = v - np.polyval(
                    np.polyfit(np.arange(v.size), v, 1), np.arange(v.size)
                )
                a, b = x[lag:], x[:-lag]
                den = a.std() * b.std()
                if den > 0:
                    out.append(float(np.mean((a - a.mean()) * (b - b.mean())) / den))
            return float(np.mean(out)) if out else float("nan")

        table_ok = 2 <= table <= hist / 2
        acf_table = mean_acf(table) if table_ok else float("nan")
        card["table_acf"] = acf_table
        if checked == 0:
            card["decision"] = "no_periods"
            return table, "freq_table", card
        has_table = float(
            np.mean([table in {int(x) for x in p if np.isfinite(x)} for p in per])
        )
        maj, cnt = Counter(top1).most_common(1)[0]
        card.update(
            majority=int(maj), majority_share=cnt / checked, table_share=has_table
        )
        if table_ok and (has_table >= 0.3 or acf_table >= 0.2):
            card["decision"] = "confirmed"
            return table, "freq_table+fft_confirmed", card
        if cnt / checked >= 0.5 and 2 <= maj <= hist / 3 and maj != table:
            acf_maj = mean_acf(maj)
            card["majority_acf"] = acf_maj
            base = acf_table if np.isfinite(acf_table) else 0.0
            if np.isfinite(acf_maj) and acf_maj >= 0.3 and acf_maj >= base + 0.1:
                card["decision"] = "override"
                return int(maj), "fft", card
        card["decision"] = "kept_table"
        return table, "freq_table", card

    # -------------------------------------------------------------- transform
    def _rules(self, plan: PanelPlan) -> Rules:
        return Rules(
            season=plan.season,
            horizon=plan.horizon,
            steps_per_year=plan.steps_per_year,
            median_history=plan.median_history,
            guard=plan.guard,
            guard_reason=plan.guard_reason,
            lags=list(plan.lags),
            windows=list(plan.windows),
            same_season_ks=list(plan.same_season_ks),
            past_lag_s=plan.past_lag_s,
            past_window=plan.past_window,
            scale_window=plan.scale_window,
            min_origin_history=plan.min_origin_history,
        )

    def _prepare(self, context_df, future_df, plan):
        dense = self._dense(
            context_df,
            future_df,
            plan,
            plan.known_covariates,
            plan.past_covariates,
            plan.static_cols,
            plan.freq,
        )
        return dense, self._rules(plan)

    def _engine(
        self,
        dense: _Dense,
        rules: Rules,
        plan: PanelPlan,
        rows: slice | None = None,
        lead_mode: str | None = None,
    ) -> PanelEngine:
        sl = rows if rows is not None else slice(None)
        cfg = dataclasses.replace(
            self.config, lead_mode=lead_mode or plan.lead_mode_effective
        )
        return PanelEngine(
            dense.target[sl],
            dense.C,
            dense.H,
            rules,
            cfg,
            known=None if dense.known is None else dense.known[sl],
            past=None if dense.past is None else dense.past[sl],
            static=None if dense.static is None else dense.static[sl],
            timestamps=dense.ts[sl],
            known_slots=plan.known_slots,
            past_slots=plan.past_slots,
            static_slots=plan.static_slots,
            past_nonnumeric=list(dense.past_raw),
            series_ids=dense.pool_src[sl].astype(np.float64),
            target_ids=(
                dense.pool_tgt[sl].astype(np.float64)
                if len(plan.target_cols) > 1
                else None
            ),
        )

    def _tables(
        self,
        dense: _Dense,
        eng: PanelEngine,
        plan: PanelPlan,
        pool_rows: np.ndarray,
        lead_range: tuple[int, int] | None = None,
        max_rows: int | None = None,
    ) -> PanelTables:
        if max_rows is not None:
            cap = max_rows
        elif self.config.row_policy == "split":
            cap = None  # never thinned; big tables are split by series instead
        else:
            cap = self.config.max_pooled_rows
        out = eng.build(cap, lead_range=lead_range)
        ti, _, th = out["test_rows"]
        g = pool_rows[ti]
        tgt_names = np.asarray(plan.target_cols, dtype=object)
        src = np.asarray(dense.src_ids, dtype=object)
        test_index = pd.DataFrame(
            {
                "item_id": src[dense.pool_src[g]],
                "target": tgt_names[dense.pool_tgt[g]],
                "timestamp": pd.to_datetime(dense.ts[g, dense.C + th - 1]),
                "lead": th,
            }
        )
        cols = list(eng.columns)
        ii, oo, hh = out["train_rows"]
        X_train = pd.DataFrame(out["X_train"], columns=cols)
        X_test = pd.DataFrame(out["X_test"], columns=cols)
        # put raw (string) covariate values back: TabPFN gets them unencoded
        raw: dict[str, np.ndarray] = {}
        for j, u in dense.known_raw.items():
            if j < plan.known_slots:
                raw[f"known_{j}"] = u
        for j, u in dense.past_raw.items():
            if j < plan.past_slots:
                raw[f"past_{j}_lag1"] = u
                raw[f"past_{j}_lags"] = u
        for j, u in dense.static_raw.items():
            if j < plan.static_slots:
                raw[f"static_{j}"] = u
        if self.config.include_ids:
            raw["series_id"] = src
            if len(plan.target_cols) > 1:
                raw["target_id"] = tgt_names
        for c, u in raw.items():
            X_train[c] = _restore(X_train[c].to_numpy(np.float64), u)
            X_test[c] = _restore(X_test[c].to_numpy(np.float64), u)
        return PanelTables(
            X_train=X_train,
            y_train=out["y_train"],
            X_test=X_test,
            test_index=test_index,
            categorical_cols=list(plan.categorical_cols),
            columns=cols,
            scale_test=out["scale_test"],
            plan=plan,
            clip_test=out["clip_test"],
            offset_test=out.get("offset_test"),
            post_test=out.get("post_test"),
            train_meta=dict(
                series=pool_rows[ii],
                origin=oo,
                lead=hh,
                test_pool=g,
                lead_range=(eng.h_lo, eng.h_hi),
                **out["info"],
            ),
        )

    def lead_ranges(
        self, plan: PanelPlan, per_series: bool = False
    ) -> list[tuple[int, int]]:
        """Model lead ranges for the plan's *effective* lead mode (after the
        large-table switch); one range under the guard, whose training rows do
        not depend on the lead."""
        if plan.guard:
            return [(1, plan.horizon)]
        mode = (
            plan.per_series_lead_mode_effective
            if per_series
            else plan.lead_mode_effective
        )
        return dataclasses.replace(self.config, lead_mode=mode).lead_ranges(
            plan.horizon
        )

    def transform(
        self,
        context_df: pd.DataFrame,
        future_df: pd.DataFrame | None,
        plan: PanelPlan,
        lead_range: tuple[int, int] | None = None,
    ) -> PanelTables:
        """Pooled tables for all (series, target) of the window.

        ``lead_range`` restricts rows to those leads (default: all leads). For
        ``lead_mode="direct"/"bucketed"`` use ``transform_ranges``.
        """
        dense, rules = self._prepare(context_df, future_df, plan)
        eng = self._engine(dense, rules, plan)
        return self._tables(
            dense, eng, plan, np.arange(dense.target.shape[0]), lead_range
        )

    def transform_ranges(
        self,
        context_df: pd.DataFrame,
        future_df: pd.DataFrame | None,
        plan: PanelPlan,
        ranges: list[tuple[int, int]] | None = None,
    ) -> list[PanelTables]:
        """One pooled table per lead range (default: ``lead_ranges(plan)``),
        sharing one dense build and engine."""
        ranges = ranges or self.lead_ranges(plan)
        dense, rules = self._prepare(context_df, future_df, plan)
        eng = self._engine(dense, rules, plan)
        pool = np.arange(dense.target.shape[0])
        return [self._tables(dense, eng, plan, pool, r) for r in ranges]

    def iter_group_tables(
        self,
        context_df: pd.DataFrame,
        future_df: pd.DataFrame | None,
        plan: PanelPlan,
        ranges: list[tuple[int, int]] | None = None,
    ) -> Iterator[PanelTables]:
        """Pooled tables under ``row_policy="split"``: one per (series group,
        lead range). Groups are whole source series (all their targets),
        balanced by training-row count (largest first onto the lightest
        group): starting from ceil(rows / fit_max_rows) groups, one more until
        no group exceeds fit_max_rows (a series that alone exceeds it gets its
        own group); a single group when the table fits. Lazily built so only
        one group's table is in memory."""
        ranges = ranges or self.lead_ranges(plan)
        dense, rules = self._prepare(context_df, future_df, plan)
        eng = self._engine(dense, rules, plan)
        n_pool = dense.target.shape[0]
        pool = np.arange(n_pool)
        if plan.guard:
            rows_per = eng.obs.sum(axis=1).astype(np.int64)
        else:
            # rows per series of the largest table among the lead ranges (one
            # table per lead under lead_mode="direct"). Counted from prefix
            # sums, without enumerating every (series, origin, lead) row.
            per_lead = eng.count_panel_rows()
            per_range = [per_lead[:, a - 1 : b].sum(axis=1) for a, b in ranges]
            rows_per = max(per_range, key=lambda r: int(r.sum())).astype(np.int64)
            del per_lead
        cap = int(self.config.fit_max_rows)
        n_groups = max(1, -(-int(rows_per.sum()) // cap))
        if n_groups == 1:
            for r in ranges:
                yield self._tables(dense, eng, plan, pool, r)
            return
        del eng
        n_src = len(dense.src_ids)
        src_rows = np.bincount(dense.pool_src, weights=rows_per, minlength=n_src)
        order = np.argsort(-src_rows, kind="stable")
        # ceil(rows / cap) is only a lower bound: whole series may not pack into
        # it (3 series of 60 rows, cap 100). Add groups until every group fits
        # the cap or holds a single series (a series above the cap alone).
        while True:
            load = np.zeros(n_groups)
            size = np.zeros(n_groups, dtype=np.int64)
            group_of = np.zeros(n_src, dtype=np.int64)
            for s in order:
                g = int(np.argmin(load))
                group_of[s] = g
                load[g] += src_rows[s]
                size[g] += 1
            if n_groups >= n_src or ((load <= cap) | (size <= 1)).all():
                break
            n_groups += 1
        for g in range(n_groups):
            rows = np.flatnonzero(group_of[dense.pool_src] == g)
            if rows.size == 0:
                continue
            geng = self._engine(dense, rules, plan, rows)
            for r in ranges:
                t = self._tables(dense, geng, plan, rows, r)
                t.train_meta.update(group=g, n_groups=n_groups)
                yield t
            del geng

    def iter_series_tables(
        self,
        context_df: pd.DataFrame,
        future_df: pd.DataFrame | None,
        plan: PanelPlan,
        ranges: list[tuple[int, int]] | None = None,
        max_rows: int | None = None,
    ) -> Iterator[list[PanelTables]]:
        """Per pooled (series, target), in source-major order: one table per lead
        range, with the plan's task-level rules (per-series mode). ``max_rows``
        caps each table by deterministic origin thinning (default
        ``config.max_pooled_rows``)."""
        ranges = ranges or self.lead_ranges(plan, per_series=True)
        dense, rules = self._prepare(context_df, future_df, plan)
        for p in range(dense.target.shape[0]):
            eng = self._engine(
                dense, rules, plan, slice(p, p + 1), plan.per_series_lead_mode_effective
            )
            yield [
                self._tables(dense, eng, plan, np.array([p]), r, max_rows)
                for r in ranges
            ]


def plan_with(plan: PanelPlan, **changes) -> PanelPlan:
    """Copy of ``plan`` with fields replaced (e.g. forcing the guard)."""
    return dataclasses.replace(plan, **changes)
