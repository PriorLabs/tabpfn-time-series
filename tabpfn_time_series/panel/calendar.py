"""Pure-numpy port of ``CalendarFeature`` (default components and periods).

Produces exactly the columns and values of
``tabpfn_time_series.features.CalendarFeature()`` (``year`` plus sin/cos of the
gluonts ``*_index`` features with period ``p - 1``), without pandas. NaT -> NaN.
"""

from __future__ import annotations

import numpy as np

# (feature, natural period) in CalendarFeature's default order.
SEASONAL = (
    ("second_of_minute", 60.0),
    ("minute_of_hour", 60.0),
    ("hour_of_day", 24.0),
    ("day_of_week", 7.0),
    ("day_of_month", 30.5),
    ("day_of_year", 365.0),
    ("week_of_year", 52.0),
    ("month_of_year", 12.0),
)

CALENDAR_COLUMNS: list[str] = ["year"] + [
    f"{name}_{fn}" for name, _ in SEASONAL for fn in ("sin", "cos")
]

_NAT = np.iinfo(np.int64).min


def _p(y: np.ndarray) -> np.ndarray:
    return (y + y // 4 - y // 100 + y // 400) % 7


def _iso_weeks_in_year(y: np.ndarray) -> np.ndarray:
    return np.where((_p(y) == 4) | (_p(y - 1) == 3), 53, 52)


def calendar_components(ts: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return (valid mask, {feature: zero-based index}) plus ``year``."""
    t = np.asarray(ts)
    if t.dtype.kind != "M":
        t = t.astype("int64").astype("datetime64[ns]")
    t = t.astype("datetime64[ns]")
    valid = ~np.isnat(t)
    t = np.where(valid, t, np.datetime64(0, "ns"))
    D = t.astype("datetime64[D]")
    days = D.astype(np.int64)
    sec = (t - D.astype("datetime64[ns]")).astype("timedelta64[s]").astype(np.int64)
    Y = D.astype("datetime64[Y]")
    M = D.astype("datetime64[M]")
    year = Y.astype(np.int64) + 1970
    month = M.astype(np.int64) % 12 + 1
    day = (D - M.astype("datetime64[D]")).astype(np.int64) + 1
    doy = (D - Y.astype("datetime64[D]")).astype(np.int64) + 1
    dow = (days + 3) % 7  # Monday = 0
    week = (doy - (dow + 1) + 10) // 7
    prev = week < 1
    week = np.where(prev, _iso_weeks_in_year(year - 1), week)
    week = np.where(~prev & (week > _iso_weeks_in_year(year)), 1, week)
    comps = {
        "year": year,
        "second_of_minute": sec % 60,
        "minute_of_hour": (sec // 60) % 60,
        "hour_of_day": sec // 3600,
        "day_of_week": dow,
        "day_of_month": day - 1,
        "day_of_year": doy - 1,
        "week_of_year": week - 1,
        "month_of_year": month - 1,
    }
    return valid, comps


def calendar_features(ts: np.ndarray) -> np.ndarray:
    """[n] timestamps -> [n, 17] float64 matching ``CALENDAR_COLUMNS``."""
    valid, comps = calendar_components(ts)
    out = np.empty((len(valid), len(CALENDAR_COLUMNS)), dtype=np.float64)
    out[:, 0] = comps["year"]
    j = 1
    for name, period in SEASONAL:
        angle = 2 * np.pi * comps[name].astype(np.float64) / (period - 1)
        out[:, j] = np.sin(angle)
        out[:, j + 1] = np.cos(angle)
        j += 2
    out[~valid] = np.nan
    return out


def steps_per_year(ts: np.ndarray) -> int | None:
    """Steps per year from the median timestamp spacing (None if unknown/>1y)."""
    t = np.asarray(ts)
    if t.size < 2:
        return None
    if t.dtype.kind != "M":
        t = t.astype("int64").astype("datetime64[ns]")
    t = t.astype("datetime64[ns]")
    t = t[~np.isnat(t)]
    if t.size < 2:
        return None
    d = np.diff(t.astype(np.int64))
    d = d[d > 0]
    if d.size == 0:
        return None
    med = float(np.median(d)) / 1e9
    year = 365.2425 * 86400.0
    if med <= 0 or med > year * 1.01:
        return None
    return int(round(year / med))
