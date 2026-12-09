"""Progress-Report-2 feature extensions.

* overnight  - carry-over signals from the previous evening (targets the
               "morning blind spot" found in Report 1): yesterday-evening delay
               level at the origin, the aircraft's last leg yesterday, and how
               long the airport has been operating today.
* live_v2    - richer live state at t_pred: 3-hour delay level and
               carrier-specific backlog, in addition to the Report-1 signals.
* horizon h  - every live / weather / rotation feature can be rebuilt for any
               prediction horizon h (minutes before scheduled departure).
All features obey the same leakage rule as Report 1: only events that happened
before t_pred = scheduled departure - h are used.
"""
import numpy as np
import pandas as pd

from . import config as C
from .data import load_table
from .features import observed_weather, tail_propagation_features

EPOCH = pd.Timestamp("2023-01-01")


def _minutes(s: pd.Series) -> np.ndarray:
    return ((s - EPOCH).dt.total_seconds() / 60).values.astype(float)


# ----------------------------------------------------------------- overnight
def overnight_features(f: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=f.index)
    ok = f[f.is_cancelled == 0]
    eve = f[f.sched_dep_min >= 17 * 60]
    eve_ok = eve[eve.is_cancelled == 0]
    g = eve_ok.groupby(["origin", "date"]).agg(prevday_eve_mean_delay=("dep_delay", "mean"),
                                               prevday_eve_late_share=("delayed", "mean"))
    g["prevday_eve_cancel_rate"] = eve.groupby(["origin", "date"])["is_cancelled"].mean()
    g = g.reset_index()
    g["date"] = g["date"] + pd.Timedelta(days=1)           # yesterday's evening -> today
    m = f[["origin", "date"]].merge(g, on=["origin", "date"], how="left")
    for c in ["prevday_eve_mean_delay", "prevday_eve_late_share", "prevday_eve_cancel_rate"]:
        out[c] = m[c].values
    # aircraft's last NYC departure yesterday
    t = ok[ok.tailnum.notna()].sort_values("sched_dep").groupby(["tailnum", "date"]).tail(1)
    t = t[["tailnum", "date", "dep_delay", "actual_dep"]].copy()
    t["date"] = t["date"] + pd.Timedelta(days=1)
    t = t.rename(columns={"dep_delay": "tail_prevday_last_delay", "actual_dep": "_prev_act"})
    m = f[["tailnum", "date", "sched_dep"]].merge(t, on=["tailnum", "date"], how="left")
    out["tail_prevday_last_delay"] = m["tail_prevday_last_delay"].values
    out["tail_hours_since_prevday"] = ((m["sched_dep"] - m["_prev_act"]).dt.total_seconds() / 3600).values
    # how long the airport has been operating today (schedule-known)
    first = f.groupby(["origin", "date"])["sched_dep_min"].transform("min")
    out["min_since_airport_open"] = (f["sched_dep_min"] - first).values
    return out


# ------------------------------------------------------------------ live v2
def _window_stats(sched, actual, delay, t, W):
    dep_win = (actual[None, :] > (t[:, None] - W)) & (actual[None, :] <= t[:, None])
    n = dep_win.sum(1)
    dsum = np.where(dep_win, np.nan_to_num(delay)[None, :], 0).sum(1)
    late = np.where(dep_win, (np.nan_to_num(delay) >= 15)[None, :], 0).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return n, np.where(n > 0, dsum / n, np.nan), np.where(n > 0, late / n, np.nan)


def _backlog(sched, actual, t, B):
    win = (sched[None, :] > (t[:, None] - B)) & (sched[None, :] <= t[:, None])
    bl = (win & (actual[None, :] > t[:, None])).sum(1)
    tot = win.sum(1)
    return bl, np.where(tot > 0, bl / np.maximum(tot, 1), 0.0)


def live_v2(f: pd.DataFrame, h: int) -> pd.DataFrame:
    sched, actual = _minutes(f["sched_dep"]), _minutes(f["actual_dep"])
    actual[(f["is_cancelled"].values == 1) | f["actual_dep"].isna().values] = np.inf
    delay = f["dep_delay"].values
    cols = ["rt_n_departed", "rt_mean_delay", "rt_frac_delayed", "rt_backlog", "rt_backlog_ratio",
            "rt3h_mean_delay", "rt3h_n_departed", "rt_carrier_backlog", "rt_carrier_mean_delay3h"]
    out = np.full((len(f), len(cols)), np.nan)
    for _, idx in f.groupby(["origin", "date"]).indices.items():
        s, a, d = sched[idx], actual[idx], delay[idx]
        t = s - h
        n, md, fd = _window_stats(s, a, d, t, C.REALTIME_WINDOW_MIN)
        bl, br = _backlog(s, a, t, C.BACKLOG_WINDOW_MIN)
        n3, md3, _ = _window_stats(s, a, d, t, 180)
        out[idx, 0], out[idx, 1], out[idx, 2], out[idx, 3], out[idx, 4] = n, md, fd, bl, br
        out[idx, 5], out[idx, 6] = md3, n3
    for _, idx in f.groupby(["origin", "date", "carrier"]).indices.items():
        s, a, d = sched[idx], actual[idx], delay[idx]
        t = s - h
        bl, _ = _backlog(s, a, t, C.BACKLOG_WINDOW_MIN)
        _, md3, _ = _window_stats(s, a, d, t, 180)
        out[idx, 7], out[idx, 8] = bl, md3
    return pd.DataFrame(out, columns=cols, index=f.index)


def build_horizon(h: int, f: pd.DataFrame = None, w: pd.DataFrame = None) -> pd.DataFrame:
    """All horizon-dependent features (weather obs, live v2, aircraft rotation) at h minutes."""
    if f is None:
        f, w = load_frames()
    parts = [observed_weather(f, w, h), live_v2(f, h), tail_propagation_features(f, h)]
    return pd.concat(parts, axis=1)


def load_frames():
    f = pd.read_parquet(C.DATA_PROC / "flights_clean.parquet")
    for c in ["date", "sched_dep", "actual_dep"]:
        f[c] = pd.to_datetime(f[c]).astype("datetime64[ns]")
    w = load_table("weather")
    w["time_hour"] = pd.to_datetime(w["time_hour"]).astype("datetime64[ns]")
    return f, w
