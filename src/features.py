"""Leakage-aware feature engineering.

Every feature is tagged with the earliest prediction horizon at which it is
legitimately known:
  D1 (day before departure, info up to end of previous day)
  H2 (2 hours before scheduled departure, live operational state at t_pred)
Features that use information after t_pred are never created, except the
explicitly labelled "oracle" weather (actual weather at departure hour), which
is only used as an upper-bound ablation ("perfect forecast").
"""
import numpy as np
import pandas as pd

from . import config as C
from .data import load_table

WEATHER_VARS = ["temp", "dewp", "humid", "wind_speed", "wind_gust", "precip", "pressure", "visib"]

US_HOLIDAYS_2023 = pd.to_datetime([
    "2023-01-01", "2023-01-02", "2023-01-16", "2023-02-20", "2023-05-29", "2023-06-19",
    "2023-07-04", "2023-09-04", "2023-10-09", "2023-11-10", "2023-11-23", "2023-11-24",
    "2023-12-25", "2024-01-01"])


# --------------------------------------------------------------------------- D1
def schedule_features(f: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=f.index)
    out["month"] = f["month"]
    out["day_of_week"] = f["date"].dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["dep_hour"] = f["sched_dep_min"] // 60
    out["sched_dep_min"] = f["sched_dep_min"]
    out["distance"] = f["distance"]
    d = f["date"].values[:, None] - US_HOLIDAYS_2023.values[None, :]
    out["days_to_holiday"] = np.abs(d.astype("timedelta64[D]").astype(int)).min(axis=1).clip(max=30)
    out["carrier"] = f["carrier"]
    out["origin"] = f["origin"]
    out["dest"] = f["dest"]
    return out


def _expanding_rate(f, keys, name, m=20.0, window_days=None):
    """Smoothed delay rate of `keys` using only flights on *previous* days."""
    ok = f[f.is_cancelled == 0]
    daily = ok.groupby(keys + ["date"]).agg(n=("delayed", "size"), d=("delayed", "sum")).reset_index()
    daily = daily.sort_values(keys + ["date"])
    g = daily.groupby(keys, sort=False)
    if window_days is None:
        daily["n_past"] = g["n"].cumsum() - daily["n"]
        daily["d_past"] = g["d"].cumsum() - daily["d"]
    else:  # rolling window of previous `window_days` calendar days
        def roll(s):
            s = s.set_index("date")[["n", "d"]].asfreq("D", fill_value=0)
            r = s.rolling(window_days, min_periods=1).sum().shift(1).fillna(0)
            return r
        parts = []
        for k, grp in g:
            r = roll(grp)
            k = k if isinstance(k, tuple) else (k,)
            for col, val in zip(keys, k):
                r[col] = val
            parts.append(r.reset_index())
        rr = pd.concat(parts).rename(columns={"n": "n_past", "d": "d_past"})
        daily = daily.drop(columns=["n", "d"]).merge(rr, on=keys + ["date"], how="left")
    # global prior from previous days only
    glob = ok.groupby("date")["delayed"].agg(["size", "sum"]).sort_index()
    prior = ((glob["sum"].cumsum() - glob["sum"]) / (glob["size"].cumsum() - glob["size"])).fillna(ok["delayed"].mean())
    daily["prior"] = daily["date"].map(prior)
    daily[name] = (daily["d_past"] + m * daily["prior"]) / (daily["n_past"] + m)
    res = f[keys + ["date"]].merge(daily[keys + ["date", name]], on=keys + ["date"], how="left")
    fill = f["date"].map(prior).fillna(ok["delayed"].mean())
    return res[name].fillna(fill).values


def history_features(f: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=f.index)
    f = f.copy()
    f["dep_hour"] = f["sched_dep_min"] // 60
    f["flight_key"] = f["carrier"] + f["flight"].astype(str)
    out["hist_rate_origin_hour"] = _expanding_rate(f, ["origin", "dep_hour"], "r")
    out["hist_rate_carrier"] = _expanding_rate(f, ["carrier"], "r")
    out["hist_rate_route"] = _expanding_rate(f, ["origin", "dest"], "r")
    out["hist_rate_carrier_origin"] = _expanding_rate(f, ["carrier", "origin"], "r")
    out["hist_rate_flightno"] = _expanding_rate(f, ["flight_key"], "r")
    out["recent7_rate_origin"] = _expanding_rate(f, ["origin"], "r", window_days=7)
    out["recent7_rate_carrier"] = _expanding_rate(f, ["carrier"], "r", window_days=7)
    return out


def congestion_features(f: pd.DataFrame) -> pd.DataFrame:
    """Scheduled (planned) congestion: known from the timetable in advance."""
    out = pd.DataFrame(index=f.index)
    hour = f["sched_dep_min"] // 60
    key = [f["origin"], f["date"], hour]
    out["sched_deps_origin_hour"] = f.groupby(key)["flight_id"].transform("size")
    out["sched_deps_origin_day"] = f.groupby([f["origin"], f["date"]])["flight_id"].transform("size")
    out["sched_deps_carrier_origin_day"] = f.groupby([f["carrier"], f["origin"], f["date"]])["flight_id"].transform("size")
    return out


def aircraft_features(f: pd.DataFrame) -> pd.DataFrame:
    planes = load_table("planes")
    planes["year"] = pd.to_numeric(planes["year"], errors="coerce")
    p = f[["tailnum"]].merge(planes[["tailnum", "year", "seats", "engines", "manufacturer"]],
                             on="tailnum", how="left")
    out = pd.DataFrame(index=f.index)
    out["plane_age"] = (2023 - p["year"]).where(p["year"] > 1950).values
    out["seats"] = p["seats"].values
    out["engines"] = p["engines"].values
    man = p["manufacturer"].fillna("UNKNOWN").str.split().str[0]
    top = man.value_counts().index[:6]
    out["manufacturer"] = man.where(man.isin(top), "OTHER").values
    # Aircraft rotation plan (same tail, same day, NYC departures) - known from schedule
    g = f.assign(_t=f["tailnum"].fillna("NA_" + f["flight_id"].astype(str)))
    g = g.sort_values(["_t", "date", "sched_dep"])
    grp = g.groupby(["_t", "date"], sort=False)
    g["tail_leg_index"] = grp.cumcount()
    g["tail_legs_today"] = grp["flight_id"].transform("size")
    g["sched_gap_prev_tail"] = grp["sched_dep"].diff().dt.total_seconds() / 60
    out = out.join(g[["tail_leg_index", "tail_legs_today", "sched_gap_prev_tail"]])
    return out


def oracle_weather(f: pd.DataFrame, w: pd.DataFrame) -> pd.DataFrame:
    """Actual weather at the scheduled departure hour (= perfect forecast)."""
    key = f[["origin"]].assign(time_hour=f["sched_dep"].dt.floor("h"))
    m = key.merge(w[["origin", "time_hour"] + WEATHER_VARS], on=["origin", "time_hour"], how="left")
    return pd.DataFrame({f"wx_dep_{v}": m[v].values for v in WEATHER_VARS}, index=f.index)


# --------------------------------------------------------------------------- H2
def observed_weather(f: pd.DataFrame, w: pd.DataFrame, horizon_min: int) -> pd.DataFrame:
    """Latest hourly observation at or before t_pred, plus 3-hour trends."""
    w = w.sort_values(["origin", "time_hour"]).copy()
    g = w.groupby("origin")
    w["precip_3h"] = g["precip"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    w["visib_min_3h"] = g["visib"].transform(lambda s: s.rolling(3, min_periods=1).min())
    w["pressure_chg_3h"] = g["pressure"].diff(3)
    w["wind_gust_max_3h"] = g["wind_gust"].transform(lambda s: s.rolling(3, min_periods=1).max())
    t_pred = f["sched_dep"] - pd.Timedelta(minutes=horizon_min)
    key = f[["origin"]].assign(time_hour=t_pred.dt.floor("h"))
    cols = WEATHER_VARS + ["precip_3h", "visib_min_3h", "pressure_chg_3h", "wind_gust_max_3h"]
    m = key.merge(w[["origin", "time_hour"] + cols], on=["origin", "time_hour"], how="left")
    return pd.DataFrame({f"wx_obs_{v}": m[v].values for v in cols}, index=f.index)


def live_state_features(f: pd.DataFrame, horizon_min: int) -> pd.DataFrame:
    """Live airport state at t_pred = sched_dep - horizon, per origin-day.

    rt_n_departed / rt_mean_delay / rt_frac_delayed: flights from the same origin
        that actually departed in (t_pred - 60, t_pred].
    rt_backlog: flights scheduled in (t_pred - 180, t_pred] that had NOT departed
        by t_pred (includes cancellations, which are unknown at that time).
    """
    out = np.full((len(f), 5), np.nan)
    epoch = pd.Timestamp("2023-01-01")
    sched = ((f["sched_dep"] - epoch).dt.total_seconds() / 60).values.astype(float)
    actual = ((f["actual_dep"] - epoch).dt.total_seconds() / 60).values.astype(float)
    actual[f["is_cancelled"].values == 1] = np.inf
    actual[f["actual_dep"].isna().values] = np.inf
    delay = f["dep_delay"].values
    W, B = C.REALTIME_WINDOW_MIN, C.BACKLOG_WINDOW_MIN
    for _, idx in f.groupby(["origin", "date"]).indices.items():
        s, a, d = sched[idx], actual[idx], delay[idx]
        t = s - horizon_min
        dep_win = (a[None, :] > (t[:, None] - W)) & (a[None, :] <= t[:, None])
        n_dep = dep_win.sum(1)
        dsum = np.where(dep_win, np.nan_to_num(d)[None, :], 0).sum(1)
        dlate = np.where(dep_win, (np.nan_to_num(d) >= 15)[None, :], 0).sum(1)
        sched_win = (s[None, :] > (t[:, None] - B)) & (s[None, :] <= t[:, None])
        backlog = (sched_win & (a[None, :] > t[:, None])).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[idx, 0] = n_dep
            out[idx, 1] = np.where(n_dep > 0, dsum / n_dep, np.nan)
            out[idx, 2] = np.where(n_dep > 0, dlate / n_dep, np.nan)
            out[idx, 3] = backlog
            out[idx, 4] = np.where(sched_win.sum(1) > 0, backlog / sched_win.sum(1), 0)
    cols = ["rt_n_departed", "rt_mean_delay", "rt_frac_delayed", "rt_backlog", "rt_backlog_ratio"]
    return pd.DataFrame(out, columns=cols, index=f.index)


def tail_propagation_features(f: pd.DataFrame, horizon_min: int) -> pd.DataFrame:
    """Delay of the same aircraft's previous NYC departure, as observable at t_pred."""
    g = f[["flight_id", "tailnum", "date", "sched_dep", "actual_dep", "dep_delay", "is_cancelled"]].copy()
    g = g[g.tailnum.notna()].sort_values(["tailnum", "date", "sched_dep"])
    grp = g.groupby(["tailnum", "date"], sort=False)
    for c in ["sched_dep", "actual_dep", "dep_delay", "is_cancelled"]:
        g[f"prev_{c}"] = grp[c].shift(1)
    t_pred = g["sched_dep"] - pd.Timedelta(minutes=horizon_min)
    has_prev = g["prev_sched_dep"].notna()
    departed = has_prev & g["prev_actual_dep"].notna() & (g["prev_actual_dep"] <= t_pred)
    overdue = has_prev & ~departed & (g["prev_sched_dep"] <= t_pred)
    obs = pd.Series(np.nan, index=g.index)
    obs[departed] = g.loc[departed, "prev_dep_delay"]
    obs[overdue] = (t_pred[overdue] - g.loc[overdue, "prev_sched_dep"]).dt.total_seconds() / 60
    res = pd.DataFrame({"prev_tail_delay_obs": obs, "prev_tail_overdue": overdue.astype(int)}, index=g.index)
    return res.reindex(f.index)


# ------------------------------------------------------------------- assembly
FEATURE_GROUPS = {}


def build_all() -> pd.DataFrame:
    f = pd.read_parquet(C.DATA_PROC / "flights_clean.parquet")
    w = load_table("weather")
    w["time_hour"] = pd.to_datetime(w["time_hour"]).astype("datetime64[ns]")
    for c in ["date", "sched_dep", "actual_dep"]:
        f[c] = pd.to_datetime(f[c]).astype("datetime64[ns]")
    parts = {
        "schedule": schedule_features(f),
        "history": history_features(f),
        "congestion": congestion_features(f),
        "aircraft": aircraft_features(f),
        "wx_oracle": oracle_weather(f, w),
        "wx_obs": observed_weather(f, w, C.HORIZON_H2_MIN),
        "live": live_state_features(f, C.HORIZON_H2_MIN),
        "tailprop": tail_propagation_features(f, C.HORIZON_H2_MIN),
    }
    for k, v in parts.items():
        FEATURE_GROUPS[k] = list(v.columns)
    meta = f[["flight_id", "date", "split", "delayed", "dep_delay", "is_cancelled", "tailnum"]]
    X = pd.concat([meta] + list(parts.values()), axis=1)
    X.to_parquet(C.DATA_PROC / "features.parquet", index=False)
    pd.Series({k: ",".join(v) for k, v in FEATURE_GROUPS.items()}).to_json(C.DATA_PROC / "feature_groups.json")
    print(f"[features] {X.shape[0]:,} rows x {X.shape[1]} cols; groups: "
          + ", ".join(f"{k}={len(v)}" for k, v in FEATURE_GROUPS.items()))
    return X


if __name__ == "__main__":
    build_all()
