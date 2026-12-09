"""Download, load and clean the raw tables.

Output: data/processed/flights_clean.parquet (one row per flight, cancelled
flights kept with is_cancelled=1 because they are needed for live-state
features; they are removed from the modelling set later).
"""
import urllib.request

import numpy as np
import pandas as pd
import pyreadr

from . import config as C


def download_raw(force: bool = False) -> None:
    C.DATA_RAW.mkdir(parents=True, exist_ok=True)
    for t in C.RAW_TABLES:
        dst = C.DATA_RAW / f"{t}.rda"
        if dst.exists() and not force:
            continue
        url = C.RAW_BASE_URL + f"{t}.rda"
        print(f"[data] downloading {url}")
        urllib.request.urlretrieve(url, dst)


def load_table(name: str) -> pd.DataFrame:
    df = pyreadr.read_r(str(C.DATA_RAW / f"{name}.rda"))[name]
    # pyreadr returns pandas "string" dtype; convert to plain object for portability
    for c in df.columns:
        if str(df[c].dtype) == "string":
            df[c] = df[c].astype(object)
    return df


def hhmm_to_minutes(x: pd.Series) -> pd.Series:
    x = pd.to_numeric(x, errors="coerce")
    return (x // 100) * 60 + (x % 100)


def build_clean_flights() -> pd.DataFrame:
    f = load_table("flights")
    f["date"] = pd.to_datetime(dict(year=f.year, month=f.month, day=f.day))
    f["sched_dep_min"] = hhmm_to_minutes(f.sched_dep_time)            # minute of day
    f["sched_arr_min"] = hhmm_to_minutes(f.sched_arr_time)
    f["sched_dep"] = f["date"] + pd.to_timedelta(f["sched_dep_min"], unit="m")
    f["is_cancelled"] = f["dep_delay"].isna().astype(int)
    # Actual departure = scheduled + delay (robust to after-midnight dep_time values)
    f["actual_dep"] = f["sched_dep"] + pd.to_timedelta(f["dep_delay"], unit="m")
    f["delayed"] = (f["dep_delay"] >= C.DELAY_THRESHOLD_MIN).astype(float)
    f.loc[f.is_cancelled == 1, "delayed"] = np.nan
    f = f.sort_values(["sched_dep", "origin", "carrier", "flight"]).reset_index(drop=True)
    f["flight_id"] = np.arange(len(f))
    keep = ["flight_id", "date", "month", "day", "sched_dep", "sched_dep_min", "sched_arr_min",
            "actual_dep", "dep_delay", "arr_delay", "delayed", "is_cancelled", "carrier",
            "flight", "tailnum", "origin", "dest", "distance", "air_time"]
    return f[keep]


def assign_split(month: pd.Series) -> pd.Series:
    return np.select([month.isin(C.TRAIN_MONTHS), month.isin(C.VAL_MONTHS), month.isin(C.TEST_MONTHS)],
                     ["train", "val", "test"], default="none")


def main():
    download_raw()
    C.DATA_PROC.mkdir(parents=True, exist_ok=True)
    f = build_clean_flights()
    f["split"] = assign_split(f["month"])
    f.to_parquet(C.DATA_PROC / "flights_clean.parquet", index=False)
    print(f"[data] {len(f):,} flights, {f.is_cancelled.sum():,} cancelled; "
          f"delay rate (non-cancelled) = {f.delayed.mean():.3f}")


if __name__ == "__main__":
    main()
