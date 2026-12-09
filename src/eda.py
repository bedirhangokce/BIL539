"""Exploratory data analysis: summary table + one 2x2 figure."""
import json

import numpy as np
import pandas as pd

from . import config as C
from . import plotstyle as S

S.apply()
import matplotlib.pyplot as plt  # noqa: E402


def main():
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    X = pd.read_parquet(C.DATA_PROC / "features.parquet")
    m = X[X.is_cancelled == 0]

    # ---- split summary
    summ = m.groupby("split").agg(flights=("delayed", "size"), delay_rate=("delayed", "mean"),
                                  mean_dep_delay=("dep_delay", "mean"),
                                  median_dep_delay=("dep_delay", "median"))
    summ = summ.loc[["train", "val", "test"]]
    summ.loc["all"] = [len(m), m.delayed.mean(), m.dep_delay.mean(), m.dep_delay.median()]
    summ.round(4).to_csv(C.RESULTS / "eda_split_summary.csv")
    stats = {
        "n_flights_total": int(len(X)), "n_cancelled": int(X.is_cancelled.sum()),
        "n_model": int(len(m)), "delay_rate": float(m.delayed.mean()),
        "n_carriers": int(m.carrier.nunique()), "n_dest": int(m.dest.nunique()),
        "share_dep_delay_ge60": float((m.dep_delay >= 60).mean()),
        "share_dep_delay_le0": float((m.dep_delay <= 0).mean()),
        "missing_share": {c: float(v) for c, v in X.isna().mean().items() if v > 0},
    }
    json.dump(stats, open(C.RESULTS / "eda_stats.json", "w"), indent=2)

    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.9))
    # (a) monthly delay rate with split shading
    a = ax[0, 0]
    mon = m.groupby("month")["delayed"].mean()
    for sp, months in [("val", C.VAL_MONTHS), ("test", C.TEST_MONTHS)]:
        a.axvspan(min(months) - 0.5, max(months) + 0.5, color=S.SPLIT_SHADE[sp], zorder=0)
        a.text(np.mean(months), 0.36, sp, ha="center", color=S.TEXT2, fontsize=7.5)
    a.text(4.5, 0.36, "train", ha="center", color=S.TEXT2, fontsize=7.5)
    a.bar(mon.index, mon.values, color=S.SERIES[0], width=0.7)
    a.set_xticks(range(1, 13)); a.set_xticklabels(list("JFMAMJJASOND"))
    a.set_ylim(0, 0.39); a.set_ylabel("share delayed ≥15 min")
    a.set_title("(a) Delay rate by month (chronological split)", loc="left")
    # (b) hour of day
    a = ax[0, 1]
    hr = m.groupby("dep_hour")["delayed"].agg(["mean", "size"])
    hr = hr[hr["size"] > 500]
    a.plot(hr.index, hr["mean"], color=S.SERIES[0], lw=2, marker="o", ms=3.5)
    a.set_xticks(range(6, 24, 3)); a.set_xticklabels([f"{h:02d}:00" for h in range(6, 24, 3)])
    a.set_xlabel("scheduled departure hour (local)"); a.set_ylabel("share delayed ≥15 min")
    a.set_title("(b) Delays accumulate through the day", loc="left")
    # (c) dep delay distribution
    a = ax[1, 0]
    d = m.dep_delay.clip(-30, 300)
    a.hist(d, bins=np.arange(-30, 302, 5), color=S.SERIES[0], edgecolor="white", linewidth=0.4)
    a.axvline(15, color=S.SERIES[1], lw=1.5)
    a.text(20, a.get_ylim()[1] * 0.85 if a.get_ylim()[1] else 1, "15-min threshold", color=S.TEXT, fontsize=7.5)
    a.set_yscale("log"); a.set_xlabel("departure delay (min, clipped to [-30, 300])"); a.set_ylabel("flights (log)")
    a.set_title("(c) Heavy-tailed delay distribution", loc="left")
    # (d) live backlog vs delay rate
    a = ax[1, 1]
    bins = [-0.5, 0.5, 2.5, 5.5, 10.5, 20.5, 1e9]
    labels = ["0", "1–2", "3–5", "6–10", "11–20", ">20"]
    b = pd.cut(m.rt_backlog, bins=bins, labels=labels)
    br = m.groupby(b, observed=True)["delayed"].mean()
    a.bar(range(len(br)), br.values, color=S.SERIES[0], width=0.7)
    a.set_xticks(range(len(br))); a.set_xticklabels(br.index)
    a.set_xlabel("airport backlog 2 h before departure (flights)")
    a.set_ylabel("share delayed ≥15 min")
    a.set_title("(d) Live airport backlog is a strong signal", loc="left")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "fig1_eda.png")
    print("[eda] saved figures/fig1_eda.png and results/eda_*.{csv,json}")


if __name__ == "__main__":
    main()
