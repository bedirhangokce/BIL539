"""Figures for Progress Report 2 (reads results/pr2/*)."""
import json

import numpy as np
import pandas as pd

from . import config as C
from . import plotstyle as S

S.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

R = C.RESULTS / "pr2"
FIG = C.FIGURES


def _box(ax, x, y, w, h, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc=color, ec=S.TEXT2, lw=0.6))
    ax.text(x + 0.012, y + h - 0.035, title, fontsize=7.2, fontweight="bold", va="top", color=S.TEXT)
    ax.text(x + 0.012, y + h - 0.095, "\n".join(lines), fontsize=5.9, va="top", color=S.TEXT, linespacing=1.4)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=S.TEXT2, lw=0.9, shrinkA=0, shrinkB=0))


def fig_system():
    fig, ax = plt.subplots(figsize=(7.2, 2.05))
    ax.set_xlim(-0.012, 1.012); ax.set_ylim(0.06, 0.94); ax.axis("off")
    _box(ax, 0.00, 0.08, 0.17, 0.84, "1  Data", ["BTS on-time records", "435k NYC departures", "hourly ASOS weather",
                                                "FAA aircraft registry", "", "chronological split", "Jan–Aug / Sep–Oct /", "Nov–Dec"], "#eef4fc")
    _box(ax, 0.21, 0.08, 0.25, 0.84, "2  Features at t = dep − h", ["D-1 (known the evening before):",
                                                                    "  schedule, history rates,", "  planned congestion, aircraft",
                                                                    "H-h (known at t only):", "  observed weather, live airport",
                                                                    "  state, carrier backlog,", "  previous leg of the aircraft,",
                                                                    "  overnight carry-over"], "#eef4fc")
    _box(ax, 0.50, 0.08, 0.21, 0.84, "3  LightGBM heads", ["P(delay ≥ 15 min)", "  binary, Optuna-tuned",
                                                           "severity class", "  on time / 15–60 / >60",
                                                           "delay minutes", "  quantiles P50, P90", "",
                                                           "TreeSHAP per prediction"], "#fdf0ea")
    _box(ax, 0.75, 0.08, 0.25, 0.84, "4  Decision & audit", ["alert if P ≥ cost threshold",
                                                             "  C_FP / (C_FP + C_FN)", "explanation: top SHAP factors",
                                                             "monthly retraining (drift)", "fairness audit per carrier",
                                                             "  and airport", "", "output per flight (JSON)"], "#eaf6f0")
    for x0, x1 in [(0.17, 0.21), (0.46, 0.50), (0.71, 0.75)]:
        _arrow(ax, x0 + 0.004, 0.5, x1 - 0.004, 0.5)
    fig.savefig(FIG / "pr2_fig1_system.png")
    plt.close(fig)


def fig_horizon_drift():
    hz = pd.read_csv(R / "horizon.csv").sort_values("horizon_min", ascending=False)
    dr = pd.read_csv(R / "drift.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.1, 1]))
    a = ax[0]
    x = hz.horizon_min / 60
    a.plot(x, hz.test_pr_auc, color=S.TEXT, lw=2, marker="o", ms=4)
    a.text(0.44, hz.test_pr_auc.iloc[-1], "all flights", va="center", fontsize=6.6, color=S.TEXT)
    for i, (k, lab) in enumerate([("morning", "dep. 05–10 h"), ("midday", "dep. 11–16 h"), ("evening", "dep. 17–23 h")]):
        a.plot(x, hz[f"pr_auc_{k}"], color=S.SERIES[i], lw=1.6, marker="o", ms=3)
        a.text(0.44, hz[f"pr_auc_{k}"].iloc[-1], lab, va="center", fontsize=6.6, color=S.TEXT)
    a.set_xscale("log"); a.set_xlim(40, 0.14)
    ticks = [24, 6, 4, 2, 1, 0.5]
    a.set_xticks(ticks); a.set_xticklabels(["D-1", "6 h", "4 h", "2 h", "1 h", "30 m"])
    a.minorticks_off()
    a.set_xlabel("prediction made … before departure"); a.set_ylabel("test PR-AUC")
    a.set_title("(a) Earlier prediction, less signal", loc="left")
    a = ax[1]
    for i, v in enumerate(["monthly retrain", "monthly retrain + recency weights"]):
        d = dr[dr.variant == v].sort_values("test_month")
        a.plot(d.test_month, d.test_f1, color=S.SERIES[i], lw=1.8, marker="o", ms=3.5, label=v)
    st = dr[dr.variant.str.startswith("static")]
    a.scatter(st.test_month, st.test_f1, color=S.TEXT, marker="D", s=22, zorder=5, label="static (Report 1 protocol)")
    rate = dr[dr.variant == "monthly retrain"].set_index("test_month").test_delay_rate
    a.set_xticks(range(4, 13))
    a.set_xticklabels([f"{m}\n{rate[i]:.0%}" for m, i in zip("AMJJASOND", range(4, 13))], fontsize=6.6)
    a.set_ylabel("test F1 (next month)"); a.set_xlabel("test month (2023) and its delay rate")
    a.set_title("(b) Rolling-origin evaluation", loc="left")
    a.legend(fontsize=6.4, loc="lower left")
    fig.tight_layout(); fig.savefig(FIG / "pr2_fig2_horizon_drift.png"); plt.close(fig)


def fig_shap_fair():
    imp = pd.read_csv(R / "shap_importance.csv", index_col=0)["mean_abs_shap"].head(12)
    groups = json.load(open(C.DATA_PROC / "feature_groups.json"))
    live_like = lambda f: f.startswith("rt") or f.startswith("prev_tail") or f.startswith("prevday") or f.startswith("tail_")
    fair = pd.read_csv(R / "fairness.csv")
    gt = json.load(open(R / "fairness_group_thresholds.json"))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.85), gridspec_kw=dict(width_ratios=[1, 1.05]))
    a = ax[0]
    yy = np.arange(len(imp))[::-1]
    names = [n.replace("__h", "") for n in imp.index]
    cols = [S.SERIES[1] if live_like(n) else (S.SERIES[6] if n.startswith("wx") else S.SERIES[0]) for n in names]
    a.barh(yy, imp.values, color=cols, height=0.65)
    a.set_yticks(yy); a.set_yticklabels(names, fontsize=6.6); a.grid(axis="y", visible=False)
    a.set_xlabel("mean |SHAP| (log-odds)")
    from matplotlib.patches import Patch
    a.legend(handles=[Patch(color=S.SERIES[0], label="known at D-1"), Patch(color=S.SERIES[1], label="live / carry-over (H-2)")],
             fontsize=6.4, loc="lower right")
    a.set_title("(a) Global SHAP importance (v1)", loc="left")
    a = ax[1]
    c = fair[fair.attribute == "carrier"].sort_values("delay_rate").copy()
    th = gt["thresholds"]
    X = pd.read_parquet(C.DATA_PROC / "features.parquet", columns=["flight_id", "carrier", "delayed", "split", "is_cancelled"])
    te = X[(X.split == "test") & (X.is_cancelled == 0)].merge(pd.read_parquet(R / "pred_test_v1.parquet"), on="flight_id")
    te["hit"] = te.p >= te.carrier.map(th)
    c["group_recall"] = [te[(te.carrier == k) & (te.delayed == 1)].hit.mean() for k in c.group]
    x = np.arange(len(c)); w = 0.38
    a.bar(x - w / 2 - 0.01, c.recall, w, color=S.SERIES[0], label="one global threshold")
    # recall with group thresholds is recomputed in the figure from saved predictions
    a.bar(x + w / 2 + 0.01, c.group_recall, w, color=S.SERIES[1], label="per-carrier threshold")
    a.set_xticks(x); a.set_xticklabels([f"{g}\n{r:.0%}" for g, r in zip(c.group, c.delay_rate)], fontsize=6.4)
    a.set_ylabel("recall of delayed flights"); a.set_ylim(0, 0.85)
    a.set_xlabel("carrier (test delay rate)")
    a.set_title("(b) Recall gap across carriers", loc="left")
    a.legend(fontsize=6.4, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "pr2_fig3_shap_fairness.png"); plt.close(fig)


if __name__ == "__main__":
    import sys
    for name in (sys.argv[1:] or ["system", "horizon_drift", "shap_fair"]):
        globals()[f"fig_{name}"]()
        print("figure", name)
