"""Error analysis + result figures from results/test_predictions.parquet."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve, recall_score

from . import config as C
from . import plotstyle as S

S.apply()
import matplotlib.pyplot as plt  # noqa: E402

CURVES = [("E-01", "LogReg · schedule (E-01)"), ("E-04", "RandForest · sched+hist (E-04)"),
          ("E-07", "LightGBM · D-1 features (E-07)"), ("E-09", "LightGBM · H-2 features (E-09)")]


def ece(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def main():
    P = pd.read_parquet(C.RESULTS / "test_predictions.parquet")
    thr = json.load(open(C.RESULTS / "thresholds.json"))
    res = pd.read_csv(C.RESULTS / "experiments.csv")
    imp = pd.read_csv(C.RESULTS / "lgb_gain_importance.csv", index_col=0)
    y = P.delayed.values
    out = {}

    # ---- aggregated multi-seed table for the report
    agg = res.groupby(["exp_id", "model", "features"]).agg(
        n_seeds=("seed", "size"),
        **{f"{m}_mean": (f"test_{m}", "mean") for m in ["f1", "precision", "recall", "roc_auc", "pr_auc", "brier"]},
        f1_std=("test_f1", "std"), pr_auc_std=("test_pr_auc", "std"), val_f1=("val_f1", "mean"),
        train_sec=("train_sec", "mean")).reset_index()
    agg.round(4).to_csv(C.RESULTS / "experiments_summary.csv", index=False)

    # ---- error analysis for the main model (E-09) vs D-1 model (E-07)
    for e in ["E-07", "E-09"]:
        yhat = (P[f"p_{e}"] >= thr[e]).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()
        out[e] = dict(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), ece=ece(y, P[f"p_{e}"].values))
        P[f"yhat_{e}"] = yhat
    bins = [-1e9, 0, 14.99, 30, 60, 120, 1e9]
    labels = ["≤0\n(on time)", "1–14", "15–30", "30–60", "60–120", ">120"]
    P["delay_bucket"] = pd.cut(P.dep_delay, bins=bins, labels=labels)
    by_bucket = P.groupby("delay_bucket", observed=True).agg(
        n=("delayed", "size"), flag_D1=("yhat_E-07", "mean"), flag_H2=("yhat_E-09", "mean"))
    by_bucket.round(3).to_csv(C.RESULTS / "error_by_delay_bucket.csv")

    def slice_metrics(col):
        rows = []
        for k, d in P.groupby(col):
            if len(d) < 1000:
                continue
            rows.append(dict(group=k, n=len(d), delay_rate=d.delayed.mean(),
                             f1=f1_score(d.delayed, d["yhat_E-09"], zero_division=0),
                             recall=recall_score(d.delayed, d["yhat_E-09"], zero_division=0),
                             flag_rate=d["yhat_E-09"].mean()))
        return pd.DataFrame(rows).sort_values("n", ascending=False)
    for col in ["origin", "carrier", "month"]:
        slice_metrics(col).round(3).to_csv(C.RESULTS / f"slice_{col}.csv", index=False)
    P["tod"] = pd.cut(P.dep_hour, [0, 11, 16, 24], labels=["05–11", "12–16", "17–23"], right=False)
    slice_metrics("tod").round(3).to_csv(C.RESULTS / "slice_time_of_day.csv", index=False)
    json.dump(out, open(C.RESULTS / "error_analysis.json", "w"), indent=2)

    # ---- Figure 2: PR curves + ablation
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.15, 1]))
    a = ax[0]
    for i, (e, lab) in enumerate(CURVES):
        pr, rc, _ = precision_recall_curve(y, P[f"p_{e}"])
        a.plot(rc, pr, lw=2, color=S.SERIES[i], label=lab)
    a.axhline(y.mean(), color=S.TEXT2, lw=1, ls="--")
    a.text(0.02, y.mean() - 0.05, f"base rate {y.mean():.3f}", ha="left", color=S.TEXT2, fontsize=7)
    a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xlabel("recall (delayed)"); a.set_ylabel("precision")
    a.set_title("(a) Precision–recall on test (Nov–Dec)", loc="left")
    a.legend(fontsize=6.8, loc="upper right")
    a = ax[1]
    abl = [("E-07", "D-1 (sched+hist+cong+aircraft)"), ("E-08", "D-1 + perfect weather fcst"),
           ("E-09", "H-2 full"), ("E-11", "H-2 − observed weather"),
           ("E-12", "H-2 − aircraft rotation"), ("E-10", "H-2 − live airport state")]
    one = res[res.seed.isin([0, C.SEED])].set_index("exp_id")  # same seed for a fair ablation
    vals = [one.loc[e, "test_pr_auc"] for e, _ in abl]
    yy = np.arange(len(abl))[::-1]
    a.barh(yy, vals, color=[S.SERIES[0] if e == "E-09" else "#9ec5f4" for e, _ in abl], height=0.6)
    for yi, v in zip(yy, vals):
        a.text(v + 0.004, yi, f"{v:.3f}", va="center", fontsize=7, color=S.TEXT)
    a.set_yticks(yy); a.set_yticklabels([l for _, l in abl], fontsize=7)
    a.set_xlim(0.25, 0.41); a.set_xlabel("test PR-AUC (LightGBM, seed 42)")
    a.set_title("(b) Feature-group ablation", loc="left"); a.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig2_results.png"); plt.close(fig)

    # ---- Figure 3: error analysis
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    a = ax[0]
    x = np.arange(len(by_bucket)); w = 0.38
    a.bar(x - w / 2 - 0.01, by_bucket.flag_D1, w, color=S.SERIES[0], label="D-1 model (E-07)")
    a.bar(x + w / 2 + 0.01, by_bucket.flag_H2, w, color=S.SERIES[1], label="H-2 model (E-09)")
    a.axvline(1.5, ymax=0.66, color=S.TEXT2, lw=0.8, ls=":")
    a.text(0.65, 0.93, "flagged = false alarm", ha="center", fontsize=6.8, color=S.TEXT2, transform=a.get_xaxis_transform())
    a.text(3.6, 0.93, "flagged = caught delay", ha="center", fontsize=6.8, color=S.TEXT2, transform=a.get_xaxis_transform())
    a.set_xticks(x); a.set_xticklabels(by_bucket.index, fontsize=6.8)
    a.set_xlabel("actual departure delay (min)"); a.set_ylabel("share flagged as delayed"); a.set_ylim(0, 1)
    a.set_title("(a) Who gets flagged, by true delay", loc="left"); a.legend(fontsize=6.8, loc="upper left", bbox_to_anchor=(0, 0.89))
    a = ax[1]
    top = imp["E-09"].sort_values(ascending=False).head(12)
    top = top / top.sum()
    groups = json.load(open(C.DATA_PROC / "feature_groups.json"))
    gmap = {f: g for g, fs in groups.items() for f in fs.split(",")}
    gcol = {"live": S.SERIES[1], "tailprop": S.SERIES[2], "wx_obs": S.SERIES[6]}
    yy = np.arange(len(top))[::-1]
    a.barh(yy, top.values, color=[gcol.get(gmap[f], S.SERIES[0]) for f in top.index], height=0.65)
    a.set_yticks(yy); a.set_yticklabels(top.index, fontsize=6.8)
    a.set_xlabel("share of gain among top 12"); a.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    present = {gmap[f] for f in top.index}
    handles = [Patch(color=S.SERIES[0], label="D-1 features")] + [
        Patch(color=c, label=n) for g, c, n in [("live", S.SERIES[1], "live airport state"),
                                                 ("tailprop", S.SERIES[2], "aircraft rotation"),
                                                 ("wx_obs", S.SERIES[6], "observed weather")] if g in present]
    a.legend(handles=handles, fontsize=6.5, loc="lower right")
    a.set_title("(b) LightGBM H-2 feature importance", loc="left")
    fig.tight_layout(); fig.savefig(C.FIGURES / "fig3_errors.png"); plt.close(fig)
    print("[analysis] wrote figures/fig2_results.png, fig3_errors.png and results/*.csv")


if __name__ == "__main__":
    main()
