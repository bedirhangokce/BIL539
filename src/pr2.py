"""Progress-Report-2 experiments.  Usage:  python -m src.pr2 [stage ...]

Stages (default: all, in order)
  prep      build overnight + multi-horizon feature caches
  groups    ablation of the new feature groups at H-2            (N1)
  horizon   horizon curve: 6 h, 4 h, 2 h, 1 h, 30 min            (N2)
  tune      Optuna search for LightGBM on H-2 v2 + final 3-seed  (N4)
  dest      native categorical vs. no raw destination            (N4)
  severity  3-class severity + quantile regression of minutes    (N3)
  drift     rolling-origin monthly retraining, recency weights   (N5)
  decision  cost-sensitive thresholds + SHAP explanations        (N6)
  fairness  per-carrier / per-airport audit, group thresholds    (N7)
  mlp       neural (MLP) comparison
  month     check whether the month feature hurts (unseen test months)
  compute   model size, parameters, latency
Outputs: results/pr2/*.csv|json, models in results/pr2/.
"""
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             mean_absolute_error, precision_score, recall_score, roc_auc_score)

from . import config as C
from . import features_v2 as F2
from .train import CAT, best_threshold, feature_sets

OUT = C.RESULTS / "pr2"
HORIZONS = [360, 240, 120, 60, 30]
BASE = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100,
            feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
            verbose=-1, num_threads=0)


# ------------------------------------------------------------------ data
def load_all(h=120):
    X = pd.read_parquet(C.DATA_PROC / "features.parquet")
    groups = {k: v.split(",") for k, v in json.load(open(C.DATA_PROC / "feature_groups.json")).items()}
    on = pd.read_parquet(C.DATA_PROC / "overnight.parquet")
    hz = pd.read_parquet(C.DATA_PROC / f"hz_{h}.parquet").add_suffix("__h")
    X = pd.concat([X, on, hz], axis=1)
    X = X[X.is_cancelled == 0].reset_index(drop=True)
    X["delayed"] = X["delayed"].astype(int)
    X["dep_hour"] = X["dep_hour"].astype(int)
    groups["overnight"] = list(on.columns)
    hzc = list(hz.columns)
    groups["hz_live"] = [c for c in hzc if c.startswith("rt")]
    groups["hz_live_v1"] = [c for c in groups["hz_live"] if c.replace("__h", "") in groups["live"]]
    groups["hz_wx"] = [c for c in hzc if c.startswith("wx_obs")]
    groups["hz_tail"] = [c for c in hzc if c.startswith("prev_tail")]
    return X, groups


def sets_v2(g):
    fs = feature_sets(g)
    D1 = fs["D1"]
    fs["H2v2"] = D1 + g["overnight"] + g["hz_wx"] + g["hz_live"] + g["hz_tail"]
    fs["H2v2-overnight"] = D1 + g["hz_wx"] + g["hz_live"] + g["hz_tail"]
    fs["H2v2-livev2"] = D1 + g["overnight"] + g["hz_wx"] + g["hz_live_v1"] + g["hz_tail"]
    return fs


def split(X):
    return [X[X.split == s] for s in ["train", "val", "test"]]


def prep_frame(df, cols, ref):
    d = df[cols].copy()
    for c in cols:
        if c in CAT:
            d[c] = pd.Categorical(d[c], categories=sorted(ref[c].dropna().unique()))
    return d


def fit(tr, va, cols, params=None, seed=42, weight=None, label="delayed", rounds=3000):
    p = dict(BASE if params is None else params, seed=seed)
    dtr = lgb.Dataset(prep_frame(tr, cols, tr), tr[label].values, weight=weight)
    dva = lgb.Dataset(prep_frame(va, cols, tr), va[label].values, reference=dtr)
    t0 = time.time()
    b = lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    b.train_seconds = time.time() - t0
    b.ref = tr
    return b


def predict(b, df, cols):
    return b.predict(prep_frame(df, cols, b.ref), num_iteration=b.best_iteration)


def metrics(y, p, thr):
    yh = (p >= thr).astype(int)
    return dict(f1=f1_score(y, yh, zero_division=0), precision=precision_score(y, yh, zero_division=0),
                recall=recall_score(y, yh, zero_division=0), roc_auc=roc_auc_score(y, p),
                pr_auc=average_precision_score(y, p), brier=brier_score_loss(y, p))


def evaluate(b, va, te, cols, **extra):
    pva, pte = predict(b, va, cols), predict(b, te, cols)
    thr = best_threshold(va.delayed.values, pva)
    r = dict(val_pr_auc=average_precision_score(va.delayed, pva), threshold=thr,
             **{f"test_{k}": v for k, v in metrics(te.delayed.values, pte, thr).items()},
             trees=b.best_iteration, train_sec=round(b.train_seconds, 1), **extra)
    return r, pva, pte


def save(df, name):
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / name, index=False)
    print(df.round(4).to_string())


# ------------------------------------------------------------------ stages
def stage_prep():
    f, w = F2.load_frames()
    t0 = time.time()
    F2.overnight_features(f).to_parquet(C.DATA_PROC / "overnight.parquet", index=False)
    for h in HORIZONS:
        F2.build_horizon(h, f, w).to_parquet(C.DATA_PROC / f"hz_{h}.parquet", index=False)
        print(f"[prep] horizon {h} min done ({time.time() - t0:.0f}s)")
    json.dump({"feature_build_sec": time.time() - t0}, open(OUT / "prep_time.json", "w"))


def stage_groups():
    X, g = load_all(120)
    fs = sets_v2(g)
    tr, va, te = split(X)
    rows = []
    # Report-1 main model, rebuilt from the cache (sanity check), then the new groups
    fs["H2(v1)"] = fs["D1"] + g["hz_wx"] + g["hz_live_v1"] + g["hz_tail"]
    for name in ["H2(v1)", "H2v2-overnight", "H2v2-livev2", "H2v2"]:
        b = fit(tr, va, fs[name])
        r, _, pte = evaluate(b, va, te, fs[name], features=name, n_features=len(fs[name]))
        am = te.dep_hour < 11
        thr = r["threshold"]
        r["test_recall_morning"] = recall_score(te.delayed[am], pte[am.values] >= thr)
        r["test_f1_morning"] = f1_score(te.delayed[am], pte[am.values] >= thr)
        rows.append(r)
    save(pd.DataFrame(rows), "groups.csv")


def stage_horizon():
    rows = []
    for h in [None] + HORIZONS:
        X, g = load_all(120 if h is None else h)
        fs = sets_v2(g)
        tr, va, te = split(X)
        cols = fs["D1"] if h is None else fs["H2v2"]
        b = fit(tr, va, cols)
        r, _, pte = evaluate(b, va, te, cols, horizon_min=h if h else 1440, features="D1" if h is None else "H-h v2")
        thr = r["threshold"]
        for name, mask in [("morning", te.dep_hour < 11), ("midday", te.dep_hour.between(11, 16)),
                           ("evening", te.dep_hour >= 17)]:
            r[f"pr_auc_{name}"] = average_precision_score(te.delayed[mask], pte[mask.values])
            r[f"recall_{name}"] = recall_score(te.delayed[mask], pte[mask.values] >= thr)
        rows.append(r)
        print(f"[horizon] {h} done")
    save(pd.DataFrame(rows), "horizon.csv")


def stage_tune(n_trials=int(os.environ.get("N_TRIALS", 30))):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X, g = load_all(120)
    cols = sets_v2(g)["H2v2"]
    tr, va, te = split(X)

    def objective(trial):
        p = dict(BASE,
                 learning_rate=trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                 num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
                 min_child_samples=trial.suggest_int("min_child_samples", 20, 1000, log=True),
                 feature_fraction=trial.suggest_float("feature_fraction", 0.4, 1.0),
                 bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0),
                 lambda_l2=trial.suggest_float("lambda_l2", 1e-3, 30, log=True),
                 cat_smooth=trial.suggest_float("cat_smooth", 1, 100, log=True),
                 min_data_per_group=trial.suggest_int("min_data_per_group", 20, 500, log=True))
        b = fit(tr, va, cols, params=p)
        trial.set_user_attr("trees", b.best_iteration)
        trial.set_user_attr("sec", b.train_seconds)
        return average_precision_score(va.delayed, predict(b, va, cols))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.enqueue_trial({k: BASE[k] for k in ["learning_rate", "num_leaves", "min_child_samples",
                                             "feature_fraction", "bagging_fraction", "lambda_l2"]}
                        | {"cat_smooth": 10.0, "min_data_per_group": 100})
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials)
    trials = study.trials_dataframe()
    trials.to_csv(OUT / "optuna_trials.csv", index=False)
    best = dict(BASE, **study.best_params)
    json.dump({"best_params": best, "best_val_pr_auc": study.best_value, "n_trials": n_trials,
               "search_sec": time.time() - t0}, open(OUT / "best_params.json", "w"), indent=2)
    # final v1 model: tuned params, 3 seeds; keep seed-42 predictions
    rows, preds = [], {}
    for sd in C.SEEDS:
        b = fit(tr, va, cols, params=best, seed=sd)
        r, pva, pte = evaluate(b, va, te, cols, seed=sd, features="H2v2 tuned")
        rows.append(r)
        if sd == C.SEED:
            b.save_model(str(OUT / "lgb_v1.txt"), num_iteration=b.best_iteration)
            preds = dict(val=pva, test=pte, thr=r["threshold"])
    # untuned H2v2 with 3 seeds for a fair comparison
    for sd in C.SEEDS:
        b = fit(tr, va, cols, seed=sd)
        r, _, _ = evaluate(b, va, te, cols, seed=sd, features="H2v2 default")
        rows.append(r)
    save(pd.DataFrame(rows), "tuned.csv")
    va_out = va[["flight_id"]].assign(p=preds["val"])
    te_out = te[["flight_id"]].assign(p=preds["test"])
    va_out.to_parquet(OUT / "pred_val_v1.parquet", index=False)
    te_out.to_parquet(OUT / "pred_test_v1.parquet", index=False)
    json.dump({"threshold_f1": preds["thr"]}, open(OUT / "v1_threshold.json", "w"))


def tuned_params():
    return json.load(open(OUT / "best_params.json"))["best_params"]


def stage_dest():
    X, g = load_all(120)
    cols = sets_v2(g)["H2v2"]
    tr, va, te = split(X)
    rows = []
    for name, cs in [("dest as native categorical", cols), ("no raw dest (history rates only)",
                                                           [c for c in cols if c != "dest"])]:
        b = fit(tr, va, cs, params=tuned_params())
        r, _, _ = evaluate(b, va, te, cs, variant=name)
        rows.append(r)
    save(pd.DataFrame(rows), "dest.csv")


def stage_severity():
    X, g = load_all(120)
    cols = sets_v2(g)["H2v2"]
    X["sev"] = np.select([X.dep_delay < 15, X.dep_delay < 60], [0, 1], 2)
    X["delay_clip"] = X.dep_delay.clip(-30, 600)
    tr, va, te = split(X)
    res = {}
    # 3-class severity
    p = dict(tuned_params(), objective="multiclass", num_class=3)
    p.pop("metric", None)
    b = fit(tr, va, cols, params=p, label="sev")
    P = predict(b, te, cols)
    # class-prior adjustment tuned on validation for macro-F1 (simple per-class weights)
    Pv = predict(b, va, cols)
    best_w, best_f = (1, 1, 1), -1
    for w1 in [1, 1.5, 2, 2.5, 3, 4]:
        for w2 in [1, 1.5, 2, 3, 4, 6]:
            f = f1_score(va.sev, (Pv * [1, w1, w2]).argmax(1), average="macro")
            if f > best_f:
                best_w, best_f = (1, w1, w2), f
    yh = (P * best_w).argmax(1)
    res["severity"] = dict(class_weights=best_w, macro_f1=f1_score(te.sev, yh, average="macro"),
                           per_class_recall=recall_score(te.sev, yh, average=None).tolist(),
                           per_class_precision=precision_score(te.sev, yh, average=None).tolist(),
                           confusion=confusion_matrix(te.sev, yh).tolist(),
                           class_share_test=np.bincount(te.sev).tolist(), trees=b.best_iteration)
    # baseline: multinomial logistic regression on schedule features
    from .train import make_lr
    S = feature_sets(g)["S"]
    lr = make_lr(S, 42)
    lr.set_params(clf__class_weight="balanced")
    lr.fit(tr[S], tr.sev)
    yl = lr.predict(te[S])
    res["severity_baseline_logreg"] = dict(macro_f1=f1_score(te.sev, yl, average="macro"),
                                           per_class_recall=recall_score(te.sev, yl, average=None).tolist())
    # quantile regression of delay minutes
    q = {}
    for a in [0.5, 0.9]:
        pq = dict(tuned_params(), objective="quantile", alpha=a)
        pq.pop("metric", None)
        bq = fit(tr, va, cols, params=pq, label="delay_clip")
        q[a] = predict(bq, te, cols)
    y = te.delay_clip.values
    res["quantile"] = dict(mae_p50=mean_absolute_error(y, q[0.5]),
                           mae_baseline_train_median=mean_absolute_error(y, np.full_like(y, tr.delay_clip.median())),
                           coverage_p90=float((y <= q[0.9]).mean()),
                           mean_p90_minutes=float(q[0.9].mean()),
                           mae_p50_delayed_only=mean_absolute_error(y[te.delayed == 1], q[0.5][te.delayed.values == 1]))
    json.dump(res, open(OUT / "severity.json", "w"), indent=2)
    pd.DataFrame({"flight_id": te.flight_id.values, "p50": q[0.5], "p90": q[0.9]}).to_parquet(
        OUT / "pred_test_quantiles.parquet", index=False)
    print(json.dumps(res, indent=1))


def stage_drift():
    X, g = load_all(120)
    cols = sets_v2(g)["H2v2"]
    params = tuned_params()
    rows = []
    for m in range(4, 13):
        trm, vam, tem = X[X.month < m - 1], X[X.month == m - 1], X[X.month == m]
        for variant in ["monthly retrain", "monthly retrain + recency weights"]:
            w = None
            if "recency" in variant:
                age = (m - 1 - trm.month).values  # months back from the validation month
                w = 0.5 ** (age / 3.0)            # half-life 3 months
            b = fit(trm, vam, cols, params=params, weight=w)
            r, _, _ = evaluate(b, vam, tem, cols, test_month=m, variant=variant,
                               test_delay_rate=tem.delayed.mean())
            rows.append(r)
        print(f"[drift] month {m} done")
    # static model (Report-1 protocol) evaluated per test month
    tr, va, te = split(X)
    b = fit(tr, va, cols, params=params)
    pva = predict(b, va, cols)
    thr = best_threshold(va.delayed.values, pva)
    for m in [11, 12]:
        tem = X[X.month == m]
        r = dict(test_month=m, variant="static (train Jan-Aug)", threshold=thr,
                 test_delay_rate=tem.delayed.mean(),
                 **{f"test_{k}": v for k, v in metrics(tem.delayed.values, predict(b, tem, cols), thr).items()})
        rows.append(r)
    save(pd.DataFrame(rows), "drift.csv")


def stage_decision():
    X, g = load_all(120)
    cols = sets_v2(g)["H2v2"]
    tr, va, te = split(X)
    pva = pd.read_parquet(OUT / "pred_val_v1.parquet")["p"].values
    pte = pd.read_parquet(OUT / "pred_test_v1.parquet")["p"].values
    yv, yt = va.delayed.values, te.delayed.values
    rows = []
    grid = np.linspace(0.01, 0.99, 197)
    for ratio in [1, 2, 3, 5, 10]:          # cost of a missed delay / cost of a false alarm
        cost = lambda y, p, t: ((p >= t) & (y == 0)).sum() * 1 + ((p < t) & (y == 1)).sum() * ratio
        t_val = grid[np.argmin([cost(yv, pva, t) for t in grid])]
        t_bayes = 1 / (1 + ratio)
        n = len(yt)
        rows.append(dict(cost_ratio=ratio, thr_val_tuned=t_val, thr_bayes=t_bayes,
                         cost_never_alert=cost(yt, pte, 2) / n, cost_always_alert=cost(yt, pte, -1) / n,
                         cost_val_tuned=cost(yt, pte, t_val) / n, cost_bayes=cost(yt, pte, t_bayes) / n,
                         alert_rate=(pte >= t_val).mean(), recall=recall_score(yt, pte >= t_val),
                         precision=precision_score(yt, pte >= t_val)))
    save(pd.DataFrame(rows), "decision_costs.csv")
    # SHAP values (exact TreeSHAP from LightGBM) on the test set
    b = lgb.Booster(model_file=str(OUT / "lgb_v1.txt"))
    Xte = prep_frame(te, cols, tr)
    contrib = b.predict(Xte, pred_contrib=True)
    shap = pd.DataFrame(contrib[:, :-1], columns=cols)
    imp = shap.abs().mean().sort_values(ascending=False)
    imp.rename("mean_abs_shap").to_csv(OUT / "shap_importance.csv")
    # two worked examples: an evening flight flagged correctly and a morning miss
    te2 = te.reset_index(drop=True).assign(p=pte)
    thr = json.load(open(OUT / "v1_threshold.json"))["threshold_f1"]
    ex = {}
    cands = {"evening_hit": te2[(te2.dep_hour >= 17) & (te2.delayed == 1) & (te2.p >= thr) & (te2.p < 0.8)],
             "morning_miss": te2[(te2.dep_hour < 9) & (te2.dep_delay >= 45) & (te2.p < thr)]}
    for k, d in cands.items():
        i = d.sort_values("p", ascending=(k == "morning_miss")).index[len(d) // 2]
        row = te2.loc[i]
        s = shap.loc[i].sort_values(key=np.abs, ascending=False).head(6)
        ex[k] = dict(flight=f"{row.carrier} {row.origin}->{row.dest}", date=str(row.date)[:10],
                     sched_hour=int(row.dep_hour), dep_delay=float(row.dep_delay), p=float(row.p),
                     base_logit=float(contrib[i, -1]),
                     top_contrib={c: [float(s[c]), None if pd.isna(row[c]) else
                                      (float(row[c]) if isinstance(row[c], (int, float, np.floating, np.integer)) else str(row[c]))]
                                  for c in s.index})
    json.dump(ex, open(OUT / "shap_examples.json", "w"), indent=2, default=str)
    print(json.dumps(ex, indent=1, default=str))


def ece(y, p, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(y[idx == k].mean() - p[idx == k].mean()) * (idx == k).mean()
                     for k in range(bins) if (idx == k).any()))


def stage_fairness():
    X, g = load_all(120)
    tr, va, te = split(X)
    pva = pd.read_parquet(OUT / "pred_val_v1.parquet")["p"].values
    pte = pd.read_parquet(OUT / "pred_test_v1.parquet")["p"].values
    thr = json.load(open(OUT / "v1_threshold.json"))["threshold_f1"]
    va, te = va.assign(p=pva), te.assign(p=pte)
    rows = []
    for col in ["origin", "carrier"]:
        for k, d in te.groupby(col):
            if len(d) < 1500:
                continue
            y, p = d.delayed.values, d.p.values
            yh = p >= thr
            rows.append(dict(attribute=col, group=k, n=len(d), delay_rate=y.mean(), mean_p=p.mean(),
                             recall=recall_score(y, yh, zero_division=0),
                             fpr=(yh & (y == 0)).sum() / max((y == 0).sum(), 1),
                             precision=precision_score(y, yh, zero_division=0),
                             f1=f1_score(y, yh, zero_division=0), ece=ece(y, p),
                             pr_auc=average_precision_score(y, p)))
    fair = pd.DataFrame(rows)
    save(fair, "fairness.csv")
    # group-aware thresholds per carrier: hit the overall validation recall in every group
    overall_recall = recall_score(va.delayed, va.p >= thr)
    gthr = {}
    for k, d in va.groupby("carrier"):
        ts = np.linspace(0.02, 0.9, 177)
        rec = np.array([recall_score(d.delayed, d.p >= t, zero_division=0) for t in ts])
        ok = ts[rec >= overall_recall]
        gthr[k] = float(ok.max()) if len(ok) else thr
    te_thr = te.carrier.map(gthr).fillna(thr).values
    yh_g = te.p.values >= te_thr
    big = fair[fair.attribute == "carrier"].group
    rec_g = [recall_score(te.delayed[te.carrier == k], yh_g[(te.carrier == k).values]) for k in big]
    rec_s = fair[fair.attribute == "carrier"].recall.values
    summary = dict(single_threshold=dict(f1=f1_score(te.delayed, te.p >= thr), recall_gap=float(rec_s.max() - rec_s.min()),
                                         recall_min=float(rec_s.min()), recall_max=float(rec_s.max())),
                   group_thresholds=dict(f1=f1_score(te.delayed, yh_g), recall_gap=float(max(rec_g) - min(rec_g)),
                                         recall_min=float(min(rec_g)), recall_max=float(max(rec_g)),
                                         precision=precision_score(te.delayed, yh_g)),
                   thresholds=gthr)
    json.dump(summary, open(OUT / "fairness_group_thresholds.json", "w"), indent=2)
    print(json.dumps(summary, indent=1))


def stage_mlp():
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    X, g = load_all(120)
    cols = sets_v2(g)["H2v2"]
    tr, va, te = split(X)
    cat = [c for c in cols if c in CAT] + ["month", "day_of_week", "dep_hour"]
    num = [c for c in cols if c not in cat]
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), cat),
                             ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                                               ("sc", StandardScaler())]), num)])
    mlp = Pipeline([("pre", pre), ("clf", MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, batch_size=512,
                                                        learning_rate_init=1e-3, max_iter=30, early_stopping=True,
                                                        validation_fraction=0.1, n_iter_no_change=4, random_state=42))])
    t0 = time.time()
    mlp.fit(tr[cols], tr.delayed)
    sec = time.time() - t0
    pva, pte = mlp.predict_proba(va[cols])[:, 1], mlp.predict_proba(te[cols])[:, 1]
    thr = best_threshold(va.delayed.values, pva)
    n_params = sum(w.size for w in mlp.named_steps["clf"].coefs_) + sum(b.size for b in mlp.named_steps["clf"].intercepts_)
    r = dict(model="MLP (128-64)", features="H2v2", val_pr_auc=average_precision_score(va.delayed, pva), threshold=thr,
             **{f"test_{k}": v for k, v in metrics(te.delayed.values, pte, thr).items()},
             train_sec=round(sec, 1), n_params=int(n_params), epochs=mlp.named_steps["clf"].n_iter_)
    save(pd.DataFrame([r]), "mlp.csv")


def stage_month():
    """Is 'month' harmful? Test months (Nov, Dec) never occur in training."""
    X, g = load_all(120)
    cols = sets_v2(g)["H2v2"]
    tr, va, te = split(X)
    rows = []
    for name, cs in [("v1 (with month)", cols), ("v1 without month", [c for c in cols if c != "month"])]:
        for sd in C.SEEDS:
            b = fit(tr, va, cs, params=tuned_params(), seed=sd)
            r, _, _ = evaluate(b, va, te, cs, variant=name, seed=sd)
            rows.append(r)
    save(pd.DataFrame(rows), "month.csv")


def stage_compute():
    import resource
    X, g = load_all(120)
    cols = sets_v2(g)["H2v2"]
    tr, va, te = split(X)
    b = lgb.Booster(model_file=str(OUT / "lgb_v1.txt"))
    d = b.dump_model()
    n_trees = len(d["tree_info"])
    leaves = sum(t["num_leaves"] for t in d["tree_info"])
    # parameters: one threshold per split node + one value per leaf
    n_params = int(sum(2 * t["num_leaves"] - 1 for t in d["tree_info"]))
    Xte = prep_frame(te, cols, tr)
    t0 = time.time()
    for _ in range(5):
        b.predict(Xte)
    lat = (time.time() - t0) / 5 / len(Xte) * 1000 * 1000  # ms per 1,000 flights
    prep = json.load(open(OUT / "prep_time.json"))
    res = dict(trees=n_trees, total_leaves=int(leaves), parameters=n_params,
               model_file_kb=os.path.getsize(OUT / "lgb_v1.txt") / 1024,
               inference_ms_per_1000_flights=lat, test_rows=len(Xte),
               feature_build_sec_5_horizons=prep["feature_build_sec"],
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               cpu="2 vCPU (cloud container), no GPU", cost="$0 (CPU only, open data)")
    json.dump(res, open(OUT / "compute.json", "w"), indent=2)
    print(res)


STAGES = ["prep", "groups", "horizon", "tune", "dest", "severity", "drift", "decision", "fairness", "mlp", "month", "compute"]

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    todo = sys.argv[1:] or STAGES
    for s in todo:
        t0 = time.time()
        print(f"===== stage {s}")
        globals()[f"stage_{s}"]()
        print(f"===== stage {s} finished in {time.time() - t0:.0f}s")
