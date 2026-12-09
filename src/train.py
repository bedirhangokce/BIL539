"""Train and evaluate baselines and the first version of the main approach.

Protocol
  * chronological split: train Jan-Aug, val Sep-Oct, test Nov-Dec 2023
  * the decision threshold of every model is tuned on VAL (max F1 for the
    'delayed' class) and then applied unchanged to TEST
  * LightGBM uses VAL for early stopping; test is touched once per experiment
Outputs results/experiments.csv and results/preds_<exp>.parquet
"""
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config as C

CAT = ["carrier", "origin", "dest", "manufacturer"]


def load():
    X = pd.read_parquet(C.DATA_PROC / "features.parquet")
    groups = {k: v.split(",") for k, v in json.load(open(C.DATA_PROC / "feature_groups.json")).items()}
    X = X[X.is_cancelled == 0].reset_index(drop=True)
    X["delayed"] = X["delayed"].astype(int)
    return X, groups


def feature_sets(g):
    S = g["schedule"]
    D1 = S + g["history"] + g["congestion"] + g["aircraft"]
    H2 = D1 + g["wx_obs"] + g["live"] + g["tailprop"]
    return {
        "S": S,                                   # proposal features only
        "S+Hist": S + g["history"],               # proposal "if time allows" extension
        "D1": D1,                                 # strategic horizon (day before)
        "D1+WxOracle": D1 + g["wx_oracle"],       # upper bound: perfect weather forecast
        "H2": H2,                                 # tactical horizon (2 h before)
        "H2-live": [c for c in H2 if c not in g["live"]],
        "H2-wx": [c for c in H2 if c not in g["wx_obs"]],
        "H2-tail": [c for c in H2 if c not in g["tailprop"]],
    }


def metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    return dict(threshold=thr, f1=f1_score(y, yhat, zero_division=0),
                precision=precision_score(y, yhat, zero_division=0),
                recall=recall_score(y, yhat, zero_division=0),
                roc_auc=roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5,
                pr_auc=average_precision_score(y, p), brier=brier_score_loss(y, p))


def best_threshold(y, p):
    if len(np.unique(p)) == 1:
        return 0.5
    grid = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197)))
    f1s = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f1s))])


# ------------------------------------------------------------------ models
def make_lr(cols, seed):
    cat = [c for c in cols if c in CAT] + [c for c in ["month", "day_of_week", "dep_hour"] if c in cols]
    num = [c for c in cols if c not in cat]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), cat),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), num)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(
        max_iter=2000, C=1.0, class_weight="balanced", random_state=seed))])


def make_rf(cols, seed):
    cat = [c for c in cols if c in CAT]
    num = [c for c in cols if c not in cat]
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
        ("num", SimpleImputer(strategy="constant", fill_value=-999), num)])
    return Pipeline([("pre", pre), ("clf", RandomForestClassifier(
        n_estimators=200, min_samples_leaf=20, max_features="sqrt", class_weight="balanced_subsample",
        n_jobs=-1, random_state=seed))])


LGB_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  verbose=-1, num_threads=0)


def fit_lgb(Xtr, ytr, Xva, yva, cols, seed):
    def prep(d):
        d = d[cols].copy()
        for c in cols:
            if c in CAT:
                d[c] = pd.Categorical(d[c], categories=sorted(Xtr[c].dropna().unique()))
        return d
    dtr = lgb.Dataset(prep(Xtr), ytr)
    dva = lgb.Dataset(prep(Xva), yva, reference=dtr)
    params = dict(LGB_PARAMS, seed=seed)
    booster = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    return booster, prep


# ------------------------------------------------------------------ runner
def run():
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    X, g = load()
    FS = feature_sets(g)
    tr, va, te = (X[X.split == s] for s in ["train", "val", "test"])
    ytr, yva, yte = tr.delayed.values, va.delayed.values, te.delayed.values
    rows, keep_preds = [], {}

    def record(exp, model, fs, seed, pva, pte, secs, notes="", extra=None):
        thr = best_threshold(yva, pva)
        mv, mt = metrics(yva, pva, thr), metrics(yte, pte, thr)
        r = dict(exp_id=exp, model=model, features=fs, n_features=len(FS.get(fs, [])), seed=seed,
                 **{f"val_{k}": v for k, v in mv.items()},
                 **{f"test_{k}": v for k, v in mt.items() if k != "threshold"},
                 train_sec=round(secs, 1), notes=notes, **(extra or {}))
        rows.append(r)
        print(f"  {exp:6s} {model:10s} {fs:12s} seed={seed} valF1={mv['f1']:.3f} "
              f"testF1={mt['f1']:.3f} AUC={mt['roc_auc']:.3f} PR-AUC={mt['pr_auc']:.3f} ({secs:.0f}s)")
        return thr

    # E-00 naive baselines
    p_prior = ytr.mean()
    record("E-00a", "Majority", "-", 0, np.zeros(len(yva)), np.zeros(len(yte)), 0, "always on-time")
    record("E-00b", "AllDelayed", "-", 0, np.ones(len(yva)), np.ones(len(yte)), 0, "always delayed")
    # E-00c heuristic: historical origin-hour delay rate used directly as a score
    record("E-00c", "HistRate", "S+Hist", 0, va.hist_rate_origin_hour.values,
           te.hist_rate_origin_hour.values, 0, "score = past delay rate of origin x hour")

    # E-01..E-04 classical ML baselines (proposal)
    for exp, mk, name, fs in [("E-01", make_lr, "LogReg", "S"), ("E-02", make_rf, "RandForest", "S"),
                              ("E-03", make_lr, "LogReg", "S+Hist"), ("E-04", make_rf, "RandForest", "S+Hist")]:
        seeds = [C.SEED] if name == "LogReg" else C.SEEDS
        for sd in seeds:
            t0 = time.time()
            m = mk(FS[fs], sd).fit(tr[FS[fs]], ytr)
            pva, pte = m.predict_proba(va[FS[fs]])[:, 1], m.predict_proba(te[FS[fs]])[:, 1]
            record(exp, name, fs, sd, pva, pte, time.time() - t0)
            if sd == C.SEED:
                keep_preds[exp] = pte

    # E-05.. main approach v0: LightGBM with engineered multi-source features
    importances = {}
    for exp, fs in [("E-05", "S"), ("E-06", "S+Hist"), ("E-07", "D1"), ("E-08", "D1+WxOracle"),
                    ("E-09", "H2"), ("E-10", "H2-live"), ("E-11", "H2-wx"), ("E-12", "H2-tail")]:
        seeds = C.SEEDS if exp in ("E-07", "E-09") else [C.SEED]
        for sd in seeds:
            t0 = time.time()
            b, prep = fit_lgb(tr, ytr, va, yva, FS[fs], sd)
            pva, pte = b.predict(prep(va)), b.predict(prep(te))
            record(exp, "LightGBM", fs, sd, pva, pte, time.time() - t0,
                   extra=dict(best_iter=b.best_iteration))
            if sd == C.SEED:
                keep_preds[exp] = pte
                importances[exp] = pd.Series(b.feature_importance("gain"), index=FS[fs])
                if exp == "E-09":
                    b.save_model(str(C.RESULTS / "lgb_H2.txt"))

    res = pd.DataFrame(rows)
    res.to_csv(C.RESULTS / "experiments.csv", index=False)
    preds = te[["flight_id", "month", "dep_hour", "carrier", "origin", "dest", "dep_delay", "delayed"]].copy()
    for k, v in keep_preds.items():
        preds[f"p_{k}"] = v
    preds.to_parquet(C.RESULTS / "test_predictions.parquet", index=False)
    thr = res[res.seed.isin([0, C.SEED])].set_index("exp_id")["val_threshold"].to_dict()
    json.dump(thr, open(C.RESULTS / "thresholds.json", "w"), indent=2)
    pd.DataFrame(importances).to_csv(C.RESULTS / "lgb_gain_importance.csv")
    print(f"[train] wrote {len(res)} rows to results/experiments.csv")


if __name__ == "__main__":
    run()
