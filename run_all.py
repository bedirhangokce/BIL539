"""One-command reproduction:  python run_all.py

Report 1 pipeline (~8 min on a 2-core laptop):
    download data -> clean -> features -> EDA -> baselines/LightGBM v0 -> analysis
Report 2 experiments (~35 min more; Optuna search is ~15 min of it):
    overnight + multi-horizon features -> group ablation -> horizon curve -> Optuna tuning (model v1)
    -> severity + quantile heads -> rolling-origin drift -> decision costs + SHAP -> fairness -> MLP -> compute
Flags: --skip-train (data, features, EDA only)   --skip-pr2 (Report 1 only)
Set N_TRIALS=10 to shorten the Optuna search.
"""
import sys
import time

from src import analysis, data, eda, features, train

if __name__ == "__main__":
    t0 = time.time()
    data.main()
    features.build_all()
    eda.main()
    if "--skip-train" not in sys.argv:
        train.run()
        analysis.main()
        if "--skip-pr2" not in sys.argv:
            from src import figures_pr2, pr2
            pr2.OUT.mkdir(parents=True, exist_ok=True)
            for s in pr2.STAGES:
                print(f"===== stage {s}")
                getattr(pr2, f"stage_{s}")()
            for name in ["system", "horizon_drift", "shap_fair"]:
                getattr(figures_pr2, f"fig_{name}")()
    print(f"[run_all] finished in {time.time() - t0:.0f}s")
