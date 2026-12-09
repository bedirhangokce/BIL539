"""One-command reproduction:  python run_all.py   (~8 min on a 2-core laptop)

Steps: download data -> clean -> features -> EDA -> train/evaluate -> analysis.
Use --skip-train to only rebuild data, features and figures.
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
    print(f"[run_all] finished in {time.time() - t0:.0f}s")
