# Horizon-Aware Flight Departure Delay Prediction

BIL539 Artificial Intelligence – Term Project (Bedirhan Gökce, 2026–2027 Fall) · https://github.com/bedirhangokce/BIL539

Predicts whether a flight departs **≥ 15 min late**, at two prediction horizons:

| Horizon | When | Information allowed |
|---|---|---|
| **D-1** | evening before departure | timetable, calendar, past delay rates, planned congestion, aircraft plan |
| **H-2** | 2 h before scheduled departure | D-1 + observed weather + live airport state + previous-leg delay of the same aircraft |

Data: [nycflights23](https://github.com/moderndive/nycflights23) (CC0) – BTS On-Time Performance
records for all 435,352 departures from JFK/LGA/EWR in 2023, hourly ASOS weather, and the FAA aircraft
registry. Downloaded automatically.

## Quick start (one command)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py            # Report 1 (~8 min) + Report 2 experiments (~35 min)
# python run_all.py --skip-pr2     # Report 1 only
# N_TRIALS=10 python run_all.py   # shorter Optuna search
```

or with conda: `conda env create -f environment.yml && conda activate flight-delay && python run_all.py`

`python run_all.py --skip-train` rebuilds data, features and the EDA figure only.

## Repository layout

```
flight-delay-prediction/
├── run_all.py              # one-command pipeline
├── requirements.txt / environment.yml
├── src/
│   ├── config.py           # paths, split months, horizons, seeds
│   ├── data.py             # download + clean -> data/processed/flights_clean.parquet
│   ├── features.py         # leakage-aware features, tagged by horizon
│   ├── eda.py              # summary stats + figures/fig1_eda.png
│   ├── train.py            # baselines + LightGBM experiments -> results/experiments.csv
│   ├── analysis.py         # error analysis, slices, figures 2-3
│   ├── features_v2.py      # Report 2: overnight carry-over, live state v2, any horizon h
│   ├── pr2.py              # Report 2 experiments (stages: python -m src.pr2 <stage>)
│   ├── figures_pr2.py      # Report 2 figures
│   └── plotstyle.py
├── results/                # experiment tables, slices, thresholds, saved model
├── figures/                # report figures
└── data/                   # created at run time (git-ignored)
```

## Experimental protocol

* Chronological split: train Jan–Aug, validation Sep–Oct, test Nov–Dec 2023.
* Decision threshold of every model = argmax F1 on validation, applied unchanged to test.
* LightGBM uses validation only for early stopping. Random forest and LightGBM main runs use seeds 42, 43, 44.
* Metrics for the *delayed* class: F1, precision, recall, ROC-AUC, PR-AUC, Brier; ECE in the error analysis.

## Current results (test, Nov–Dec 2023)

| Exp | Model | Features | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| E-00b | always "delayed" | – | 0.258 | 0.148 | 0.500 |
| E-01 | Logistic regression | schedule | 0.339 | 0.254 | 0.668 |
| E-04 | Random forest | schedule + history | 0.341 | 0.292 | 0.677 |
| E-07 | LightGBM | D-1 (27) | 0.351 | 0.304 | 0.689 |
| E-09 | LightGBM | H-2 (46) | **0.383** | **0.385** | **0.731** |

Full table: `results/experiments.csv` (per seed) and `results/experiments_summary.csv`.

## Leakage rules

* History rates use flights from **previous days only** (expanding window, smoothed).
* Live features at H-2 only count flights whose **actual departure ≤ t_pred** (t_pred = scheduled − 2 h).
* "Weather oracle" features (actual weather at departure hour) are used **only** in ablation E-08 as a
  perfect-forecast upper bound and never in the main models.

## Report 2 (M3): main model v1 and experiments

`python -m src.pr2` runs all stages; a single stage is e.g. `python -m src.pr2 horizon`. Results go to `results/pr2/`.

| Stage | Question | Key result (test, Nov–Dec 2023) |
|---|---|---|
| groups | Do overnight + live-v2 features help? | PR-AUC 0.383 → 0.396; morning recall 0.071 → 0.091 |
| horizon | How early can we predict? | PR-AUC 0.302 (D-1) → 0.355 (6 h) → 0.396 (2 h) → 0.413 (30 min) |
| tune | Optuna (30 trials) → **model v1** | F1 0.398 ± 0.001, PR-AUC 0.397 ± 0.001, ROC-AUC 0.740 |
| severity | How late? | macro-F1 0.469 (LogReg 0.347); P50 MAE 12.3 min; P90 coverage 90.4% |
| drift | Monthly retraining | Nov F1 0.350 → 0.365, Dec 0.429 → 0.441; F1 vs delay rate r = 0.98 |
| decision | Cost-optimal alerts | −31% expected cost at C_FN/C_FP = 5 vs best trivial policy |
| fairness | Carrier/airport gaps | recall 0.17–0.72 across carriers; per-carrier thresholds: gap 0.55 → 0.17, F1 0.397 → 0.361 |
| mlp | Neural comparison | MLP PR-AUC 0.356 (< LightGBM) |
| compute | Cost | v1: 895 trees, 76k parameters, 4.3 MB, 27 s training, 54 ms / 1,000 flights, CPU only |

Example per-flight output (B6 604 JFK→JAX, 31 Dec 2023 17:50, predicted 2 h before):

```json
{"p_delay": 0.37, "alert": true, "p50_min": 6, "p90_min": 59,
 "top_reasons": ["carrier backlog = 3", "carrier 3-h mean delay = 13.9 min", "carrier = B6"]}
```
