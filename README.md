# Horizon-Aware Flight Departure Delay Prediction

BIL539 Artificial Intelligence – Term Project (Bedirhan Gökce, 2026–2027 Fall)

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
python run_all.py            # ~8 min on a 2-core laptop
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
