"""Central configuration for the flight-delay project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# nycflights23: BTS On-Time Performance records for all 2023 departures from
# JFK / LGA / EWR, plus hourly ASOS weather and FAA aircraft registry (CC0).
RAW_BASE_URL = "https://raw.githubusercontent.com/moderndive/nycflights23/main/data/"
RAW_TABLES = ["flights", "weather", "planes", "airports", "airlines"]

DELAY_THRESHOLD_MIN = 15          # label: departure delay >= 15 min (BTS definition)

# Chronological split (no shuffling) -> test flights are always later than train.
TRAIN_MONTHS = list(range(1, 9))  # Jan-Aug 2023
VAL_MONTHS = [9, 10]              # Sep-Oct 2023 (model selection, threshold tuning)
TEST_MONTHS = [11, 12]            # Nov-Dec 2023 (held out, reported once)

# Prediction horizons: how long before scheduled departure the prediction is made.
#   D1 = strategic (day before): schedule, calendar, history, aircraft plan only
#   H2 = tactical (2 hours before): + observed weather and live airport/aircraft state
HORIZON_H2_MIN = 120
REALTIME_WINDOW_MIN = 60          # look-back window for live airport state
BACKLOG_WINDOW_MIN = 180          # window for "scheduled but not yet departed" count

SEED = 42
SEEDS = [42, 43, 44]
