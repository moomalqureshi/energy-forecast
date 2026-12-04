"""Paths, study period and configuration shared by every stage of the pipeline.

Model, weather, calendar and monitoring settings are read from configs/default.yaml via
load_config(). Paths and the bulk download window are fixed in code.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
ANALYSIS = REPO_ROOT / "analysis"
RAW = ANALYSIS / "data" / "raw"
PROCESSED = ANALYSIS / "data" / "processed"
RESULTS = ANALYSIS / "results"
METRICS_JSON_PATH = RESULTS / "metrics.json"
FIGURES = RESULTS / "figures"
MODELS = ANALYSIS / "models"

WINDOW_START = pd.Timestamp("2023-01-01", tz="UTC")
WINDOW_END = pd.Timestamp("2026-01-01", tz="UTC")  # exclusive

BMRS = "https://data.elexon.co.uk/bmrs/api/v1"
ELEXON = f"{BMRS}/datasets"
OPEN_METEO = "https://historical-forecast-api.open-meteo.com/v1/forecast"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"

HALF_HOUR_MWH = 0.5

# Candidate names used in every results file. The main candidate and the baseline are fixed.
CANDIDATES = {
    "naive7": "Seasonal naive (same time last week)",
    "mean7": "Mean of last 7 comparable days",
    "gbm_noweather": "GBM, no weather",
    "gbm_fc": "GBM + weather forecast (main)",
    "gbm_obs": "GBM + observed weather (upper bound)",
}
MAIN = "gbm_fc"
BASE = "naive7"


@lru_cache(maxsize=1)
def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _cfg():
    return load_config()


TZ = _cfg()["calendar"]["timezone"]
DOWNLOAD_START = date.fromisoformat(_cfg()["study"]["download_start"])
DOWNLOAD_END = date.fromisoformat(_cfg()["study"]["download_end"])
TEST_START = date.fromisoformat(_cfg()["study"]["test_start"])
TEST_END = date.fromisoformat(_cfg()["study"]["test_end"])
CITIES = {name: (c["lat"], c["lon"], c["weight"]) for name, c in _cfg()["weather"]["cities"].items()}
HYPERPARAMETERS = dict(_cfg()["model"]["hyperparameters"])
