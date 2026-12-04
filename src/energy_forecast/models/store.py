"""Persist the main day-ahead demand model as a versioned, write-once artifact.

Version ID = first 8 hex characters of the SHA-256 of the model configuration
(hyperparameters, feature list, weather source) + "-" + the last training day.
An existing version directory is never overwritten: if it already exists, its
metadata is checked against the current configuration and the existing files are reused.

Output: analysis/models/<version>/model.joblib and metadata.json
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import joblib
import pandas as pd

from energy_forecast.config import MODELS, PROCESSED
from energy_forecast.features.build import CALENDAR, DEMAND_HISTORY, WEATHER, build_features
from energy_forecast.models.gbm import HYPERPARAMETERS, make_model

WEATHER_SOURCE = "forecast"
FEATURES = CALENDAR + DEMAND_HISTORY + WEATHER


def config_hash() -> str:
    cfg = {
        "features": FEATURES,
        "weather_source": WEATHER_SOURCE,
        "hyperparameters": HYPERPARAMETERS,
    }
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def train_and_store(df: pd.DataFrame | None = None, models_dir: Path = MODELS) -> dict:
    """Train on all available data and store the artifact. Returns metadata with the version."""
    if df is None:
        df = pd.read_parquet(PROCESSED / "half_hourly.parquet")
    feats = build_features(df, WEATHER_SOURCE)
    labelled = feats[feats["demand_mw"].notna()]
    train_end = str(labelled["local_date"].max())
    version = f"{config_hash()[:8]}-{train_end}"
    target = models_dir / version

    if target.exists():
        meta = json.loads((target / "metadata.json").read_text())
        if meta["config_hash"] != config_hash() or meta["train_end"] != train_end:
            raise RuntimeError(f"{target} exists but its metadata does not match the current configuration")
        return {**meta, "status": "reused_existing"}

    model = make_model()
    model.fit(labelled[FEATURES], labelled["demand_mw"])

    meta = {
        "version": version,
        "config_hash": config_hash(),
        "train_end": train_end,
        "train_rows": int(len(labelled)),
        "features": FEATURES,
        "weather_source": WEATHER_SOURCE,
        "hyperparameters": HYPERPARAMETERS,
    }
    # Write to a temporary directory, then rename, so a partial write never looks complete.
    models_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=models_dir, prefix=".tmp-"))
    try:
        joblib.dump(model, tmp / "model.joblib")
        (tmp / "metadata.json").write_text(json.dumps(meta, indent=2))
        tmp.rename(target)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {**meta, "status": "created"}
