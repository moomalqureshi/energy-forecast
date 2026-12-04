"""Day-ahead forecast logic for the inference service, independent of HTTP.

Rules (see the forecast-inference-api spec):
  - the issue time must be 10:00 Europe/London on the day before the target date;
  - demand history may not include the target day or the day before it (cut-off);
  - every target half-hour needs a forecast weather value;
  - every target clock time needs demand two days and seven days earlier.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from energy_forecast.config import MODELS, TZ, load_config
from energy_forecast.data.prepare import build_calendar
from energy_forecast.features.build import build_features
from energy_forecast.models.store import config_hash

ISSUE_CLOCK = "10:00"


class ValidationProblem(Exception):
    """A request breaks a rule. The message says which rule and where."""


class ModelVersionError(RuntimeError):
    """The configured model version is missing or does not match the current configuration."""


@dataclass
class LoadedModel:
    version: str
    model: Any
    features: list[str]
    config_hash: str
    loaded_at: str
    metadata: dict = field(default_factory=dict)


def configured_version() -> str:
    return os.environ.get("ENERGY_FORECAST_MODEL_VERSION") or load_config()["serving"]["model_version"]


def load_model(version: str | None = None, models_dir: Path = MODELS) -> LoadedModel:
    version = version or configured_version()
    target = models_dir / version
    if not (target / "model.joblib").exists() or not (target / "metadata.json").exists():
        raise ModelVersionError(f"model version '{version}' not found under {models_dir}")
    meta = json.loads((target / "metadata.json").read_text())
    if meta["config_hash"] != config_hash():
        raise ModelVersionError(
            f"model version '{version}' was trained with a different configuration than the current one"
        )
    model = joblib.load(target / "model.joblib")
    return LoadedModel(
        version=version,
        model=model,
        features=meta["features"],
        config_hash=meta["config_hash"],
        loaded_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        metadata=meta,
    )


def expected_issue_time(target: date) -> pd.Timestamp:
    day_before = target - timedelta(days=1)
    return pd.Timestamp(f"{day_before.isoformat()} {ISSUE_CLOCK}").tz_localize(TZ)


def forecast_day(
    loaded: LoadedModel,
    target: date,
    issue_time: datetime,
    history: list[tuple[datetime, float]],
    weather: list[tuple[datetime, float, float]],
) -> list[dict]:
    """Return one forecast per half-hour of the target local day, or raise ValidationProblem."""
    issue = pd.Timestamp(issue_time)
    if issue.tzinfo is None:
        raise ValidationProblem("issue_time must include timezone information")
    expected = expected_issue_time(target)
    if issue.tz_convert(TZ) != expected:
        raise ValidationProblem(
            f"issue_time must be {expected.isoformat()} (10:00 Europe/London on the day before target_date)"
        )

    # Demand history: no negatives, nothing on the target day or the day before it.
    hist = pd.DataFrame(history, columns=["ts", "demand_mw"])
    for ts, value in zip(hist["ts"], hist["demand_mw"], strict=True):
        if value < 0:
            raise ValidationProblem(f"negative demand {value} at {ts.isoformat()}")
    hist["ts"] = pd.to_datetime(hist["ts"], utc=True)
    hist_local_dates = hist["ts"].dt.tz_convert(TZ).dt.date
    cutoff = target - timedelta(days=1)
    late = hist.loc[hist_local_dates >= cutoff, "ts"]
    if len(late):
        raise ValidationProblem(
            f"demand history must end before {cutoff.isoformat()} 00:00 local; found {late.iloc[0].isoformat()}"
        )

    # Target half-hours: every UTC half-hour whose local date is the target date.
    start_utc = pd.Timestamp(f"{target.isoformat()} 00:00").tz_localize(TZ).tz_convert("UTC")
    end_utc = (
        pd.Timestamp(f"{(target + timedelta(days=1)).isoformat()} 00:00").tz_localize(TZ).tz_convert("UTC")
    )
    target_ts = pd.date_range(start_utc, end_utc, freq="30min", inclusive="left", tz="UTC")

    wx = pd.DataFrame(weather, columns=["ts", "temp_c", "wind_kmh"])
    wx["ts"] = pd.to_datetime(wx["ts"], utc=True).dt.floor("h")
    wx = wx.drop_duplicates("ts").set_index("ts")
    missing = [ts for ts in target_ts if ts.floor("h") not in wx.index]
    if missing:
        raise ValidationProblem(f"forecast weather missing for {missing[0].isoformat()}")

    # Lag coverage: the same clock time two and seven days before the target must be present.
    hist_keys = set(zip(hist_local_dates, hist["ts"].dt.tz_convert(TZ).dt.strftime("%H:%M"), strict=True))
    target_clocks = target_ts.tz_convert(TZ).strftime("%H:%M")
    for clock in sorted(set(target_clocks)):
        for days_back in (2, 7):
            need = (target - timedelta(days=days_back), clock)
            if need not in hist_keys:
                raise ValidationProblem(
                    f"demand history missing for {need[0].isoformat()} at {clock} local (needed for the forecast)"
                )

    target_rows = pd.DataFrame(
        {
            "ts": target_ts,
            "demand_mw": float("nan"),
            "temp_fc_c": [wx.at[ts.floor("h"), "temp_c"] for ts in target_ts],
            "temp_obs_c": float("nan"),
            "wind_fc_kmh": [wx.at[ts.floor("h"), "wind_kmh"] for ts in target_ts],
            "wind_obs_kmh": float("nan"),
            "sbp": float("nan"),
            "ssp": float("nan"),
            "apx_price": float("nan"),
            "net_imbalance_mwh": float("nan"),
        }
    )
    hist_rows = pd.DataFrame(
        {
            "ts": hist["ts"],
            "demand_mw": hist["demand_mw"],
            "temp_fc_c": float("nan"),
            "temp_obs_c": float("nan"),
            "wind_fc_kmh": float("nan"),
            "wind_obs_kmh": float("nan"),
            "sbp": float("nan"),
            "ssp": float("nan"),
            "apx_price": float("nan"),
            "net_imbalance_mwh": float("nan"),
        }
    )
    df = build_calendar(pd.concat([hist_rows, target_rows], ignore_index=True))
    feats = build_features(df, "forecast")
    rows = feats[feats["ts"].isin(target_ts)].sort_values("ts")
    preds = loaded.model.predict(rows[loaded.features])
    return [
        {
            "ts": ts.isoformat(),
            "clock": clock,
            "forecast_mw": round(float(p), 1),
        }
        for ts, clock, p in zip(rows["ts"], rows["clock"], preds, strict=True)
    ]
