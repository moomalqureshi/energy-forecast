"""Models: candidate variants, training, and write-once versioned artifacts."""

import json

import numpy as np
from tests.conftest import make_panel

from energy_forecast.backtest.run import variant_specs
from energy_forecast.features.build import CALENDAR, DEMAND_HISTORY, WEATHER, build_features
from energy_forecast.models.gbm import make_model
from energy_forecast.models.store import config_hash, train_and_store


def test_three_weather_variants_are_defined_as_specified():
    specs = variant_specs()
    assert set(specs) == {"gbm_fc", "gbm_noweather", "gbm_obs"}
    assert specs["gbm_fc"] == ("forecast", CALENDAR + DEMAND_HISTORY + WEATHER)
    assert specs["gbm_noweather"] == ("forecast", CALENDAR + DEMAND_HISTORY)
    assert specs["gbm_obs"] == ("observed", CALENDAR + DEMAND_HISTORY + WEATHER)


def test_gbm_trains_on_a_2023_style_fixture_with_finite_predictions():
    panel = make_panel(days=60)
    feats = build_features(panel, "forecast")
    labelled = feats[feats["demand_mw"].notna()]
    cols = CALENDAR + DEMAND_HISTORY + WEATHER
    model = make_model()
    model.fit(labelled[cols], labelled["demand_mw"])
    pred = model.predict(labelled[cols])
    assert np.all(np.isfinite(pred))


def test_identical_retrain_reuses_version_and_does_not_overwrite(tmp_path):
    panel = make_panel(days=30)
    first = train_and_store(panel, models_dir=tmp_path)
    assert first["status"] == "created"
    artifact = tmp_path / first["version"] / "model.joblib"
    mtime = artifact.stat().st_mtime_ns

    second = train_and_store(panel, models_dir=tmp_path)
    assert second["status"] == "reused_existing"
    assert second["version"] == first["version"]
    assert artifact.stat().st_mtime_ns == mtime
    assert len(list(tmp_path.iterdir())) == 1


def test_later_training_end_date_creates_a_new_version(tmp_path):
    panel = make_panel(days=30)
    first = train_and_store(panel, models_dir=tmp_path)
    longer = make_panel(days=34)
    second = train_and_store(longer, models_dir=tmp_path)
    assert second["version"] != first["version"]
    assert second["train_end"] > first["train_end"]
    assert (tmp_path / first["version"] / "model.joblib").exists()  # previous version kept


def test_version_prefix_is_the_config_hash(tmp_path):
    meta = train_and_store(make_panel(days=30), models_dir=tmp_path)
    assert meta["version"].startswith(config_hash()[:8])
    stored = json.loads((tmp_path / meta["version"] / "metadata.json").read_text())
    assert stored["config_hash"] == config_hash()
