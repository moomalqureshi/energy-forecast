"""Config loader reads every key the pipeline depends on."""

from energy_forecast.config import CITIES, CONFIG_PATH, HYPERPARAMETERS, load_config

REQUIRED = {
    "forecast": [
        "issue_time_local",
        "issue_day_offset",
        "periods_per_day",
        "demand_history_min_lag_days",
        "mean_window_days",
    ],
    "weather": ["source", "cities"],
    "calendar": ["timezone", "holiday_calendar"],
    "study": ["download_start", "download_end", "test_start", "test_end"],
    "model": ["name", "hyperparameters"],
    "monitoring": [
        "rolling_error_window_days",
        "error_ratio_warning",
        "drift_window_days",
        "drift_threshold_sd",
        "missing_actuals_info_days",
    ],
}


def test_config_file_exists():
    assert CONFIG_PATH.exists()


def test_every_required_key_is_present():
    cfg = load_config()
    for section, keys in REQUIRED.items():
        assert section in cfg, section
        for key in keys:
            assert key in cfg[section], f"{section}.{key}"


def test_city_weights_sum_to_one():
    assert abs(sum(w for _, _, w in CITIES.values()) - 1.0) < 1e-12
    assert set(CITIES) == {"london", "birmingham", "manchester", "glasgow"}


def test_hyperparameters_come_from_config():
    assert HYPERPARAMETERS == load_config()["model"]["hyperparameters"]
