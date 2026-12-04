"""Data pipeline rules: duplicates, DST alignment, plausibility and the accounting identity."""

import json

import pandas as pd
import pytest
from tests.conftest import needs_results

from energy_forecast.config import RESULTS
from energy_forecast.data.prepare import (
    ConflictingDuplicateError,
    apply_plausibility,
    build_calendar,
    drop_local_duplicates,
    resolve_demand,
)


def _raw(rows):
    return pd.DataFrame(rows, columns=["startTime", "demand"])


def test_identical_overlap_is_removed_and_counted():
    raw = _raw(
        [
            ("2024-01-01T00:00:00Z", 20000),
            ("2024-01-01T00:00:00Z", 20000),
            ("2024-01-01T00:30:00Z", 20100),
        ]
    )
    df, stats = resolve_demand(
        raw, pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC")
    )
    assert len(df) == 2
    assert stats["indo_identical_duplicates_removed"] == 1
    assert stats["indo_conflicting_duplicates"] == 0


def test_conflicting_overlap_fails_the_run():
    raw = _raw([("2024-01-01T00:00:00Z", 20000), ("2024-01-01T00:00:00Z", 20500)])
    with pytest.raises(ConflictingDuplicateError, match="2024-01-01"):
        resolve_demand(raw, pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC"))


def test_out_of_window_rows_are_removed_and_counted():
    raw = _raw([("2022-12-31T23:30:00Z", 20000), ("2024-01-01T00:00:00Z", 20100)])
    df, stats = resolve_demand(
        raw, pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC")
    )
    assert len(df) == 1
    assert stats["outside_window_removed"] == 1


def _utc_series(start, end):
    return pd.DataFrame({"ts": pd.date_range(start, end, freq="30min", tz="UTC")})


def test_autumn_transition_keeps_first_occurrence_and_counts_second():
    # 2025-10-26: BST ends at 02:00 BST (01:00 UTC). Local 01:00 and 01:30 happen twice.
    df = build_calendar(_utc_series("2025-10-25T23:00Z", "2025-10-26T03:00Z"))
    kept, removed = drop_local_duplicates(df)
    assert removed == 2
    day = kept[kept["local_date"] == pd.Timestamp("2025-10-26").date()]
    assert day["clock"].is_unique


def test_spring_transition_has_no_missing_clock_time_duplicates():
    # 2025-03-30: clocks jump from 01:00 GMT to 02:00 BST, so local 01:00 does not exist.
    df = build_calendar(_utc_series("2025-03-29T23:00Z", "2025-03-30T03:00Z"))
    kept, removed = drop_local_duplicates(df)
    assert removed == 0
    day = kept[kept["local_date"] == pd.Timestamp("2025-03-30").date()]
    assert "01:00" not in set(day["clock"])
    assert "02:00" in set(day["clock"])


def test_non_positive_demand_is_excluded_and_counted():
    df = pd.DataFrame(
        {
            "demand_mw": [20000.0, 0.0, -5.0, 21000.0],
            "temp_fc_c": [10.0, 5.0, 5.0, 50.0],
            "sbp": [-10.0, 60.0, 60.0, 60.0],
            "ssp": [-10.0, 60.0, 60.0, 60.0],
        }
    )
    out, stats = apply_plausibility(df)
    assert len(out) == 2  # the two non-positive rows are gone
    assert stats["demand_nonpositive_removed"] == 2
    assert stats["temp_out_of_range_flagged"] == 1  # 50 C is flagged on a kept row, not removed
    assert stats["negative_price_hours"] == 1  # -10 is kept as valid data


@needs_results
def test_accounting_identity_holds_on_committed_snapshot():
    quality = json.loads((RESULTS / "data_quality.json").read_text())
    removed = (
        quality["indo_identical_duplicates_removed"]
        + quality["outside_window_removed"]
        + quality["dst_duplicate_clock_rows_removed"]
        + quality["demand_nonpositive_removed"]
    )
    assert quality["indo_raw_rows"] - removed == quality["final_rows"]
    assert quality["accounting_identity_holds"] is True
    assert (
        quality["half_hours_absent_from_source"]
        == quality["expected_half_hours"] - quality["unique_in_window_half_hours"]
    )
