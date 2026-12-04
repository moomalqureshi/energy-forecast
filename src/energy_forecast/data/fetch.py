"""Download real public data for UK short-term demand forecasting.

Sources (no credentials required):
  - Elexon BMRS INDO: initial national demand outturn, half-hourly (MW).
  - Elexon BMRS MID (APXMIDP): APX day-ahead wholesale price, half-hourly (GBP/MWh).
  - Open-Meteo Historical Forecast API: the weather forecasts that were actually
    issued at the time (not reanalysis), so backtests only use what was known.

Raw responses are cached under analysis/data/raw/ so re-runs do not hit the APIs.
"""

from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from energy_forecast.config import (
    ARCHIVE,
    BMRS,
    CITIES,
    ELEXON,
    OPEN_METEO,
    RAW,
)
from energy_forecast.config import (
    DOWNLOAD_END as END,
)
from energy_forecast.config import (
    DOWNLOAD_START as START,
)


def _weeks(start: date, end: date):
    cur = start
    while cur <= end:
        nxt = min(cur + timedelta(days=7), end + timedelta(days=1))
        yield cur, nxt
        cur = nxt


class FetchError(RuntimeError):
    """A download failed after all retries. The message names the source and chunk."""


def _get(url: str, params: dict | None = None, tries: int = 4, context: str = "") -> dict | list:
    last: Exception | None = None
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=120)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as exc:
            last = exc
            if attempt < tries - 1:
                time.sleep(2 * (attempt + 1))
    raise FetchError(f"{context or url} failed after {tries} attempts: {last}") from last


def fetch_indo(start: date = START, end: date = END) -> pd.DataFrame:
    cache = RAW / "indo.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    rows = []
    for a, b in _weeks(start, end):
        payload = _get(
            f"{ELEXON}/INDO",
            {
                "publishDateTimeFrom": f"{a}T00:00Z",
                "publishDateTimeTo": f"{b}T00:00Z",
            },
            context=f"INDO chunk {a}..{b}",
        )
        rows.extend(payload["data"])
    df = pd.DataFrame(rows)
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def fetch_mid(start: date = START, end: date = END) -> pd.DataFrame:
    cache = RAW / "mid_apx.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    rows = []
    for a, b in _weeks(start, end):
        payload = _get(
            f"{ELEXON}/MID/stream",
            {"from": f"{a}T00:00Z", "to": f"{b}T00:00Z"},
            context=f"MID chunk {a}..{b}",
        )
        rows.extend(r for r in payload if r.get("dataProvider") == "APXMIDP")
    df = pd.DataFrame(rows)
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def _system_prices_for_day(day: date) -> list[dict]:
    payload = _get(
        f"{BMRS}/balancing/settlement/system-prices/{day.isoformat()}",
        context=f"system prices {day.isoformat()}",
    )
    return payload.get("data", [])


def fetch_system_prices(start: date = START, end: date = END) -> pd.DataFrame:
    """Elexon system buy/sell prices and net imbalance volume per settlement period."""
    from concurrent.futures import ThreadPoolExecutor

    cache = RAW / "system_prices.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for day_rows in pool.map(_system_prices_for_day, days):
            rows.extend(day_rows)
    keep = [
        "settlementDate",
        "settlementPeriod",
        "startTime",
        "systemSellPrice",
        "systemBuyPrice",
        "netImbalanceVolume",
    ]
    df = pd.DataFrame(rows)[keep]
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def fetch_weather(start: date = START, end: date = END) -> pd.DataFrame:
    """Weather forecasts (what a forecaster would actually have had)."""
    return _fetch_city_weather(OPEN_METEO, RAW / "weather_cities.parquet", start, end)


def fetch_weather_observed(start: date = START, end: date = END) -> pd.DataFrame:
    """Observed (ERA5 reanalysis) weather. Used only as an upper bound: a perfect forecast."""
    return _fetch_city_weather(ARCHIVE, RAW / "weather_observed.parquet", start, end)


def _fetch_city_weather(url: str, cache: Path, start: date, end: date) -> pd.DataFrame:
    if cache.exists():
        return pd.read_parquet(cache)
    frames = []
    for name, (lat, lon, w) in CITIES.items():
        payload = _get(
            url,
            {
                "latitude": lat,
                "longitude": lon,
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
                "hourly": "temperature_2m,wind_speed_10m",
                "timezone": "UTC",
            },
            context=f"weather {name} from {url}",
        )
        h = payload["hourly"]
        f = pd.DataFrame(
            {
                "time": pd.to_datetime(h["time"], utc=True),
                "temp_c": h["temperature_2m"],
                "wind_kmh": h["wind_speed_10m"],
                "city": name,
                "weight": w,
            }
        )
        frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def main() -> None:
    print("INDO demand ...")
    indo = fetch_indo()
    print(f"  rows={len(indo)}")
    print("MID APX price ...")
    mid = fetch_mid()
    print(f"  rows={len(mid)}")
    print("Open-Meteo forecasts ...")
    wx = fetch_weather()
    print(f"  rows={len(wx)}")
    print("Elexon system prices ...")
    sp = fetch_system_prices()
    print(f"  rows={len(sp)}")
    print("Open-Meteo observed (ERA5) ...")
    wo = fetch_weather_observed()
    print(f"  rows={len(wo)}")
    meta = {
        "start": START.isoformat(),
        "end": END.isoformat(),
        "indo_rows": int(len(indo)),
        "mid_rows": int(len(mid)),
        "weather_rows": int(len(wx)),
        "system_price_rows": int(len(sp)),
    }
    (RAW / "fetch_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
