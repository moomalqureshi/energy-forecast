"""HTTP inference service for day-ahead half-hourly demand forecasts.

Endpoints:
  GET  /health    status, model version, configuration hash, load time
  POST /forecast  48 half-hourly forecasts for one local target date

The model version is loaded once at import (startup). A missing version stops the process
with a non-zero exit code, rather than falling back to another version.
Access logs record method, path, status, latency and model version. They never record
demand or weather values.
"""

from __future__ import annotations

import logging
import time
from datetime import date, datetime

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from energy_forecast.serving.service import (
    LoadedModel,
    ValidationProblem,
    forecast_day,
    load_model,
)

access_log = logging.getLogger("energy_forecast.access")


class HistoryPoint(BaseModel):
    ts: datetime
    demand_mw: float

    @field_validator("ts")
    @classmethod
    def _tz(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("timezone information is required")
        return v


class WeatherPoint(BaseModel):
    ts: datetime
    temp_c: float = Field(ge=-30, le=45)
    wind_kmh: float = Field(ge=0, le=250)

    @field_validator("ts")
    @classmethod
    def _tz(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("timezone information is required")
        return v


class ForecastRequest(BaseModel):
    target_date: date
    issue_time: datetime
    demand_history: list[HistoryPoint]
    weather_forecast: list[WeatherPoint]

    @field_validator("issue_time")
    @classmethod
    def _tz(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("timezone information is required")
        return v


def create_app(loaded: LoadedModel | None = None) -> FastAPI:
    state = {"model": loaded if loaded is not None else load_model()}
    if not access_log.handlers:  # make access logs visible when run under uvicorn
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        access_log.addHandler(handler)
        access_log.setLevel(logging.INFO)
        access_log.propagate = False
    app = FastAPI(title="energy-forecast", version="0.1.0")

    @app.exception_handler(ValidationProblem)
    async def _validation(request: Request, exc: ValidationProblem):  # noqa: ARG001
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.middleware("http")
    async def _access_log(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        ms = (time.perf_counter() - t0) * 1000.0
        access_log.info(
            "method=%s path=%s status=%s latency_ms=%.1f model_version=%s",
            request.method,
            request.url.path,
            response.status_code,
            ms,
            state["model"].version,
        )
        return response

    @app.get("/health")
    def health():
        m = state["model"]
        return {
            "status": "ok",
            "model_version": m.version,
            "config_hash": m.config_hash,
            "loaded_at": m.loaded_at,
        }

    @app.post("/forecast")
    def forecast(req: ForecastRequest):
        m = state["model"]
        rows = forecast_day(
            m,
            req.target_date,
            req.issue_time,
            [(p.ts, p.demand_mw) for p in req.demand_history],
            [(p.ts, p.temp_c, p.wind_kmh) for p in req.weather_forecast],
        )
        return {
            "model_version": m.version,
            "target_date": req.target_date.isoformat(),
            "issue_time": req.issue_time.isoformat(),
            "forecasts": rows,
        }

    return app


app = create_app()
