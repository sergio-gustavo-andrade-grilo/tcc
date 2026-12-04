"""Thin client for the Prometheus HTTP API.

It only knows how to ask Prometheus questions and return clean Python values.
It knows nothing about Kubernetes, Slurm or the agent.
"""
import math
import os

import httpx
from dotenv import load_dotenv

load_dotenv()

DEFAULT_URL = "http://localhost:9090"
_eval_time: float | None = None


def set_eval_time(ts: float | None) -> None:
    """Freeze (or unfreeze when None) the Prometheus evaluation timestamp for instant queries."""
    global _eval_time
    _eval_time = ts


def get_eval_time() -> float | None:
    """Return the currently frozen evaluation timestamp, or None."""
    return _eval_time


class PrometheusError(Exception):
    """Prometheus is unreachable, or rejected the query."""


def _base_url() -> str:
    return os.environ.get("PROMETHEUS_URL", DEFAULT_URL).rstrip("/")


def _parse_float(raw: object) -> float | None:
    """Parse a Prometheus sample scalar into a finite float, or None for NaN/Inf/invalid."""
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _request(path: str, params: dict, client: httpx.Client) -> list[dict]:
    try:
        response = client.get(f"{_base_url()}{path}", params=params)
    except httpx.HTTPError as error:
        raise PrometheusError(f"cannot reach Prometheus at {_base_url()}: {error}") from error

    try:
        body = response.json()
    except ValueError:
        raise PrometheusError(f"unexpected response (HTTP {response.status_code})") from None

    if not isinstance(body, dict):
        raise PrometheusError(f"unexpected response payload (HTTP {response.status_code})")

    # A bad query comes back as HTTP 400 (or 200) with {"status": "error", "error": "..."}
    if body.get("status") != "success":
        err = body.get("error") or body.get("errorType") or f"HTTP {response.status_code}"
        raise PrometheusError(err)

    if response.status_code >= 400:
        raise PrometheusError(f"HTTP {response.status_code}")

    data = body.get("data")
    if not isinstance(data, dict) or "result" not in data:
        raise PrometheusError("unexpected Prometheus response: missing data.result")

    result = data.get("result")
    return result if isinstance(result, list) else []


def _get(path: str, params: dict, http: httpx.Client | None = None) -> list[dict]:
    if http is not None:
        return _request(path, params, http)
    with httpx.Client(timeout=10) as client:
        return _request(path, params, client)


def query(promql: str, http: httpx.Client | None = None) -> list[dict]:
    """Instant query. Returns [{"labels": {...}, "value": float}, ...]."""
    params: dict[str, str | float] = {"query": promql}
    if _eval_time is not None:
        params["time"] = _eval_time
    result = _get("/api/v1/query", params, http)
    series: list[dict] = []
    for item in result:
        raw_value = item.get("value")
        if not isinstance(raw_value, (list, tuple)) or len(raw_value) < 2:
            continue
        value = _parse_float(raw_value[1])
        if value is None:
            continue
        series.append({"labels": item.get("metric") or {}, "value": value})
    return series


def query_range(promql: str, start: float, end: float, step: float,
                http: httpx.Client | None = None) -> list[dict]:
    """Range query. Returns [{"labels": {...}, "values": [(timestamp, float), ...]}, ...]."""
    result = _get(
        "/api/v1/query_range",
        {"query": promql, "start": start, "end": end, "step": step},
        http,
    )
    series: list[dict] = []
    for item in result:
        points: list[tuple[float, float]] = []
        for pair in item.get("values") or []:
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                continue
            ts = _parse_float(pair[0])
            val = _parse_float(pair[1])
            if ts is not None and val is not None:
                points.append((ts, val))
        if points:
            series.append({"labels": item.get("metric") or {}, "values": points})
    return series