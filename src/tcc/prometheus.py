"""Thin client for the Prometheus HTTP API.

It only knows how to ask Prometheus questions and return clean Python values.
It knows nothing about Kubernetes, Slurm or the agent.
"""
import os

import httpx
from dotenv import load_dotenv

load_dotenv()

DEFAULT_URL = "http://localhost:9090"


class PrometheusError(Exception):
    """Prometheus is unreachable, or rejected the query."""


def _base_url() -> str:
    return os.environ.get("PROMETHEUS_URL", DEFAULT_URL).rstrip("/")


def _get(path: str, params: dict, http: httpx.Client | None = None) -> list[dict]:
    client = http or httpx.Client(timeout=10)
    try:
        response = client.get(f"{_base_url()}{path}", params=params)
    except httpx.HTTPError as error:
        raise PrometheusError(f"cannot reach Prometheus at {_base_url()}: {error}") from error

    try:
        body = response.json()
    except ValueError:
        raise PrometheusError(f"unexpected response (HTTP {response.status_code})") from None

    # A bad query comes back as HTTP 400 with {"status": "error", "error": "..."}
    if body.get("status") != "success":
        raise PrometheusError(body.get("error", f"HTTP {response.status_code}"))
    return body["data"]["result"]


def query(promql: str, http: httpx.Client | None = None) -> list[dict]:
    """Instant query. Returns [{"labels": {...}, "value": float}, ...]."""
    result = _get("/api/v1/query", {"query": promql}, http)
    return [
        {"labels": item["metric"], "value": float(item["value"][1])}
        for item in result
    ]


def query_range(promql: str, start: float, end: float, step: float,
                http: httpx.Client | None = None) -> list[dict]:
    """Range query. Returns [{"labels": {...}, "values": [(timestamp, float), ...]}, ...]."""
    result = _get(
        "/api/v1/query_range",
        {"query": promql, "start": start, "end": end, "step": step},
        http,
    )
    return [
        {
            "labels": item["metric"],
            "values": [(float(ts), float(v)) for ts, v in item["values"]],
        }
        for item in result
    ]