import httpx
import pytest

from tcc import prometheus as prom_mod
from tcc.prometheus import PrometheusError, get_eval_time, query, query_range, set_eval_time


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_query_converts_values_to_float():
    def handler(request):
        return httpx.Response(200, json={
            "status": "success",
            "data": {"result": [
                {"metric": {"job": "ksm"}, "value": [1700000000, "1"]},
            ]},
        })

    assert query("up", http=_client(handler)) == [
        {"labels": {"job": "ksm"}, "value": 1.0}
    ]


def test_query_handles_empty_result():
    def handler(request):
        return httpx.Response(200, json={"status": "success", "data": {"result": []}})

    assert query("up", http=_client(handler)) == []
    assert query_range("up", 0, 60, 15, http=_client(handler)) == []


def test_query_filters_nan_and_inf():
    def handler(request):
        return httpx.Response(200, json={
            "status": "success",
            "data": {"result": [
                {"metric": {"node": "n1"}, "value": [1700000000, "NaN"]},
                {"metric": {"node": "n2"}, "value": [1700000000, "+Inf"]},
                {"metric": {"node": "n3"}, "value": [1700000000, "-Inf"]},
                {"metric": {"node": "n4"}, "value": [1700000000, "0.75"]},
            ]},
        })

    assert query("ratio", http=_client(handler)) == [
        {"labels": {"node": "n4"}, "value": 0.75}
    ]


def test_query_range_filters_non_finite_points():
    def handler(request):
        return httpx.Response(200, json={
            "status": "success",
            "data": {"result": [
                {"metric": {"node": "n1"}, "values": [[10, "NaN"], [20, "Inf"]]},
                {"metric": {"node": "n2"}, "values": [[10, "NaN"], [20, "2.5"]]},
            ]},
        })

    assert query_range("metric", 0, 30, 10, http=_client(handler)) == [
        {"labels": {"node": "n2"}, "values": [(20.0, 2.5)]}
    ]


def test_bad_query_raises_with_prometheus_message():
    def handler(request):
        return httpx.Response(400, json={"status": "error", "error": "parse error"})

    with pytest.raises(PrometheusError, match="parse error"):
        query("sum(", http=_client(handler))


def test_status_error_on_http_200_raises():
    def handler(request):
        return httpx.Response(200, json={"status": "error", "error": "execution timeout"})

    with pytest.raises(PrometheusError, match="execution timeout"):
        query("up", http=_client(handler))


def test_malformed_payload_raises():
    def handler(request):
        return httpx.Response(200, json={"status": "success", "data": {}})

    with pytest.raises(PrometheusError, match="missing data.result"):
        query("up", http=_client(handler))


def test_unreachable_raises():
    def handler(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(PrometheusError, match="cannot reach"):
        query("up", http=_client(handler))


def test_set_eval_time_freezes_and_unfreezes_query_time():
    seen_params = []

    def handler(request: httpx.Request):
        seen_params.append(dict(request.url.params))
        return httpx.Response(200, json={"status": "success", "data": {"result": []}})

    try:
        set_eval_time(1700000123.5)
        assert get_eval_time() == 1700000123.5
        query("up", http=_client(handler))
        set_eval_time(None)
        assert get_eval_time() is None
        query("up", http=_client(handler))
    finally:
        prom_mod.set_eval_time(None)

    assert seen_params[0].get("time") == "1700000123.5"
    assert "time" not in seen_params[1]
