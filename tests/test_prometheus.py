import httpx
import pytest

from tcc.prometheus import PrometheusError, query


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


def test_bad_query_raises_with_prometheus_message():
    def handler(request):
        return httpx.Response(400, json={"status": "error", "error": "parse error"})

    with pytest.raises(PrometheusError, match="parse error"):
        query("sum(", http=_client(handler))


def test_unreachable_raises():
    def handler(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(PrometheusError, match="cannot reach"):
        query("up", http=_client(handler))