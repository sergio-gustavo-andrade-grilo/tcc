from pathlib import Path

import httpx
import pytest

from tcc import baseline
from tcc import prometheus as prom_mod
from tcc.adapters import (
    K8S_HISTORY_METRICS,
    SLURM_HISTORY_METRICS,
    KubernetesAdapter,
    SlurmAdapter,
    discover_clusters,
    get_adapter,
)
from tcc.schema import ORCHESTRATOR_DIAGNOSES


def _mock_prometheus(monkeypatch, resolver, range_resolver=None):
    real_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/api/v1/query_range"):
            promql = request.url.params.get("query", "")
            start = float(request.url.params["start"])
            end = float(request.url.params["end"])
            step = float(request.url.params["step"])
            result = range_resolver(promql, start, end, step) if range_resolver else []
            return httpx.Response(200, json={"status": "success", "data": {"result": result}})
        promql = request.url.params.get("query", "")
        result = resolver(promql)
        return httpx.Response(200, json={"status": "success", "data": {"result": result}})

    monkeypatch.setattr(
        prom_mod.httpx,
        "Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler)),
    )


def _sample(labels: dict, value: float = 1.0) -> dict:
    return {"metric": labels, "value": [1700000000, str(value)]}


def test_discover_clusters_and_get_adapter(monkeypatch):
    def resolver(q: str) -> list[dict]:
        if q == "count by (cluster) (kube_node_info)":
            return [_sample({"cluster": "tcc-a"}, 1)]
        if q == "count by (cluster) (slurm_node_cpus)":
            return [_sample({"cluster": "hpc-1"}, 2)]
        return []

    _mock_prometheus(monkeypatch, resolver)
    clusters = discover_clusters()
    assert clusters == [
        {
            "id": "tcc-a",
            "orchestrator": "kubernetes",
            "node_count": 1,
            "supported_diagnoses": ORCHESTRATOR_DIAGNOSES["kubernetes"],
        },
        {
            "id": "hpc-1",
            "orchestrator": "slurm",
            "node_count": 2,
            "supported_diagnoses": ORCHESTRATOR_DIAGNOSES["slurm"],
        },
    ]
    assert isinstance(get_adapter("tcc-a"), KubernetesAdapter)
    assert isinstance(get_adapter("hpc-1"), SlurmAdapter)
    with pytest.raises(ValueError, match="unknown cluster"):
        get_adapter("missing")


def test_kubernetes_adapter_normalizes_nodes_and_overview(monkeypatch):
    def resolver(q: str) -> list[dict]:
        if q.startswith("kube_node_info"):
            return [_sample({"node": "n1"}), _sample({"node": "n2"}), _sample({"node": "n3"})]
        if "kube_node_status_condition" in q:
            return [_sample({"node": "n1"}, 1), _sample({"node": "n2"}, 0), _sample({"node": "n3"}, 1)]
        if q.startswith("kube_node_spec_unschedulable"):
            return [_sample({"node": "n1"}, 0), _sample({"node": "n2"}, 0), _sample({"node": "n3"}, 1)]
        if "kube_node_status_allocatable" in q and 'resource="cpu"' in q:
            return [_sample({"node": "n1"}, 16), _sample({"node": "n2"}, 16), _sample({"node": "n3"}, 16)]
        if "kube_node_status_allocatable" in q and 'resource="memory"' in q:
            return [_sample({"node": "n1"}, 1000), _sample({"node": "n2"}, 1000), _sample({"node": "n3"}, 1000)]
        if "kube_pod_container_resource_requests" in q and 'resource="cpu"' in q:
            return [_sample({"node": "n1"}, 12)]
        if "kube_pod_container_resource_requests" in q and 'resource="memory"' in q:
            return [_sample({"node": "n1"}, 500)]
        if "container_cpu_usage_seconds_total" in q:
            return [_sample({"node": "n1"}, 2)]
        if "container_memory_working_set_bytes" in q:
            return [_sample({"node": "n1"}, 250)]
        if "min_over_time" in q:
            return [_sample({}, 1)]
        if "sum by (phase)" in q:
            return [_sample({"phase": "Running"}, 3), _sample({"phase": "Pending"}, 1)]
        if "kube_pod_status_unschedulable" in q:
            return [_sample({}, 1)]
        return []

    _mock_prometheus(monkeypatch, resolver)
    adapter = KubernetesAdapter("tcc-a")
    ov = adapter.overview(window_s=60)
    data = ov["data"]

    assert ov["data_quality"]["missing_series"] == []
    assert data["nodes_by_state"] == {"ready": 1, "unavailable": 1, "draining": 1, "unknown": 0}
    assert data["cpu"]["capacity"] == 48.0
    assert data["cpu"]["idle"] == 4.0
    assert data["cpu"]["utilization"] == round(2 / 48, 4)
    assert data["cpu"]["allocated_ratio"] == 0.25
    assert data["cpu"]["utilization_vs_allocation_ratio"] == round(round(2 / 48, 4) / 0.25, 4)
    assert data["cpu"]["max_node_idle"] == 4.0
    assert data["cpu"]["max_node_free_cpu_cores"] == 4.0
    assert data["cpu"]["min_node_cpu_allocated"] == 0.75
    assert data["cpu"]["max_node_cpu_allocated"] == 0.75
    assert data["memory"]["max_node_free_mem_bytes"] == 500.0
    assert "max_node_free" not in data["cpu"]
    assert data["workloads_by_state"]["running"] == 3
    assert data["workloads_by_state"]["pending"] == 1
    assert data["unschedulable_pods"] == 1
    assert data["window_sustained"]["pending_min"] == 1

    all_nodes = {n["id"]: n for n in adapter.list_nodes(window_s=60)["data"]["nodes"]}
    assert all_nodes["n1"]["cpu_utilization"] == 0.125
    assert all_nodes["n2"]["cpu_used"] is None
    assert all_nodes["n2"]["cpu_utilization"] is None
    assert all_nodes["n2"]["mem_used"] is None
    assert all_nodes["n2"]["mem_utilization"] is None

    with pytest.raises(ValueError, match="sort_by"):
        adapter.list_nodes(sort_by="invalid_key")


def test_kubernetes_missing_usage_on_node_with_requests_returns_none_and_flags_usage(monkeypatch):
    def resolver(q: str) -> list[dict]:
        if q.startswith("kube_node_info"):
            return [_sample({"node": "n1"}), _sample({"node": "n2"})]
        if "kube_node_status_condition" in q:
            return [_sample({"node": "n1"}, 1), _sample({"node": "n2"}, 1)]
        if q.startswith("kube_node_spec_unschedulable"):
            return [_sample({"node": "n1"}, 0), _sample({"node": "n2"}, 0)]
        if "kube_node_status_allocatable" in q and 'resource="cpu"' in q:
            return [_sample({"node": "n1"}, 32), _sample({"node": "n2"}, 32)]
        if "kube_node_status_allocatable" in q and 'resource="memory"' in q:
            return [_sample({"node": "n1"}, 1000), _sample({"node": "n2"}, 1000)]
        if "kube_pod_container_resource_requests" in q and 'resource="cpu"' in q:
            return [_sample({"node": "n1"}, 10), _sample({"node": "n2"}, 26)]
        if "kube_pod_container_resource_requests" in q and 'resource="memory"' in q:
            return [_sample({"node": "n1"}, 100), _sample({"node": "n2"}, 500)]
        # Only n1 has usage metrics; n2 is newly created without usage scraping yet
        if "container_cpu_usage_seconds_total" in q:
            return [_sample({"node": "n1"}, 8)]
        if "container_memory_working_set_bytes" in q:
            return [_sample({"node": "n1"}, 200)]
        return []

    _mock_prometheus(monkeypatch, resolver)
    adapter = KubernetesAdapter("tcc-a")
    nodes_env = adapter.list_nodes(window_s=30)
    by_id = {n["id"]: n for n in nodes_env["data"]["nodes"]}

    assert by_id["n2"]["cpu_allocated_ratio"] == 0.8125
    assert by_id["n2"]["cpu_used"] is None
    assert by_id["n2"]["cpu_utilization"] is None
    assert by_id["n2"]["mem_used"] is None
    assert by_id["n2"]["mem_utilization"] is None
    assert "usage" in nodes_env["data_quality"]["missing_series"]

    ov = adapter.overview(window_s=30)
    assert ov["data"]["cpu"]["min_node_cpu_allocated"] == 0.3125
    assert ov["data"]["cpu"]["max_node_cpu_allocated"] == 0.8125
    assert ov["data"]["cpu"]["max_node_free_cpu_cores"] == 22.0
    assert ov["data"]["memory"]["max_node_free_mem_bytes"] == 900.0
    assert ov["data"]["cpu"]["utilization_vs_allocation_ratio"] == round(0.125 / 0.5625, 4)
    assert ov["data"]["unschedulable_pods"] == 0


def test_kubernetes_utilization_vs_allocation_none_when_unallocated(monkeypatch):
    def resolver(q: str) -> list[dict]:
        if q.startswith("kube_node_info"):
            return [_sample({"node": "n1"})]
        if "kube_node_status_condition" in q:
            return [_sample({"node": "n1"}, 1)]
        if "kube_node_status_allocatable" in q and 'resource="cpu"' in q:
            return [_sample({"node": "n1"}, 8)]
        return []

    _mock_prometheus(monkeypatch, resolver)
    ov = KubernetesAdapter("tcc-a").overview(window_s=30)
    assert ov["data"]["cpu"]["allocated_ratio"] == 0.0
    assert ov["data"]["cpu"]["utilization_vs_allocation_ratio"] is None
    assert ov["data"]["cpu"]["min_node_cpu_allocated"] == 0.0
    assert ov["data"]["cpu"]["max_node_cpu_allocated"] == 0.0
    assert ov["data"]["cpu"]["max_node_free_cpu_cores"] == 8.0
    assert ov["data"]["memory"]["max_node_free_mem_bytes"] is None


def test_slurm_adapter_healthy_cluster(monkeypatch):
    mb = 1024 * 1024

    def resolver(q: str) -> list[dict]:
        if q.startswith("slurm_node_cpus{"):
            return [_sample({"node": "compute-1"}, 4), _sample({"node": "compute-2"}, 4)]
        if q.startswith("slurm_node_cpus_effective{"):
            return [_sample({"node": "compute-1"}, 4), _sample({"node": "compute-2"}, 4)]
        if q.startswith("slurm_node_cpus_alloc{"):
            return [_sample({"node": "compute-1"}, 3), _sample({"node": "compute-2"}, 3)]
        if q.startswith("slurm_node_cpus_idle{"):
            return [_sample({"node": "compute-1"}, 1), _sample({"node": "compute-2"}, 1)]
        if q.startswith("slurm_node_memory_bytes{"):
            return [_sample({"node": "compute-1"}, 2048), _sample({"node": "compute-2"}, 2048)]
        if q.startswith("slurm_node_memory_alloc_bytes{"):
            return [_sample({"node": "compute-1"}, 1024), _sample({"node": "compute-2"}, 1024)]
        if q.startswith("slurm_nodes{"):
            return [_sample({}, 2)]
        if q.startswith("slurm_jobs_pending{"):
            return [_sample({}, 3)]
        if q.startswith("slurm_jobs_hold{"):
            return [_sample({}, 1)]
        if "slurm_partition_jobs_wait_part_node_limit" in q:
            return [_sample({}, 1)]
        if "slurm_jobs_pending" in q and "min_over_time" in q:
            return [_sample({}, 2)]
        if "slurm_node_cpus_alloc" in q and "min_over_time" in q:
            return [_sample({}, 0.75)]
        return []

    _mock_prometheus(monkeypatch, resolver)
    adapter = SlurmAdapter("hpc-1")
    ov = adapter.overview(window_s=45)
    data = ov["data"]

    assert ov["data_quality"]["missing_series"] == ["usage"]
    assert data["nodes_by_state"] == {"ready": 2, "unavailable": 0, "draining": 0, "unknown": 0}
    assert data["cpu"]["idle"] == 2.0
    assert data["cpu"]["max_node_idle"] == 1.0
    assert data["cpu"]["max_node_free_cpu_cores"] == 1.0
    assert data["cpu"]["utilization_vs_allocation_ratio"] is None
    assert data["workloads_by_state"] == {
        "pending": 2,
        "running": 0,
        "succeeded": 0,
        "failed": 0,
        "held": 1,
        "unknown": 0,
    }
    assert data["pending_reasons"] == {"hold": 1, "wait_part_node_limit": 1, "other": 1}
    assert data["memory"]["capacity"] == 4096 * mb


def test_slurm_adapter_draining_with_pending_excludes_drained_idle(monkeypatch):
    def resolver(q: str) -> list[dict]:
        if q == "count by (cluster) (slurm_node_cpus)":
            return [_sample({"cluster": "hpc-1"}, 2)]
        # Real Slurm 25.11 OpenMetrics keeps slurm_node_cpus_effective=4 even on DRAIN/DRAINING nodes
        if q.startswith("slurm_node_cpus{"):
            return [_sample({"node": "compute-1"}, 4), _sample({"node": "compute-2"}, 4)]
        if q.startswith("slurm_node_cpus_effective{"):
            return [_sample({"node": "compute-1"}, 4), _sample({"node": "compute-2"}, 4)]
        if q.startswith("slurm_node_cpus_alloc{"):
            return [_sample({"node": "compute-1"}, 4), _sample({"node": "compute-2"}, 2)]
        if q.startswith("slurm_node_cpus_idle{"):
            return [_sample({"node": "compute-1"}, 0), _sample({"node": "compute-2"}, 2)]
        if q.startswith("slurm_nodes{"):
            return [_sample({}, 2)]
        if q.startswith("slurm_nodes_down{"):
            return [_sample({}, 0)]
        if q.startswith("slurm_nodes_drain{"):
            return [_sample({}, 0)]
        if q.startswith("slurm_nodes_drained{"):
            return [_sample({}, 0)]
        if q.startswith("slurm_nodes_draining{"):
            return [_sample({}, 1)]
        if q.startswith("slurm_jobs_running{"):
            return [_sample({}, 2)]
        if q.startswith("slurm_jobs_pending{"):
            return [_sample({}, 1)]
        if q.startswith("slurm_jobs_hold{"):
            return [_sample({}, 0)]
        if "slurm_jobs_pending" in q and "min_over_time" in q:
            return [_sample({}, 1)]
        if "slurm_nodes_draining" in q and "min_over_time" in q:
            return [_sample({}, 1)]
        if "slurm_node_cpus_alloc" in q and "min_over_time" in q:
            return [_sample({}, 0.75)]
        return []

    _mock_prometheus(monkeypatch, resolver)
    adapter = SlurmAdapter("hpc-1")
    ov = adapter.overview(window_s=45)
    data = ov["data"]

    assert ov["data_quality"]["missing_series"] == ["node_state", "usage"]
    assert data["nodes_by_state"] == {"ready": 1, "unavailable": 0, "draining": 1, "unknown": 0}
    # Must NOT expose compute-2's 2 idle CPUs as available for scheduling
    assert data["cpu"]["idle"] is None
    assert data["cpu"]["max_node_idle"] is None
    assert data["cpu"]["max_node_free_cpu_cores"] is None
    assert data["workloads_by_state"]["held"] == 0
    assert data["workloads_by_state"]["unknown"] == 0
    assert data["window_sustained"]["unavailable_or_draining_nodes_min"] == 1

    nodes = adapter.list_nodes(window_s=45)["data"]["nodes"]
    assert all(n["state"] == "unknown" for n in nodes)

    # End-to-end deterministic analysis emits ONLY capacity_unavailable (no false stranded_capacity)
    findings = baseline.analyze_cluster("hpc-1", window_s=45)
    assert [(f.cluster, f.classification) for f in findings] == [("hpc-1", "capacity_unavailable")]


def test_captured_slurm_fixtures_verify_openmetrics_semantics():
    fixtures = Path(__file__).parent / "fixtures"
    drain_text = (fixtures / "slurm_metrics_nodes_drain.txt").read_text(encoding="utf-8")
    draining_text = (fixtures / "slurm_metrics_nodes_draining.txt").read_text(encoding="utf-8")

    # Even when compute-2 is drained/draining, slurm_node_cpus_effective remains 4
    assert 'slurm_node_cpus_effective{node="compute-2"} 4' in drain_text
    assert "slurm_nodes_drained 1" in drain_text
    assert "slurm_nodes_draining 0" in drain_text

    assert 'slurm_node_cpus_effective{node="compute-2"} 4' in draining_text
    assert "slurm_nodes_drain 0" in draining_text
    assert "slurm_nodes_draining 1" in draining_text


def test_adapters_format_as_of_from_eval_time(monkeypatch):
    def resolver(q: str) -> list[dict]:
        if q.startswith("kube_node_info"):
            return [_sample({"node": "n1"})]
        if q.startswith("slurm_node_cpus{"):
            return [_sample({"node": "compute-1"}, 4)]
        return []

    _mock_prometheus(monkeypatch, resolver)
    frozen_ts = 1700000123.5
    expected_iso = "2023-11-14T22:15:23+00:00"

    try:
        prom_mod.set_eval_time(frozen_ts)
        k8s = KubernetesAdapter("tcc-a")
        assert k8s.overview(window_s=30)["as_of"] == expected_iso
        assert k8s.list_nodes(window_s=30)["as_of"] == expected_iso

        slurm = SlurmAdapter("hpc-1")
        assert slurm.overview(window_s=45)["as_of"] == expected_iso
        assert slurm.list_nodes(window_s=45)["as_of"] == expected_iso

        # Explicit adapter eval_time overrides or works without global eval_time
        prom_mod.set_eval_time(None)
        k8s_explicit = KubernetesAdapter("tcc-a", eval_time=1700000200.0)
        assert k8s_explicit.overview(window_s=30)["as_of"] == "2023-11-14T22:16:40+00:00"
    finally:
        prom_mod.set_eval_time(None)


def test_kubernetes_adapter_uses_allocatable_and_pending_or_vector_zero(monkeypatch):
    seen_queries: list[str] = []

    def resolver(q: str) -> list[dict]:
        seen_queries.append(q)
        if q.startswith("kube_node_info"):
            return [_sample({"node": "n1"})]
        if "kube_node_status_condition" in q:
            return [_sample({"node": "n1"}, 1)]
        if "kube_node_status_allocatable" in q and 'resource="cpu"' in q:
            return [_sample({"node": "n1"}, 14)]
        if "kube_node_status_allocatable" in q and 'resource="memory"' in q:
            return [_sample({"node": "n1"}, 900)]
        if "kube_node_status_capacity" in q:
            return [_sample({"node": "n1"}, 16)]
        if q == 'min_over_time((sum(kube_pod_status_phase{cluster="tcc-a",phase="Pending"}) or vector(0))[30s:15s])':
            return [_sample({}, 0)]
        return []

    _mock_prometheus(monkeypatch, resolver)
    ov = KubernetesAdapter("tcc-a").overview(window_s=30)

    assert ov["data"]["cpu"]["capacity"] == 14.0
    assert ov["data"]["memory"]["capacity"] == 900.0
    assert ov["data"]["window_sustained"]["pending_min"] == 0
    assert 'min_over_time((sum(kube_pod_status_phase{cluster="tcc-a",phase="Pending"}) or vector(0))[30s:15s])' in seen_queries
    assert not any("kube_node_status_capacity" in q for q in seen_queries)


def test_kubernetes_list_pending_workloads(monkeypatch):
    def resolver(q: str) -> list[dict]:
        if 'kube_pod_status_phase{cluster="tcc-a",phase="Pending"}' in q:
            return [
                _sample({"namespace": "default", "pod": "pending-big"}, 1),
                _sample({"namespace": "prod", "pod": "pending-pull"}, 1),
            ]
        if 'kube_pod_status_unschedulable{cluster="tcc-a"}' in q:
            return [_sample({"namespace": "default", "pod": "pending-big"}, 1)]
        if 'kube_pod_status_reason{cluster="tcc-a"}' in q:
            return [_sample({"namespace": "default", "pod": "pending-big", "reason": "Unschedulable"}, 1)]
        if 'kube_pod_container_status_waiting_reason{cluster="tcc-a"}' in q:
            return [
                _sample({"namespace": "prod", "pod": "pending-pull", "reason": "ImagePullBackOff"}, 1),
                _sample({"namespace": "prod", "pod": "crashing-app", "reason": "CrashLoopBackOff"}, 1),
                _sample({"namespace": "prod", "pod": "starting-app", "reason": "ContainerCreating"}, 1),
            ]
        if 'kube_pod_container_resource_requests{cluster="tcc-a",resource="cpu"}' in q:
            return [
                _sample({"namespace": "default", "pod": "pending-big"}, 64),
                _sample({"namespace": "prod", "pod": "pending-pull"}, 2),
                _sample({"namespace": "prod", "pod": "crashing-app"}, 1),
            ]
        if 'kube_pod_container_resource_requests{cluster="tcc-a",resource="memory"}' in q:
            return [
                _sample({"namespace": "default", "pod": "pending-big"}, 128 * 1024**3),
                _sample({"namespace": "prod", "pod": "pending-pull"}, 1024**3),
            ]
        return []

    _mock_prometheus(monkeypatch, resolver)
    adapter = KubernetesAdapter("tcc-a")
    res = adapter.list_pending_workloads(limit=10, window_s=60)
    data = res["data"]

    assert data["total_pending"] == 2
    assert data["total"] == 3
    by_name = {w["name"]: w for w in data["workloads"]}
    assert set(by_name.keys()) == {"pending-big", "pending-pull", "crashing-app"}
    assert by_name["pending-big"] == {
        "name": "pending-big",
        "namespace": "default",
        "phase": "Pending",
        "reason": "Unschedulable",
        "requests": {"cpu_cores": 64.0, "mem_bytes": float(128 * 1024**3)},
    }
    assert by_name["pending-pull"]["phase"] == "Pending"
    assert by_name["pending-pull"]["reason"] == "ImagePullBackOff"
    assert by_name["crashing-app"]["phase"] == "Waiting"
    assert by_name["crashing-app"]["reason"] == "CrashLoopBackOff"

    limited = adapter.list_pending_workloads(limit=1, window_s=60)
    assert len(limited["data"]["workloads"]) == 1
    assert limited["data"]["total_pending"] == 2


def test_kubernetes_get_metric_history(monkeypatch):
    seen_ranges: list[tuple[str, float, float, float]] = []

    def range_resolver(q: str, start: float, end: float, step: float) -> list[dict]:
        seen_ranges.append((q, start, end, step))
        return [
            {
                "metric": {"cluster": "tcc-a"},
                "values": [[1700000000, "0.2"], [1700000015, "0.4"], [1700000030, "0.6"]],
            }
        ]

    _mock_prometheus(monkeypatch, lambda _q: [], range_resolver=range_resolver)
    adapter = KubernetesAdapter("tcc-a", eval_time=1700000060.0)

    res = adapter.get_metric_history("cpu_utilization", window_s=60, node="kwok-node-1")
    data = res["data"]
    assert data["metric"] == "cpu_utilization"
    assert data["node"] == "kwok-node-1"
    assert data["step_s"] == 15
    assert data["min"] == 0.2
    assert data["max"] == 0.6
    assert data["mean"] == 0.4
    assert data["last"] == 0.6
    assert len(data["samples"]) == 3
    assert seen_ranges[0][1:] == (1700000000.0, 1700000060.0, 15.0)
    assert 'node="kwok-node-1"' in seen_ranges[0][0]

    for valid_metric in K8S_HISTORY_METRICS:
        out = adapter.get_metric_history(valid_metric, window_s=60)
        assert out["data"]["metric"] == valid_metric

    with pytest.raises(ValueError, match="cpu_allocated_ratio"):
        adapter.get_metric_history("nonexistent_metric")


def test_slurm_list_pending_workloads_and_get_metric_history(monkeypatch):
    seen_ranges: list[tuple[str, float, float, float]] = []

    def resolver(q: str) -> list[dict]:
        if q.startswith("slurm_jobs_running{"):
            return [_sample({}, 4)]
        if q.startswith("slurm_jobs_pending{"):
            return [_sample({}, 5)]
        if q.startswith("slurm_jobs_hold{"):
            return [_sample({}, 1)]
        if q.startswith("slurm_jobs_failed{"):
            return [_sample({}, 3)]
        if q.startswith("slurm_jobs_pending_reason{"):
            return [_sample({"reason": "Resources"}, 3)]
        if "slurm_partition_jobs_wait_part_node_limit" in q:
            return [_sample({}, 1)]
        if q.startswith("slurm_jobs_min_cpus_per_job{"):
            return [_sample({}, 2)]
        if q.startswith("slurm_jobs_max_cpus_per_job{"):
            return [_sample({}, 8)]
        return []

    def range_resolver(q: str, start: float, end: float, step: float) -> list[dict]:
        seen_ranges.append((q, start, end, step))
        return [{"metric": {}, "values": [[10, "1"], [25, "3"], [40, "5"]]}]

    _mock_prometheus(monkeypatch, resolver, range_resolver=range_resolver)
    adapter = SlurmAdapter("hpc-1", eval_time=1700000100.0)

    pending = adapter.list_pending_workloads(limit=10, window_s=45)["data"]
    assert pending["workloads_by_state"] == {"pending": 4, "held": 1, "running": 4, "failed": 3}
    assert pending["pending_reasons"] == {"Resources": 3, "hold": 1, "wait_part_node_limit": 1}
    assert pending["total_pending"] == 4
    assert pending["min_cpu_per_job"] == 2.0
    assert pending["max_cpu_per_job"] == 8.0

    hist = adapter.get_metric_history("cpu_allocated_ratio", window_s=45, node="compute-1")["data"]
    assert hist["min"] == 1.0
    assert hist["max"] == 5.0
    assert hist["mean"] == 3.0
    assert hist["last"] == 5.0
    assert 'node="compute-1"' in seen_ranges[-1][0]

    for valid_metric in SLURM_HISTORY_METRICS:
        out = adapter.get_metric_history(valid_metric, window_s=45)
        assert out["data"]["metric"] == valid_metric

    with pytest.raises(ValueError, match="failed_jobs"):
        adapter.get_metric_history("cpu_utilization")
