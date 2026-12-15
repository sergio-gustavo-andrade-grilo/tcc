from tcc import baseline
from tcc.schema import ORCHESTRATOR_DIAGNOSES, Thresholds, envelope, thresholds_hash


class _FakeAdapter:
    def __init__(self, cluster: str, overview_data: dict, missing: list[str] | None = None, nodes: list[dict] | None = None):
        self.cluster = cluster
        self._overview = envelope(cluster, 60, overview_data, missing or [])
        self._nodes = envelope(cluster, 60, {"nodes": nodes or [], "total": len(nodes or [])}, missing or [])

    def overview(self, window_s: int = 300) -> dict:
        return self._overview

    def list_nodes(self, state=None, sort_by="cpu_utilization", limit=20, window_s=300) -> dict:
        return self._nodes


def _slurm_overview(
    *,
    alloc_ratio: float,
    alloc_min: float | None,
    pending_min: int,
    unavail_min: int = 0,
    idle: float | None = 0.0,
    max_node_idle: float | None = 0.0,
) -> dict:
    return {
        "orchestrator": "slurm",
        "supported_diagnoses": ORCHESTRATOR_DIAGNOSES["slurm"],
        "nodes_by_state": {"ready": 2 - unavail_min, "unavailable": unavail_min, "draining": 0, "unknown": 0},
        "cpu": {
            "capacity": 8.0,
            "allocated": 8.0 * alloc_ratio,
            "idle": idle,
            "allocated_ratio": alloc_ratio,
            "max_node_idle": max_node_idle,
        },
        "window_sustained": {
            "pending_min": pending_min,
            "unavailable_or_draining_nodes_min": unavail_min,
            "cpu_allocated_ratio_min": alloc_min,
        },
    }


def test_alloc_min_zero_not_treated_as_falsy(monkeypatch):
    # Instantaneous alloc_ratio=0.90, but window min is 0.0 -> NOT capacity_pressure
    ov = _slurm_overview(alloc_ratio=0.90, alloc_min=0.0, pending_min=1, idle=0.8)
    monkeypatch.setattr(baseline, "get_adapter", lambda c: _FakeAdapter(c, ov, missing=["usage"]))
    assert baseline.analyze_cluster("hpc-1", window_s=45) == []


def test_capacity_pressure_respects_temporal_window(monkeypatch):
    # alloc_ratio=0.95 instantaneously, alloc_min=0.70 over window -> NOT capacity_pressure
    ov = _slurm_overview(alloc_ratio=0.95, alloc_min=0.70, pending_min=2, idle=0.0)
    monkeypatch.setattr(baseline, "get_adapter", lambda c: _FakeAdapter(c, ov, missing=["usage"]))
    assert baseline.analyze_cluster("hpc-1", window_s=45) == []

    # Exact boundary alloc_min == 0.85 and pending_min == 1 -> triggers capacity_pressure
    ov_hit = _slurm_overview(alloc_ratio=0.85, alloc_min=0.85, pending_min=1)
    monkeypatch.setattr(baseline, "get_adapter", lambda c: _FakeAdapter(c, ov_hit, missing=["usage"]))
    findings = baseline.analyze_cluster("hpc-1", window_s=45)
    assert len(findings) == 1
    assert findings[0].classification == "capacity_pressure"


def test_stranded_capacity_boundaries(monkeypatch):
    # No magic constant 2: pending_min >= 1 with alloc_ratio < 0.85 and idle > 0 triggers
    # regardless of whether max_node_idle is 0.5, 1.0, or 2.0
    for max_idle in (0.5, 1.0, 2.0):
        ov_hit = _slurm_overview(alloc_ratio=0.75, alloc_min=0.75, pending_min=1, idle=2.0, max_node_idle=max_idle)
        monkeypatch.setattr(baseline, "get_adapter", lambda c: _FakeAdapter(c, ov_hit, missing=["usage"]))
        findings = baseline.analyze_cluster("hpc-1", window_s=45)
        assert [f.classification for f in findings] == ["stranded_capacity"]
        assert findings[0].evidence["max_node_idle"] == max_idle
        assert findings[0].evidence["cpu_idle"] == 2.0

    # Zero idle CPUs -> NOT stranded_capacity
    ov_zero_idle = _slurm_overview(alloc_ratio=0.75, alloc_min=0.75, pending_min=1, idle=0.0, max_node_idle=0.0)
    monkeypatch.setattr(baseline, "get_adapter", lambda c: _FakeAdapter(c, ov_zero_idle, missing=["usage"]))
    assert baseline.analyze_cluster("hpc-1", window_s=45) == []

    # Unknown idle CPUs (cpu_idle=None) -> NOT stranded_capacity
    ov_none_idle = _slurm_overview(alloc_ratio=0.75, alloc_min=0.75, pending_min=1, idle=None, max_node_idle=None)
    monkeypatch.setattr(baseline, "get_adapter", lambda c: _FakeAdapter(c, ov_none_idle, missing=["usage"]))
    assert baseline.analyze_cluster("hpc-1", window_s=45) == []

    # Exact saturation boundary alloc_ratio == 0.85 -> capacity_pressure, NOT stranded_capacity
    ov_sat = _slurm_overview(alloc_ratio=0.85, alloc_min=0.85, pending_min=1, idle=1.2, max_node_idle=0.6)
    monkeypatch.setattr(baseline, "get_adapter", lambda c: _FakeAdapter(c, ov_sat, missing=["usage"]))
    findings = baseline.analyze_cluster("hpc-1", window_s=45)
    assert [f.classification for f in findings] == ["capacity_pressure"]


def test_draining_with_pressure_emits_only_capacity_unavailable(monkeypatch):
    ov = _slurm_overview(
        alloc_ratio=0.75,
        alloc_min=0.75,
        pending_min=1,
        unavail_min=1,
        idle=None,
        max_node_idle=None,
    )
    monkeypatch.setattr(baseline, "get_adapter", lambda c: _FakeAdapter(c, ov, missing=["node_state", "usage"]))
    findings = baseline.analyze_cluster("hpc-1", window_s=45)
    assert [f.classification for f in findings] == ["capacity_unavailable"]

    # Even when alloc_min >= 0.85 while a node is unavailable/draining, do NOT emit capacity_pressure
    ov_high_alloc = _slurm_overview(
        alloc_ratio=0.90,
        alloc_min=0.90,
        pending_min=2,
        unavail_min=1,
        idle=None,
        max_node_idle=None,
    )
    monkeypatch.setattr(baseline, "get_adapter", lambda c: _FakeAdapter(c, ov_high_alloc, missing=["node_state", "usage"]))
    findings_high = baseline.analyze_cluster("hpc-1", window_s=45)
    assert [f.classification for f in findings_high] == ["capacity_unavailable"]


def test_k8s_node_boundaries_and_missing_usage(monkeypatch):
    ov = {
        "orchestrator": "kubernetes",
        "supported_diagnoses": ORCHESTRATOR_DIAGNOSES["kubernetes"],
        "nodes_by_state": {"ready": 3, "unavailable": 1, "draining": 0, "unknown": 0},
        "cpu": {"capacity": 64.0, "idle": 32.0, "allocated_ratio": 0.5, "max_node_idle": 16.0},
        "window_sustained": {"pending_min": 0},
    }
    nodes = [
        {"id": "n-over", "state": "ready", "cpu_allocated_ratio": 0.70, "cpu_utilization": 0.2499, "mem_utilization": 0.2},
        {"id": "n-boundary", "state": "ready", "cpu_allocated_ratio": 0.70, "cpu_utilization": 0.25, "mem_utilization": 0.8499},
        {"id": "n-under-mem", "state": "ready", "cpu_allocated_ratio": 0.50, "cpu_utilization": 0.40, "mem_utilization": 0.85},
        {"id": "n-down", "state": "unavailable", "cpu_allocated_ratio": 0.90, "cpu_utilization": 0.0, "mem_utilization": 0.0},
    ]
    monkeypatch.setattr(baseline, "get_adapter", lambda c: _FakeAdapter(c, ov, missing=[], nodes=nodes))
    findings = baseline.analyze_cluster("tcc-a", window_s=30)
    assert [(f.resource, f.classification) for f in findings] == [
        ("n-over", "over_provisioned"),
        ("n-under-mem", "under_provisioned"),
    ]

    # When usage is in missing_series, node utilization rules are skipped
    monkeypatch.setattr(baseline, "get_adapter", lambda c: _FakeAdapter(c, ov, missing=["usage"], nodes=nodes))
    assert baseline.analyze_cluster("tcc-a", window_s=30) == []


def test_custom_thresholds_shared(monkeypatch):
    ov = _slurm_overview(alloc_ratio=0.80, alloc_min=0.80, pending_min=1, idle=1.6, max_node_idle=0.8)
    monkeypatch.setattr(baseline, "get_adapter", lambda c: _FakeAdapter(c, ov, missing=["usage"]))
    custom = Thresholds(pressure_alloc_min=0.80)
    assert thresholds_hash(custom) != thresholds_hash(Thresholds())
    findings = baseline.analyze_cluster("hpc-1", window_s=45, thresholds=custom)
    assert [f.classification for f in findings] == ["capacity_pressure"]
    assert all("kind" not in f.model_dump() for f in findings)

    custom_stranded = Thresholds(stranded_alloc_max=0.75)
    assert baseline.analyze_cluster("hpc-1", window_s=45, thresholds=custom_stranded) == []


def test_run_deterministic_multi_cluster(monkeypatch):
    k8s_ov = {
        "orchestrator": "kubernetes",
        "supported_diagnoses": ORCHESTRATOR_DIAGNOSES["kubernetes"],
        "nodes_by_state": {"ready": 1, "unavailable": 0, "draining": 0, "unknown": 0},
        "cpu": {"capacity": 32.0, "idle": 2.0, "allocated_ratio": 0.9375, "max_node_idle": 2.0},
        "window_sustained": {"pending_min": 1},
    }
    slurm_ov = _slurm_overview(alloc_ratio=0.0, alloc_min=0.0, pending_min=0, unavail_min=1)
    adapters = {
        "tcc-a": _FakeAdapter("tcc-a", k8s_ov, nodes=[]),
        "hpc-1": _FakeAdapter("hpc-1", slurm_ov, missing=["usage"]),
    }
    monkeypatch.setattr(baseline, "discover_clusters", lambda: [{"id": "tcc-a"}, {"id": "hpc-1"}])
    monkeypatch.setattr(baseline, "get_adapter", lambda c: adapters[c])

    report = baseline.run_deterministic(window_s=45)
    assert [(f.cluster, f.classification) for f in report.findings] == [
        ("tcc-a", "capacity_pressure"),
        ("hpc-1", "capacity_unavailable"),
    ]
    assert all("kind" not in f.model_dump() for f in report.findings)
    assert report.summary == (
        "Detected anomalies: "
        "capacity_pressure on tcc-a/tcc-a (pending_min=1, cpu_allocated_ratio=0.9375, cpu_allocated_ratio_min=0.9375); "
        f"capacity_unavailable on hpc-1/hpc-1 (unavailable_or_draining_nodes_min=1, nodes_by_state={slurm_ov['nodes_by_state']})."
    )

    healthy_ov = _slurm_overview(alloc_ratio=0.0, alloc_min=0.0, pending_min=0, unavail_min=0)
    monkeypatch.setattr(baseline, "discover_clusters", lambda: [{"id": "hpc-1"}])
    monkeypatch.setattr(baseline, "get_adapter", lambda c: _FakeAdapter("hpc-1", healthy_ov, missing=["usage"]))
    healthy_report = baseline.run_deterministic(window_s=45)
    assert healthy_report.findings == []
    assert healthy_report.summary == "All inspected clusters operate within normal thresholds."
