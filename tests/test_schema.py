import json

import httpx
import pytest
from pydantic import ValidationError

from tcc import prometheus as prom_mod
from tcc import tools as tools_mod
from tcc.schema import (
    DEFAULT_THRESHOLDS,
    ORCHESTRATOR_DIAGNOSES,
    DiagnosisReport,
    Finding,
    Observation,
    Thresholds,
    envelope,
    thresholds_hash,
)
from tcc.tools import TOOLS, run_rule_checks, run_tool, validate_diagnosis


def test_diagnosis_report_empty_findings_valid():
    report = DiagnosisReport(cross_cluster_summary="All clusters healthy.", findings=[])
    assert report.findings == []
    assert report.observations == []
    assert report.summary == "All clusters healthy."


def test_diagnosis_report_declares_summary_before_findings():
    fields = list(DiagnosisReport.model_fields.keys())
    props = list(DiagnosisReport.model_json_schema()["properties"].keys())
    assert fields.index("cross_cluster_summary") < fields.index("findings")
    assert props.index("cross_cluster_summary") < props.index("findings")
    assert "observations" in fields
    assert "observations" in props


def test_diagnosis_report_summary_allows_up_to_1500_chars():
    long_summary = "x" * 1200
    report = DiagnosisReport(cross_cluster_summary=long_summary, findings=[])
    assert len(report.cross_cluster_summary) == 1200
    assert len(report.summary or "") == 1200

    with pytest.raises(ValidationError):
        DiagnosisReport(cross_cluster_summary="x" * 1501, findings=[])

    with pytest.raises(ValidationError):
        DiagnosisReport(cross_cluster_summary="short", findings=[])


def test_finding_rejects_unknown_classification():
    with pytest.raises(ValidationError):
        Finding(
            cluster="tcc-a",
            scope="cluster",
            resource="tcc-a",
            classification="cpu_throttling",  # type: ignore[arg-type]
            evidence={"pending_min": 1},
            explanation="Cluster tcc-a has pending workloads.",
        )


def test_finding_requires_explanation_and_bounds():
    with pytest.raises(ValidationError):
        Finding(
            cluster="tcc-a",
            scope="cluster",
            resource="tcc-a",
            classification="capacity_pressure",
            evidence={"pending_min": 1},
        )  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        Finding(
            cluster="tcc-a",
            scope="cluster",
            resource="tcc-a",
            classification="capacity_pressure",
            evidence={"pending_min": 1},
            explanation="Too short",
        )

    with pytest.raises(ValidationError):
        Finding(
            cluster="tcc-a",
            scope="cluster",
            resource="tcc-a",
            classification="capacity_pressure",
            evidence={"pending_min": 1},
            explanation="x" * 601,
        )


def test_finding_accepts_nested_evidence_objects():
    finding = Finding(
        cluster="hpc-1",
        scope="cluster",
        resource="hpc-1",
        classification="capacity_unavailable",
        evidence={
            "window_sustained": {"unavailable_or_draining_nodes_min": 1, "pending_min": 2},
            "nodes_by_state": {"ready": 1, "unavailable": 0, "draining": 1, "unknown": 0},
            "affected_nodes": ["compute-2"],
            "note": None,
        },
        explanation="Cluster hpc-1 has one draining node across the evaluation window.",
    )
    assert finding.evidence["window_sustained"]["unavailable_or_draining_nodes_min"] == 1
    assert finding.evidence["nodes_by_state"]["draining"] == 1


def test_finding_rejects_missing_cluster():
    with pytest.raises(ValidationError):
        Finding.model_validate(
            {
                "scope": "cluster",
                "resource": "hpc-1",
                "classification": "capacity_pressure",
                "evidence": {"pending_min": 1},
            }
        )


def test_validate_diagnosis_rejects_unsupported_orchestrator_classification():
    supported = {
        "tcc-a": ORCHESTRATOR_DIAGNOSES["kubernetes"],
        "hpc-1": ORCHESTRATOR_DIAGNOSES["slurm"],
    }
    bad_slurm = {
        "cross_cluster_summary": "Slurm node over-provisioned.",
        "findings": [
            {
                "cluster": "hpc-1",
                "scope": "node",
                "resource": "compute-1",
                "classification": "over_provisioned",
                "evidence": {"cpu_allocated_ratio": 0.8},
                "explanation": "Compute node shows high allocation ratio.",
            }
        ],
    }
    with pytest.raises(ValueError, match="not supported"):
        validate_diagnosis(bad_slurm, supported_by_cluster=supported)

    bad_k8s = {
        "cross_cluster_summary": "K8s node unavailable.",
        "findings": [
            {
                "cluster": "tcc-a",
                "scope": "cluster",
                "resource": "tcc-a",
                "classification": "capacity_unavailable",
                "evidence": {"unavailable_or_draining_nodes_min": 1},
                "explanation": "Cluster tcc-a has unavailable nodes.",
            }
        ],
    }
    with pytest.raises(ValueError, match="not supported"):
        validate_diagnosis(bad_k8s, supported_by_cluster=supported)


def test_validate_diagnosis_rejects_unknown_cluster():
    with pytest.raises(ValueError, match="unknown cluster"):
        validate_diagnosis(
            {
                "cross_cluster_summary": "Ghost cluster pressure observed.",
                "findings": [
                    {
                        "cluster": "ghost-cluster",
                        "scope": "cluster",
                        "resource": "ghost-cluster",
                        "classification": "capacity_pressure",
                        "evidence": {"pending_min": 2},
                        "explanation": "Ghost cluster has sustained pending workloads.",
                    }
                ],
            },
            supported_by_cluster={"tcc-a": ORCHESTRATOR_DIAGNOSES["kubernetes"]},
        )


def test_validate_diagnosis_rejects_cluster_scope_resource_mismatch():
    supported = {"tcc-a": ORCHESTRATOR_DIAGNOSES["kubernetes"]}
    bad = {
        "cross_cluster_summary": "Cluster pressure with wrong resource.",
        "findings": [
            {
                "cluster": "tcc-a",
                "scope": "cluster",
                "resource": "kwok-node-1",
                "classification": "capacity_pressure",
                "evidence": {"pending_min": 2, "cpu_allocated_ratio": 0.9},
                "explanation": "Cluster tcc-a has sustained pending workloads.",
            }
        ],
    }
    with pytest.raises(ValueError, match="scope='cluster'.*resource='tcc-a'"):
        validate_diagnosis(bad, supported_by_cluster=supported)


def test_validate_diagnosis_validates_node_scope_against_adapter_nodes(monkeypatch):
    class _FakeAdapter:
        def list_nodes(self, limit=1000):
            return envelope("tcc-a", 300, {"nodes": [{"id": "kwok-node-1"}, {"id": "kwok-node-2"}]}, [])

    monkeypatch.setattr(tools_mod, "get_adapter", lambda cluster: _FakeAdapter())
    supported = {"tcc-a": ORCHESTRATOR_DIAGNOSES["kubernetes"]}

    valid = {
        "cross_cluster_summary": "Node kwok-node-1 is over-provisioned.",
        "findings": [
            {
                "cluster": "tcc-a",
                "scope": "node",
                "resource": "kwok-node-1",
                "classification": "over_provisioned",
                "evidence": {"cpu_allocated_ratio": 0.8, "cpu_utilization": 0.05},
                "explanation": "Node kwok-node-1 reserves 0.8 of CPU while using 0.05.",
            }
        ],
    }
    report = validate_diagnosis(valid, supported_by_cluster=supported)
    assert report.findings[0].resource == "kwok-node-1"

    bad_node = {
        "cross_cluster_summary": "Unknown node reported.",
        "findings": [
            {
                "cluster": "tcc-a",
                "scope": "node",
                "resource": "kwok-node-99",
                "classification": "over_provisioned",
                "evidence": {"cpu_allocated_ratio": 0.8, "cpu_utilization": 0.05},
                "explanation": "Node kwok-node-99 reserves 0.8 of CPU while using 0.05.",
            }
        ],
    }
    with pytest.raises(ValueError, match="unknown node 'kwok-node-99' for cluster 'tcc-a'.*kwok-node-1.*kwok-node-2"):
        validate_diagnosis(bad_node, supported_by_cluster=supported)


def test_envelope_deduplicates_and_sorts_missing_series():
    env = envelope("tcc-a", 300, {"ok": True}, ["usage", "node_capacity", "usage"])
    assert env["cluster"] == "tcc-a"
    assert env["window_s"] == 300
    assert env["data_quality"]["missing_series"] == ["node_capacity", "usage"]
    assert env["data"] == {"ok": True}
    assert "as_of" in env

    frozen = envelope("tcc-a", 300, {"ok": True}, [], eval_time=1700000123.5)
    assert frozen["as_of"] == "2023-11-14T22:15:23+00:00"


def test_finding_has_no_kind_field_and_thresholds_hash_is_deterministic():
    assert "kind" not in Finding.model_fields
    assert "kind" not in Finding.model_json_schema()["properties"]
    finding = Finding(
        cluster="hpc-1",
        scope="cluster",
        resource="hpc-1",
        classification="capacity_pressure",
        evidence={"pending_min": 1},
        explanation="Cluster hpc-1 has sustained pending jobs.",
    )
    assert "kind" not in finding.model_dump()
    assert not hasattr(finding, "kind")

    default_h = thresholds_hash()
    assert len(default_h) == 64
    assert default_h == thresholds_hash(DEFAULT_THRESHOLDS)
    assert default_h == thresholds_hash(Thresholds())
    assert thresholds_hash(Thresholds(pressure_alloc_min=0.90)) != default_h
    assert thresholds_hash(Thresholds(stranded_alloc_max=0.80)) != default_h


def test_validate_diagnosis_rejects_recommendations():
    supported = {"tcc-a": ORCHESTRATOR_DIAGNOSES["kubernetes"]}
    base_finding = {
        "cluster": "tcc-a",
        "scope": "cluster",
        "resource": "tcc-a",
        "classification": "capacity_pressure",
        "evidence": {"pending_min": 2, "cpu_allocated_ratio": 0.9},
        "explanation": "Cluster tcc-a has 2 pending pods with 0.9 CPU allocated.",
    }

    with pytest.raises(ValueError, match="prescriptive recommendation"):
        validate_diagnosis(
            {
                "cross_cluster_summary": "Cluster tcc-a is saturated; we recommend scaling up nodes.",
                "findings": [base_finding],
            },
            supported_by_cluster=supported,
        )

    with pytest.raises(ValueError, match="findings\\[0\\]\\.explanation"):
        validate_diagnosis(
            {
                "cross_cluster_summary": "Cluster tcc-a has capacity pressure.",
                "findings": [{**base_finding, "explanation": "Operators should increase node capacity right away."}],
            },
            supported_by_cluster=supported,
        )

    with pytest.raises(ValueError, match="observations\\[0\\]\\.text"):
        validate_diagnosis(
            {
                "cross_cluster_summary": "Cluster tcc-a has failed workloads.",
                "findings": [],
                "observations": [
                    {
                        "cluster": "tcc-a",
                        "text": "Sugiro investigar o burst de pods com falha.",
                        "evidence": {"failed": 5},
                    }
                ],
            },
            supported_by_cluster=supported,
        )


def test_validate_diagnosis_numeric_grounding_on_explanation_and_observations(monkeypatch):
    class _FakeAdapter:
        def list_nodes(self, limit=1000):
            return envelope("tcc-a", 300, {"nodes": [{"id": "kwok-node-1"}]}, [])

    monkeypatch.setattr(tools_mod, "get_adapter", lambda cluster: _FakeAdapter())
    supported = {"tcc-a": ORCHESTRATOR_DIAGNOSES["kubernetes"]}
    tool_outputs = [
        {
            "cluster": "tcc-a",
            "data": {
                "nodes": [
                    {"id": "kwok-node-1", "cpu_allocated_ratio": 0.8125, "cpu_utilization": 0.0312},
                ],
                "workloads_by_state": {"failed": 7},
            },
        }
    ]

    # Grounded numbers (including percentage conversion, trivial {0,1,2,3}, and node/cluster IDs) pass
    valid = {
        "cross_cluster_summary": "Cluster tcc-a has over-provisioned node kwok-node-1 and failed workloads.",
        "findings": [
            {
                "cluster": "tcc-a",
                "scope": "node",
                "resource": "kwok-node-1",
                "classification": "over_provisioned",
                "evidence": {"cpu_allocated_ratio": 0.8125, "cpu_utilization": 0.0312},
                "explanation": "Node kwok-node-1 in tcc-a reserves 81.25% CPU while using 3.12% across 1 node.",
            }
        ],
        "observations": [
            Observation(
                cluster="tcc-a",
                text="Cluster tcc-a recorded 7 failed workloads outside the 2 capacity findings.",
                evidence={"failed": 7},
            ).model_dump()
        ],
    }
    report = validate_diagnosis(valid, supported_by_cluster=supported, tool_outputs=tool_outputs)
    assert len(report.observations) == 1

    # Ungrounded numbers in explanation or observations[].text are rejected with the numbers listed
    bad_explanation = {
        **valid,
        "findings": [
            {
                **valid["findings"][0],
                "explanation": "Node kwok-node-1 in tcc-a reserves 95.5% CPU with 0.0312 utilization.",
            }
        ],
    }
    with pytest.raises(ValueError, match=r"95\.5%"):
        validate_diagnosis(bad_explanation, supported_by_cluster=supported, tool_outputs=tool_outputs)

    bad_obs = {
        **valid,
        "observations": [
            {
                "cluster": "tcc-a",
                "text": "Cluster tcc-a recorded 42 failed workloads.",
                "evidence": {"failed": 7},
            }
        ],
    }
    with pytest.raises(ValueError, match="42"):
        validate_diagnosis(bad_obs, supported_by_cluster=supported, tool_outputs=tool_outputs)

    bad_ccs = {
        **valid,
        "cross_cluster_summary": "Cluster tcc-a has 88 ungrounded nodes.",
    }
    with pytest.raises(ValueError, match=r"cross_cluster_summary.*88"):
        validate_diagnosis(bad_ccs, supported_by_cluster=supported, tool_outputs=tool_outputs)

    bad_obs_ev = {
        **valid,
        "observations": [
            {
                "cluster": "tcc-a",
                "text": "Cluster tcc-a recorded failed workloads.",
                "evidence": {"failed": 91},
            }
        ],
    }
    with pytest.raises(ValueError, match=r"observations\[0\]\.evidence.*91"):
        validate_diagnosis(bad_obs_ev, supported_by_cluster=supported, tool_outputs=tool_outputs)


def test_grounding_comma_numbers_and_bytes_to_gib_gb_conversions():
    from tcc.grounding import check_numeric_grounding

    tool_out = {
        "cluster": "hpc-1",
        "data": {
            "memory": {
                "capacity_bytes": 274877906944.0,  # 256 GiB / 274.88 GB
                "max_node_free_mem_bytes": 4294967296.0,  # 4 GiB / 4.29 GB
            },
        },
    }
    rec = {
        "cross_cluster_summary": (
            "Cluster hpc-1 has 4,294,967,296.0 bytes free memory (4.29 GB), "
            "and 256.0 GiB (274.88 GB) total memory capacity."
        ),
        "predictions": [],
        "observations": [],
        "trace": [
            {"tool": "get_cluster_overview", "arguments": {"cluster": "hpc-1"}, "result": json.dumps(tool_out)},
            {"tool": "submit_diagnosis", "arguments": {}, "result": "accepted"},
        ],
    }
    g = check_numeric_grounding(rec)
    assert g["ungrounded"] == []
    assert g["rate"] == 1.0


def test_run_rule_checks_registered_and_evaluates_supported_diagnoses(monkeypatch):
    def _sample(labels: dict, value: float = 1.0) -> dict:
        return {"metric": labels, "value": [1700000000, str(value)]}

    def resolver(q: str) -> list[dict]:
        if q == "count by (cluster) (kube_node_info)":
            return [_sample({"cluster": "tcc-a"}, 1)]
        if q == "count by (cluster) (slurm_node_cpus)":
            return [_sample({"cluster": "hpc-1"}, 2)]
        if q.startswith("kube_node_info"):
            return [_sample({"node": "kwok-node-1"})]
        if "kube_node_status_condition" in q:
            return [_sample({"node": "kwok-node-1"}, 1)]
        if q.startswith("kube_node_spec_unschedulable"):
            return [_sample({"node": "kwok-node-1"}, 0)]
        if "kube_node_status_allocatable" in q and 'resource="cpu"' in q:
            return [_sample({"node": "kwok-node-1"}, 32)]
        if "kube_node_status_allocatable" in q and 'resource="memory"' in q:
            return [_sample({"node": "kwok-node-1"}, 1000)]
        if "kube_pod_container_resource_requests" in q and 'resource="cpu"' in q:
            return [_sample({"node": "kwok-node-1"}, 26)]
        if "container_cpu_usage_seconds_total" in q:
            return [_sample({"node": "kwok-node-1"}, 1)]
        if "container_memory_working_set_bytes" in q:
            return [_sample({"node": "kwok-node-1"}, 100)]
        if q.startswith("slurm_node_cpus{"):
            return [_sample({"node": "compute-1"}, 4), _sample({"node": "compute-2"}, 4)]
        if q.startswith("slurm_node_cpus_effective{"):
            return [_sample({"node": "compute-1"}, 4), _sample({"node": "compute-2"}, 4)]
        if q.startswith("slurm_node_cpus_alloc{"):
            return [_sample({"node": "compute-1"}, 0), _sample({"node": "compute-2"}, 0)]
        if q.startswith("slurm_node_cpus_idle{"):
            return [_sample({"node": "compute-1"}, 4), _sample({"node": "compute-2"}, 4)]
        if q.startswith("slurm_nodes{"):
            return [_sample({}, 2)]
        if q.startswith("slurm_nodes_drain{"):
            return [_sample({}, 1)]
        if q.startswith("slurm_nodes_drained{"):
            return [_sample({}, 1)]
        if "min_over_time" in q and "slurm_nodes_down" in q:
            return [_sample({}, 1)]
        return []

    real_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        promql = request.url.params.get("query", "")
        return httpx.Response(200, json={"status": "success", "data": {"result": resolver(promql)}})

    monkeypatch.setattr(
        prom_mod.httpx,
        "Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler)),
    )

    assert "run_rule_checks" in [t["function"]["name"] for t in TOOLS]

    k8s_res = run_rule_checks("tcc-a", window_s=30)
    assert k8s_res["cluster"] == "tcc-a"
    assert k8s_res["data"]["orchestrator"] == "kubernetes"
    k8s_checks = {c["classification"]: c for c in k8s_res["data"]["checks"]}
    assert list(k8s_checks.keys()) == ORCHESTRATOR_DIAGNOSES["kubernetes"]
    assert k8s_checks["over_provisioned"]["met"] is True
    assert k8s_checks["over_provisioned"]["findings"][0]["resource"] == "kwok-node-1"
    assert k8s_checks["over_provisioned"]["values"]["nodes"][0]["cpu_allocated_ratio"] == 0.8125
    assert k8s_checks["under_provisioned"]["met"] is False
    assert k8s_checks["capacity_pressure"]["met"] is False
    assert k8s_checks["stranded_capacity"]["met"] is False

    slurm_res = json.loads(run_tool("run_rule_checks", {"cluster": "hpc-1", "window_s": 45}))
    assert slurm_res["cluster"] == "hpc-1"
    assert slurm_res["data"]["orchestrator"] == "slurm"
    slurm_checks = {c["classification"]: c for c in slurm_res["data"]["checks"]}
    assert list(slurm_checks.keys()) == ORCHESTRATOR_DIAGNOSES["slurm"]
    assert slurm_checks["capacity_unavailable"]["met"] is True
    assert slurm_checks["capacity_unavailable"]["values"]["unavailable_or_draining_nodes_min"] == 1
    assert slurm_checks["capacity_pressure"]["met"] is False
    assert slurm_checks["stranded_capacity"]["met"] is False

    pending_res = json.loads(run_tool("list_pending_workloads", {"cluster": "tcc-a", "window_s": 30}))
    assert pending_res["cluster"] == "tcc-a"
    assert pending_res["data"]["total_pending"] == 0

    bad_hist = json.loads(run_tool("get_metric_history", {"cluster": "tcc-a", "metric": "invalid_metric"}))
    assert "error" in bad_hist and "unsupported metric" in bad_hist["error"]
