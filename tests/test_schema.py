import pytest
from pydantic import ValidationError

from tcc import tools as tools_mod
from tcc.schema import (
    DEFAULT_THRESHOLDS,
    ORCHESTRATOR_DIAGNOSES,
    DiagnosisReport,
    Finding,
    Thresholds,
    envelope,
    thresholds_hash,
)
from tcc.tools import validate_diagnosis


def test_diagnosis_report_empty_findings_valid():
    report = DiagnosisReport(findings=[], summary="All clusters healthy.")
    assert report.findings == []


def test_diagnosis_report_declares_summary_before_findings():
    assert list(DiagnosisReport.model_fields.keys()) == ["summary", "findings"]
    props = list(DiagnosisReport.model_json_schema()["properties"].keys())
    assert props == ["summary", "findings"]


def test_diagnosis_report_summary_allows_up_to_1500_chars():
    long_summary = "x" * 1200
    report = DiagnosisReport(findings=[], summary=long_summary)
    assert len(report.summary) == 1200

    with pytest.raises(ValidationError):
        DiagnosisReport(findings=[], summary="x" * 1501)


def test_finding_rejects_unknown_classification():
    with pytest.raises(ValidationError):
        Finding(
            cluster="tcc-a",
            scope="cluster",
            resource="tcc-a",
            classification="cpu_throttling",  # type: ignore[arg-type]
            evidence={"pending_min": 1},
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
        "findings": [
            {
                "cluster": "hpc-1",
                "scope": "node",
                "resource": "compute-1",
                "classification": "over_provisioned",
                "evidence": {"cpu_allocated_ratio": 0.8},
            }
        ],
        "summary": "Slurm node over-provisioned.",
    }
    with pytest.raises(ValueError, match="not supported"):
        validate_diagnosis(bad_slurm, supported_by_cluster=supported)

    bad_k8s = {
        "findings": [
            {
                "cluster": "tcc-a",
                "scope": "cluster",
                "resource": "tcc-a",
                "classification": "capacity_unavailable",
                "evidence": {"unavailable_or_draining_nodes_min": 1},
            }
        ],
        "summary": "K8s node unavailable.",
    }
    with pytest.raises(ValueError, match="not supported"):
        validate_diagnosis(bad_k8s, supported_by_cluster=supported)


def test_validate_diagnosis_rejects_unknown_cluster():
    with pytest.raises(ValueError, match="unknown cluster"):
        validate_diagnosis(
            {
                "findings": [
                    {
                        "cluster": "ghost-cluster",
                        "scope": "cluster",
                        "resource": "ghost-cluster",
                        "classification": "capacity_pressure",
                        "evidence": {"pending_min": 2},
                    }
                ],
                "summary": "Ghost cluster pressure.",
            },
            supported_by_cluster={"tcc-a": ORCHESTRATOR_DIAGNOSES["kubernetes"]},
        )


def test_validate_diagnosis_rejects_cluster_scope_resource_mismatch():
    supported = {"tcc-a": ORCHESTRATOR_DIAGNOSES["kubernetes"]}
    bad = {
        "findings": [
            {
                "cluster": "tcc-a",
                "scope": "cluster",
                "resource": "kwok-node-1",
                "classification": "capacity_pressure",
                "evidence": {"pending_min": 2, "cpu_allocated_ratio": 0.9},
            }
        ],
        "summary": "Cluster pressure with wrong resource.",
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
        "findings": [
            {
                "cluster": "tcc-a",
                "scope": "node",
                "resource": "kwok-node-1",
                "classification": "over_provisioned",
                "evidence": {"cpu_allocated_ratio": 0.8, "cpu_utilization": 0.05},
            }
        ],
        "summary": "Node kwok-node-1 is over-provisioned.",
    }
    report = validate_diagnosis(valid, supported_by_cluster=supported)
    assert report.findings[0].resource == "kwok-node-1"

    bad_node = {
        "findings": [
            {
                "cluster": "tcc-a",
                "scope": "node",
                "resource": "kwok-node-99",
                "classification": "over_provisioned",
                "evidence": {"cpu_allocated_ratio": 0.8, "cpu_utilization": 0.05},
            }
        ],
        "summary": "Unknown node.",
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
    )
    assert "kind" not in finding.model_dump()
    assert not hasattr(finding, "kind")

    default_h = thresholds_hash()
    assert len(default_h) == 64
    assert default_h == thresholds_hash(DEFAULT_THRESHOLDS)
    assert default_h == thresholds_hash(Thresholds())
    assert thresholds_hash(Thresholds(pressure_alloc_min=0.90)) != default_h
    assert thresholds_hash(Thresholds(stranded_alloc_max=0.80)) != default_h
