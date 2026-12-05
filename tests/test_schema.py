import pytest
from pydantic import ValidationError

from tcc.schema import ORCHESTRATOR_DIAGNOSES, DiagnosisReport, Finding, envelope
from tcc.tools import validate_diagnosis


def test_diagnosis_report_empty_findings_valid():
    report = DiagnosisReport(findings=[], summary="All clusters healthy.")
    assert report.findings == []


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


def test_envelope_deduplicates_and_sorts_missing_series():
    env = envelope("tcc-a", 300, {"ok": True}, ["usage", "node_capacity", "usage"])
    assert env["cluster"] == "tcc-a"
    assert env["window_s"] == 300
    assert env["data_quality"]["missing_series"] == ["node_capacity", "usage"]
    assert env["data"] == {"ok": True}
    assert "as_of" in env
