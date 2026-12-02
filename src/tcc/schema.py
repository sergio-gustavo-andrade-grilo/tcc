"""Common vocabulary and structured diagnosis schema shared by adapters, tools and agent."""
from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class NodeState(str, Enum):
    READY = "ready"
    UNAVAILABLE = "unavailable"
    DRAINING = "draining"
    UNKNOWN = "unknown"


class WorkloadState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"


DiagnosisClassification = Literal[
    "over_provisioned",
    "under_provisioned",
    "capacity_pressure",
    "stranded_capacity",
    "capacity_unavailable",
]

ORCHESTRATOR_DIAGNOSES: dict[str, list[DiagnosisClassification]] = {
    "kubernetes": [
        "over_provisioned",
        "under_provisioned",
        "capacity_pressure",
        "stranded_capacity",
    ],
    "slurm": [
        "capacity_pressure",
        "stranded_capacity",
        "capacity_unavailable",
    ],
}


class Finding(BaseModel):
    cluster: str = Field(..., description="Cluster identifier (e.g. 'tcc-a', 'hpc-1').")
    kind: Literal["anomaly"] = "anomaly"
    scope: Literal["cluster", "node"] = Field(..., description="Whether the finding applies to the whole cluster or a specific node.")
    resource: str = Field(..., description="Target resource name (cluster id when scope='cluster', or node id when scope='node').")
    classification: DiagnosisClassification
    evidence: dict[str, float | int | str | None] = Field(
        ..., description="Exact metric values supporting the classification."
    )


class DiagnosisReport(BaseModel):
    findings: list[Finding] = Field(
        default_factory=list,
        description="List of detected anomalies. Empty list if all clusters are healthy.",
    )
    summary: str = Field(..., min_length=1, max_length=600, description="Concise factual summary of observed anomalies (or healthy state).")


def envelope(cluster: str, window_s: int, data: dict, missing: list[str]) -> dict:
    """Every tool answer has this shape, so the agent can see what is missing."""
    return {
        "as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "window_s": window_s,
        "cluster": cluster,
        "data_quality": {"missing_series": sorted(set(missing))},
        "data": data,
    }