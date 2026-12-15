"""Common vocabulary and structured diagnosis schema shared by adapters, tools and agent."""
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


@dataclass(frozen=True)
class Thresholds:
    """Single source of truth for anomaly thresholds shared by baseline and prompt."""

    over_provisioned_alloc_min: float = 0.70
    over_provisioned_util_max: float = 0.25
    under_provisioned_util_min: float = 0.85
    pressure_alloc_min: float = 0.85
    stranded_alloc_max: float = 0.85
    pending_min_count: int = 1
    unavailable_nodes_min_count: int = 1


DEFAULT_THRESHOLDS = Thresholds()


def thresholds_hash(thresholds: Thresholds = Thresholds()) -> str:
    """Return the SHA-256 hex digest of the sorted JSON serialization of Thresholds."""
    payload = json.dumps(asdict(thresholds), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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


class Observation(BaseModel):
    cluster: str = Field(..., description="Cluster identifier (e.g. 'tcc-a', 'hpc-1').")
    text: str = Field(
        ...,
        min_length=10,
        max_length=600,
        description=(
            "Factual observation of a real anomaly outside the 5 classification types "
            "(e.g., failed workload bursts, cordoned nodes, missing telemetry), without remediation recommendations."
        ),
    )
    evidence: dict[str, Any] = Field(
        default_factory=dict,
        description="Exact metric values or counts copied from tool outputs supporting the observation.",
    )


class Finding(BaseModel):
    cluster: str = Field(..., description="Cluster identifier (e.g. 'tcc-a', 'hpc-1').")
    scope: Literal["cluster", "node"] = Field(..., description="Whether the finding applies to the whole cluster or a specific node.")
    resource: str = Field(..., description="Target resource name (cluster id when scope='cluster', or node id when scope='node').")
    classification: DiagnosisClassification
    evidence: dict[str, Any] = Field(
        ...,
        description=(
            "Exact metric values supporting the classification, allowing scalar numbers, strings, "
            "nulls, or nested objects/lists copied directly from tool outputs (e.g. window_sustained, nodes_by_state)."
        ),
    )
    explanation: str = Field(
        ...,
        min_length=10,
        max_length=600,
        description=(
            "1 to 3 factual sentences explaining the root cause based on tool evidence, "
            "without remediation recommendations."
        ),
    )


class DiagnosisReport(BaseModel):
    cross_cluster_summary: str = Field(
        ...,
        min_length=10,
        max_length=1500,
        description=(
            "Comparative factual diagnostic synthesis across all inspected clusters, covering detected "
            "anomalies, affected resources, observations outside the 5 classes, and evidence-based root "
            "causes without remediation recommendations."
        ),
    )
    summary: str | None = Field(
        default=None,
        min_length=1,
        max_length=1500,
        description="Optional summary alias; populated automatically from cross_cluster_summary when omitted.",
    )
    findings: list[Finding] = Field(
        default_factory=list,
        description="List of detected anomalies. Empty list if all clusters are healthy.",
    )
    observations: list[Observation] = Field(
        default_factory=list,
        description=(
            "Real anomalies or operational conditions outside the 5 classification types "
            "(e.g., failed workload bursts, cordoned nodes, missing telemetry)."
        ),
    )

    @model_validator(mode="after")
    def _sync_summary(self) -> "DiagnosisReport":
        if self.summary is None:
            self.summary = self.cross_cluster_summary
        return self


def envelope(
    cluster: str,
    window_s: int,
    data: dict,
    missing: list[str],
    eval_time: float | None = None,
) -> dict:
    """Every tool answer has this shape, so the agent can see what is missing."""
    as_of_dt = (
        datetime.fromtimestamp(eval_time, tz=timezone.utc)
        if eval_time is not None
        else datetime.now(timezone.utc)
    )
    return {
        "as_of": as_of_dt.isoformat(timespec="seconds"),
        "window_s": window_s,
        "cluster": cluster,
        "data_quality": {"missing_series": sorted(set(missing))},
        "data": data,
    }