"""Deterministic rule-based analyzer operating on the common adapter schema.

Serves as the non-LLM baseline arm in the evaluation harness.
"""
from tcc.adapters import discover_clusters, get_adapter
from tcc.schema import DiagnosisReport, Finding, Thresholds


def analyze_cluster(
    cluster: str,
    window_s: int = 300,
    thresholds: Thresholds = Thresholds(),
) -> list[Finding]:
    adapter = get_adapter(cluster)
    env = adapter.overview(window_s=window_s)
    data = env["data"]
    missing = set(env["data_quality"]["missing_series"])
    supported = set(data["supported_diagnoses"])
    sustained = data["window_sustained"]
    findings: list[Finding] = []

    # 1. Node-level utilization rules (Kubernetes only when usage metrics exist)
    if "usage" not in missing and ({"over_provisioned", "under_provisioned"} & supported):
        nodes_env = adapter.list_nodes(window_s=window_s, limit=100)
        for node in nodes_env["data"]["nodes"]:
            if node["state"] != "ready":
                continue
            cpu_util = node.get("cpu_utilization")
            cpu_alloc = node.get("cpu_allocated_ratio")
            mem_util = node.get("mem_utilization")

            if (
                "over_provisioned" in supported
                and cpu_alloc is not None
                and cpu_util is not None
                and cpu_alloc >= thresholds.over_provisioned_alloc_min
                and cpu_util < thresholds.over_provisioned_util_max
            ):
                findings.append(
                    Finding(
                        cluster=cluster,
                        scope="node",
                        resource=node["id"],
                        classification="over_provisioned",
                        evidence={
                            "cpu_allocated_ratio": cpu_alloc,
                            "cpu_utilization": cpu_util,
                        },
                        explanation=(
                            f"Node {node['id']} has cpu_allocated_ratio={cpu_alloc} "
                            f"with low cpu_utilization={cpu_util}."
                        ),
                    )
                )

            if "under_provisioned" in supported and (
                (cpu_util is not None and cpu_util >= thresholds.under_provisioned_util_min)
                or (mem_util is not None and mem_util >= thresholds.under_provisioned_util_min)
            ):
                findings.append(
                    Finding(
                        cluster=cluster,
                        scope="node",
                        resource=node["id"],
                        classification="under_provisioned",
                        evidence={
                            "cpu_utilization": cpu_util,
                            "mem_utilization": mem_util,
                        },
                        explanation=(
                            f"Node {node['id']} exhibits sustained high utilization "
                            f"(cpu_utilization={cpu_util}, mem_utilization={mem_util})."
                        ),
                    )
                )

    # 2. Cluster-level unavailable / draining capacity
    unavail_min = sustained.get("unavailable_or_draining_nodes_min")
    if unavail_min is None:
        unavail_min = 0
    if "capacity_unavailable" in supported and unavail_min >= thresholds.unavailable_nodes_min_count:
        findings.append(
            Finding(
                cluster=cluster,
                scope="cluster",
                resource=cluster,
                classification="capacity_unavailable",
                evidence={
                    "unavailable_or_draining_nodes_min": unavail_min,
                    "nodes_by_state": str(data["nodes_by_state"]),
                },
                explanation=(
                    f"Cluster {cluster} has sustained unavailable_or_draining_nodes_min={unavail_min} "
                    f"(nodes_by_state={data['nodes_by_state']})."
                ),
            )
        )

    # 3. Cluster-level capacity pressure vs. stranded capacity
    pending_min = sustained.get("pending_min")
    if pending_min is None:
        pending_min = 0
    alloc_ratio = data["cpu"].get("allocated_ratio")
    if alloc_ratio is None:
        alloc_ratio = 0.0
    alloc_min = (
        sustained["cpu_allocated_ratio_min"]
        if sustained.get("cpu_allocated_ratio_min") is not None
        else alloc_ratio
    )

    if pending_min >= thresholds.pending_min_count and unavail_min < thresholds.unavailable_nodes_min_count:
        if "capacity_pressure" in supported and alloc_min >= thresholds.pressure_alloc_min:
            findings.append(
                Finding(
                    cluster=cluster,
                    scope="cluster",
                    resource=cluster,
                    classification="capacity_pressure",
                    evidence={
                        "pending_min": pending_min,
                        "cpu_allocated_ratio": alloc_ratio,
                        "cpu_allocated_ratio_min": alloc_min,
                    },
                    explanation=(
                        f"Cluster {cluster} has sustained pending_min={pending_min} with "
                        f"cpu_allocated_ratio={alloc_ratio} (cpu_allocated_ratio_min={alloc_min})."
                    ),
                )
            )
        elif "stranded_capacity" in supported and alloc_ratio < thresholds.stranded_alloc_max:
            idle_total = data["cpu"].get("idle")
            max_idle = data["cpu"].get("max_node_idle")
            if idle_total is not None and idle_total > 0:
                findings.append(
                    Finding(
                        cluster=cluster,
                        scope="cluster",
                        resource=cluster,
                        classification="stranded_capacity",
                        evidence={
                            "pending_min": pending_min,
                            "cpu_allocated_ratio": alloc_ratio,
                            "cpu_idle": idle_total,
                            "max_node_idle": max_idle,
                        },
                        explanation=(
                            f"Cluster {cluster} has pending_min={pending_min} despite cpu_idle={idle_total} "
                            f"(cpu_allocated_ratio={alloc_ratio}, max_node_idle={max_idle})."
                        ),
                    )
                )

    return findings


def _format_summary(findings: list[Finding]) -> str:
    """Format a deterministic template summary from detected findings."""
    if not findings:
        return "All inspected clusters operate within normal thresholds."
    parts = []
    for finding in findings:
        evidence = ", ".join(f"{key}={value}" for key, value in finding.evidence.items())
        detail = f" ({evidence})" if evidence else ""
        parts.append(f"{finding.classification} on {finding.cluster}/{finding.resource}{detail}")
    summary = "Detected anomalies: " + "; ".join(parts) + "."
    return summary if len(summary) <= 1500 else summary[:1497] + "..."


def run_deterministic(
    clusters: list[str] | None = None,
    window_s: int = 300,
    thresholds: Thresholds = Thresholds(),
) -> DiagnosisReport:
    target_clusters = clusters or [c["id"] for c in discover_clusters()]
    all_findings: list[Finding] = []
    for cid in target_clusters:
        all_findings.extend(analyze_cluster(cid, window_s=window_s, thresholds=thresholds))
    summary = _format_summary(all_findings)
    return DiagnosisReport(cross_cluster_summary=summary, summary=summary, findings=all_findings)
