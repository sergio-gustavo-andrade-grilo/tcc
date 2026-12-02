"""Deterministic rule-based analyzer operating on the common adapter schema.

Serves as the non-LLM baseline arm in the evaluation harness.
"""
from tcc.adapters import discover_clusters, get_adapter
from tcc.schema import DiagnosisReport, Finding


def analyze_cluster(cluster: str, window_s: int = 300) -> list[Finding]:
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
                and cpu_alloc >= 0.70
                and cpu_util < 0.25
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
                    )
                )

            if "under_provisioned" in supported and (
                (cpu_util is not None and cpu_util >= 0.85)
                or (mem_util is not None and mem_util >= 0.85)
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
                    )
                )

    # 2. Cluster-level unavailable / draining capacity
    if "capacity_unavailable" in supported:
        unavail_min = sustained.get("unavailable_or_draining_nodes_min", 0)
        if unavail_min >= 1:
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
                )
            )

    # 3. Cluster-level capacity pressure vs. stranded capacity
    pending_min = sustained.get("pending_min", 0)
    alloc_ratio = data["cpu"].get("allocated_ratio") or 0.0
    alloc_min = sustained.get("cpu_allocated_ratio_min") or alloc_ratio

    if pending_min >= 1:
        if "capacity_pressure" in supported and (alloc_ratio >= 0.85 or alloc_min >= 0.85):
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
                )
            )
        elif "stranded_capacity" in supported and alloc_ratio < 0.85:
            idle_total = data["cpu"].get("idle")
            if idle_total is None:
                cap = data["cpu"].get("capacity") or 0.0
                idle_total = cap * (1.0 - alloc_ratio)
            max_idle = data["cpu"].get("max_node_idle", data["cpu"].get("max_node_free", 0.0))
            if idle_total >= 2 and max_idle < 2:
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
                    )
                )

    return findings


def run_deterministic(clusters: list[str] | None = None, window_s: int = 300) -> DiagnosisReport:
    target_clusters = clusters or [c["id"] for c in discover_clusters()]
    all_findings: list[Finding] = []
    for cid in target_clusters:
        all_findings.extend(analyze_cluster(cid, window_s=window_s))
    summary = (
        f"Detected {len(all_findings)} anomalies across {len(target_clusters)} cluster(s)."
        if all_findings
        else f"No sustained anomalies detected across {len(target_clusters)} cluster(s)."
    )
    return DiagnosisReport(findings=all_findings, summary=summary)