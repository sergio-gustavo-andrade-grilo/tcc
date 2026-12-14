"""Tool definitions (JSON Schema for the LLM) and the dispatcher that runs them.

Diagnostic tools return facts; submit_diagnosis validates and records the final structured output.
"""
import json
import re
from typing import Any

from tcc import baseline
from tcc.adapters import (
    K8S_HISTORY_METRICS,
    SLURM_HISTORY_METRICS,
    SORT_KEYS,
    discover_clusters,
    get_adapter,
)
from tcc.grounding import find_ungrounded_numbers
from tcc.prometheus import PrometheusError, get_eval_time
from tcc.schema import (
    DEFAULT_THRESHOLDS,
    ORCHESTRATOR_DIAGNOSES,
    DiagnosisReport,
    NodeState,
    envelope,
)

_CLUSTER = {"type": "string", "description": "Cluster id, as returned by list_clusters."}
_WINDOW = {"type": "integer", "description": "Evaluation window in seconds.", "default": 300}
RECOMMENDATION_RE = re.compile(
    r"\b(recommend\w*|advise\w*|suggest\w*|should\s+(?:increase|decrease|reduce|scale|add|remove|drain|uncordon|restart|adjust|allocate|consider)|deveria\w*|recomend\w*|sugir\w*)\b",
    re.IGNORECASE,
)
_RECOMMENDATION_RE = RECOMMENDATION_RE


def count_recommendations(texts: list[str]) -> int:
    """Count prescriptive recommendation matches across submitted diagnostic texts."""
    return sum(len(RECOMMENDATION_RE.findall(t)) for t in texts if t)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_clusters",
            "description": "List active clusters with their orchestrator, node count, and supported_diagnoses.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cluster_overview",
            "description": "Nodes by state, CPU/memory metrics (including utilization_vs_allocation_ratio and node allocation spread), workloads by state, queue/unschedulable signals, and window_sustained values for one cluster.",
            "parameters": {
                "type": "object",
                "properties": {"cluster": _CLUSTER, "window_s": _WINDOW},
                "required": ["cluster"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_nodes",
            "description": "List the nodes of one cluster with state and per-node resource numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "cluster": _CLUSTER,
                    "state": {"type": "string", "enum": [s.value for s in NodeState]},
                    "sort_by": {"type": "string", "enum": list(SORT_KEYS), "default": "cpu_allocated_ratio"},
                    "limit": {"type": "integer", "default": 20},
                    "window_s": _WINDOW,
                },
                "required": ["cluster"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_pending_workloads",
            "description": (
                "Inspect pending or blocked workloads for one cluster. In Kubernetes, lists Pending or "
                "error-Waiting pods (name, namespace, phase, reason such as Unschedulable/CrashLoopBackOff/"
                "ImagePullBackOff, and CPU/memory requests). In Slurm, returns job counts by state, "
                "pending reasons, and per-job CPU bounds when available."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cluster": _CLUSTER,
                    "limit": {"type": "integer", "default": 20},
                    "window_s": _WINDOW,
                },
                "required": ["cluster"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_metric_history",
            "description": (
                "Query Prometheus range history (step=15s) over window_s for a cluster or node, "
                "returning min, max, mean, last, and samples. "
                f"Kubernetes metrics: {list(K8S_HISTORY_METRICS)}. "
                f"Slurm metrics: {list(SLURM_HISTORY_METRICS)}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "cluster": _CLUSTER,
                    "metric": {
                        "type": "string",
                        "enum": sorted(set(K8S_HISTORY_METRICS) | set(SLURM_HISTORY_METRICS)),
                        "description": "Metric identifier supported by the cluster's orchestrator.",
                    },
                    "window_s": _WINDOW,
                    "node": {
                        "type": "string",
                        "description": "Optional node id to filter node-scoped metrics.",
                    },
                },
                "required": ["cluster", "metric"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_rule_checks",
            "description": (
                "Run deterministic threshold checks for every supported classification on one cluster "
                "and return whether each rule is met together with the evaluated overview/node values."
            ),
            "parameters": {
                "type": "object",
                "properties": {"cluster": _CLUSTER, "window_s": _WINDOW},
                "required": ["cluster"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_diagnosis",
            "description": "Submit the final structured diagnosis report. Must be called once all clusters have been inspected.",
            "parameters": DiagnosisReport.model_json_schema(),
        },
    },
]


def _list_clusters() -> dict:
    return {"clusters": discover_clusters()}


def _overview(cluster: str, window_s: int = 300) -> dict:
    return get_adapter(cluster).overview(window_s)


def _list_nodes(cluster: str, state: str | None = None, sort_by: str = "cpu_allocated_ratio",
                limit: int = 20, window_s: int = 300) -> dict:
    return get_adapter(cluster).list_nodes(state, sort_by, limit, window_s)


def _list_pending_workloads(cluster: str, limit: int = 20, window_s: int = 300) -> dict:
    return get_adapter(cluster).list_pending_workloads(limit=limit, window_s=window_s)


def _get_metric_history(
    cluster: str,
    metric: str,
    window_s: int = 300,
    node: str | None = None,
) -> dict:
    return get_adapter(cluster).get_metric_history(metric=metric, window_s=window_s, node=node)


def _rule_check_values(
    classification: str,
    ov_data: dict,
    nodes: list[dict],
    missing: set[str],
) -> dict[str, Any]:
    """Extract relevant overview/node telemetry values evaluated for a given rule."""
    cpu = ov_data.get("cpu") or {}
    mem = ov_data.get("memory") or {}
    sustained = ov_data.get("window_sustained") or {}

    if classification == "over_provisioned":
        return {
            "usage_missing": "usage" in missing,
            "nodes": [
                {
                    "id": n["id"],
                    "state": n["state"],
                    "cpu_allocated_ratio": n.get("cpu_allocated_ratio"),
                    "cpu_utilization": n.get("cpu_utilization"),
                }
                for n in nodes
            ],
        }
    if classification == "under_provisioned":
        return {
            "usage_missing": "usage" in missing,
            "nodes": [
                {
                    "id": n["id"],
                    "state": n["state"],
                    "cpu_utilization": n.get("cpu_utilization"),
                    "mem_utilization": n.get("mem_utilization"),
                }
                for n in nodes
            ],
        }
    if classification == "capacity_unavailable":
        return {
            "unavailable_or_draining_nodes_min": sustained.get("unavailable_or_draining_nodes_min"),
            "nodes_by_state": ov_data.get("nodes_by_state"),
        }
    if classification == "capacity_pressure":
        return {
            "pending_min": sustained.get("pending_min"),
            "cpu_allocated_ratio": cpu.get("allocated_ratio"),
            "cpu_allocated_ratio_min": sustained.get("cpu_allocated_ratio_min"),
            "unavailable_or_draining_nodes_min": sustained.get("unavailable_or_draining_nodes_min"),
        }
    if classification == "stranded_capacity":
        return {
            "pending_min": sustained.get("pending_min"),
            "cpu_allocated_ratio": cpu.get("allocated_ratio"),
            "cpu_idle": cpu.get("idle"),
            "max_node_idle": cpu.get("max_node_idle"),
            "max_node_free_cpu_cores": cpu.get("max_node_free_cpu_cores"),
            "max_node_free_mem_bytes": mem.get("max_node_free_mem_bytes"),
            "unavailable_or_draining_nodes_min": sustained.get("unavailable_or_draining_nodes_min"),
        }
    return {}


def run_rule_checks(cluster: str, window_s: int = 300) -> dict:
    """Run baseline deterministic rules for each supported classification of a cluster."""
    adapter = get_adapter(cluster)
    ov_env = adapter.overview(window_s=window_s)
    ov_data = ov_env["data"]
    missing = list(ov_env["data_quality"]["missing_series"])
    orchestrator = ov_data["orchestrator"]
    supported = ov_data.get("supported_diagnoses") or ORCHESTRATOR_DIAGNOSES[orchestrator]

    nodes_env = adapter.list_nodes(window_s=window_s, limit=100)
    missing.extend(nodes_env["data_quality"]["missing_series"])
    missing_set = set(missing)
    nodes = nodes_env["data"]["nodes"]

    findings = baseline.analyze_cluster(cluster, window_s=window_s, thresholds=DEFAULT_THRESHOLDS)
    by_class: dict[str, list[dict]] = {}
    for finding in findings:
        by_class.setdefault(finding.classification, []).append(finding.model_dump())

    checks = []
    for classification in supported:
        matching = by_class.get(classification, [])
        checks.append({
            "classification": classification,
            "met": bool(matching),
            "findings": matching,
            "values": _rule_check_values(classification, ov_data, nodes, missing_set),
        })

    eval_time = getattr(adapter, "eval_time", None)
    if eval_time is None:
        eval_time = get_eval_time()
    return envelope(
        cluster,
        window_s,
        {"orchestrator": orchestrator, "checks": checks},
        missing,
        eval_time=eval_time,
    )


def _check_no_recommendations(report: DiagnosisReport) -> None:
    fields_to_check: list[tuple[str, str]] = [
        ("cross_cluster_summary", report.cross_cluster_summary),
    ]
    if report.summary and report.summary != report.cross_cluster_summary:
        fields_to_check.append(("summary", report.summary))
    for idx, finding in enumerate(report.findings):
        fields_to_check.append((f"findings[{idx}].explanation", finding.explanation))
    for idx, obs in enumerate(report.observations):
        fields_to_check.append((f"observations[{idx}].text", obs.text))

    for field_name, text in fields_to_check:
        match = _RECOMMENDATION_RE.search(text)
        if match:
            raise ValueError(
                f"prescriptive recommendation '{match.group(0)}' detected in {field_name}; "
                "report only observed facts and causes without prescribing actions"
            )


def _check_text_grounding(report: DiagnosisReport, tool_outputs: list[Any]) -> None:
    issues: list[str] = []
    for idx, finding in enumerate(report.findings):
        ungrounded = find_ungrounded_numbers(finding.explanation, tool_outputs)
        if ungrounded:
            issues.append(f"findings[{idx}].explanation: {ungrounded}")
    for idx, obs in enumerate(report.observations):
        ungrounded = find_ungrounded_numbers(obs.text, tool_outputs)
        if ungrounded:
            issues.append(f"observations[{idx}].text: {ungrounded}")
    if issues:
        raise ValueError(
            "ungrounded numbers found that do not appear in any diagnostic tool output ("
            + "; ".join(issues)
            + "); cite only exact numbers returned by the tools"
        )


def validate_diagnosis(
    args: dict,
    supported_by_cluster: dict[str, set[str] | list[str]] | None = None,
    tool_outputs: list[Any] | None = None,
) -> DiagnosisReport:
    """Validate structured diagnosis schema, recommendations, numeric grounding, and resource scope."""
    report = DiagnosisReport.model_validate(args)
    _check_no_recommendations(report)

    allowed_map: dict[str, set[str]] | None = None
    if supported_by_cluster is not None:
        allowed_map = {k: set(v) for k, v in supported_by_cluster.items()}
    elif report.findings:
        try:
            clusters = discover_clusters()
        except PrometheusError as error:
            raise ValueError(f"cannot verify supported_diagnoses for cluster: {error}") from error
        allowed_map = {c["id"]: set(c["supported_diagnoses"]) for c in clusters}

    if allowed_map is not None:
        for obs in report.observations:
            if obs.cluster not in allowed_map:
                raise ValueError(
                    f"unknown cluster '{obs.cluster}' in observations; known clusters: {sorted(allowed_map)}"
                )

    nodes_by_cluster: dict[str, list[str]] = {}
    for finding in report.findings:
        assert allowed_map is not None
        allowed = allowed_map.get(finding.cluster)
        if allowed is None:
            raise ValueError(
                f"unknown cluster '{finding.cluster}'; known clusters: {sorted(allowed_map)}"
            )
        if finding.classification not in allowed:
            raise ValueError(
                f"classification '{finding.classification}' is not supported by cluster "
                f"'{finding.cluster}' (supported: {sorted(allowed)})"
            )
        if finding.scope == "cluster":
            if finding.resource != finding.cluster:
                raise ValueError(
                    f"finding with scope='cluster' must have resource='{finding.cluster}', "
                    f"got '{finding.resource}'"
                )
        elif finding.scope == "node":
            if finding.cluster not in nodes_by_cluster:
                try:
                    nodes_env = get_adapter(finding.cluster).list_nodes(limit=1000)
                except PrometheusError as error:
                    raise ValueError(
                        f"cannot verify nodes for cluster '{finding.cluster}': {error}"
                    ) from error
                nodes_by_cluster[finding.cluster] = sorted(
                    n["id"] for n in (nodes_env.get("data") or {}).get("nodes") or []
                )
            known_nodes = nodes_by_cluster[finding.cluster]
            if finding.resource not in known_nodes:
                raise ValueError(
                    f"unknown node '{finding.resource}' for cluster '{finding.cluster}'; "
                    f"known nodes: {known_nodes}"
                )

    if tool_outputs is not None:
        _check_text_grounding(report, tool_outputs)
    return report


_DISPATCH = {
    "list_clusters": _list_clusters,
    "get_cluster_overview": _overview,
    "list_nodes": _list_nodes,
    "list_pending_workloads": _list_pending_workloads,
    "get_metric_history": _get_metric_history,
    "run_rule_checks": run_rule_checks,
}


TOOLS_NO_INV = [
    t for t in TOOLS
    if t["function"]["name"] not in {"list_pending_workloads", "get_metric_history"}
]


def run_tool(name: str, args: dict) -> str:
    """Runs a read-only tool and always returns a JSON string, errors included."""
    function = _DISPATCH.get(name)
    if function is None:
        return json.dumps({"error": f"unknown tool: {name}"})
    try:
        return json.dumps(function(**(args or {})))
    except (PrometheusError, ValueError, TypeError) as error:
        return json.dumps({"error": str(error)})