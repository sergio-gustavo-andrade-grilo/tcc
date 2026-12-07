"""Tool definitions (JSON Schema for the LLM) and the dispatcher that runs them.

Diagnostic tools return facts; submit_diagnosis validates and records the final structured output.
"""
import json

from tcc.adapters import SORT_KEYS, discover_clusters, get_adapter
from tcc.prometheus import PrometheusError
from tcc.schema import DiagnosisReport, NodeState

_CLUSTER = {"type": "string", "description": "Cluster id, as returned by list_clusters."}
_WINDOW = {"type": "integer", "description": "Evaluation window in seconds.", "default": 300}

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


def validate_diagnosis(
    args: dict,
    supported_by_cluster: dict[str, set[str] | list[str]] | None = None,
) -> DiagnosisReport:
    """Validate structured diagnosis schema, per-cluster classifications, and resource scope."""
    report = DiagnosisReport.model_validate(args)
    if not report.findings:
        return report

    if supported_by_cluster is None:
        try:
            clusters = discover_clusters()
        except PrometheusError as error:
            raise ValueError(f"cannot verify supported_diagnoses for cluster: {error}") from error
        allowed_map = {c["id"]: set(c["supported_diagnoses"]) for c in clusters}
    else:
        allowed_map = {k: set(v) for k, v in supported_by_cluster.items()}

    nodes_by_cluster: dict[str, list[str]] = {}
    for finding in report.findings:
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
    return report


_DISPATCH = {
    "list_clusters": _list_clusters,
    "get_cluster_overview": _overview,
    "list_nodes": _list_nodes,
}


def run_tool(name: str, args: dict) -> str:
    """Runs a read-only tool and always returns a JSON string, errors included."""
    function = _DISPATCH.get(name)
    if function is None:
        return json.dumps({"error": f"unknown tool: {name}"})
    try:
        return json.dumps(function(**(args or {})))
    except (PrometheusError, ValueError, TypeError) as error:
        return json.dumps({"error": str(error)})