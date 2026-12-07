"""The agent loop: LLM -> tool calls -> results -> ... -> submit_diagnosis."""
import argparse
import json

from pydantic import ValidationError

from tcc.llm import LLMClient, LLMError
from tcc.runlog import append_record, reproducibility_metadata
from tcc.schema import DEFAULT_THRESHOLDS, Thresholds
from tcc.tools import TOOLS, run_tool, validate_diagnosis


def build_system_prompt(thresholds: Thresholds = DEFAULT_THRESHOLDS) -> str:
    t = thresholds
    return f"""You are a multi-cluster infrastructure diagnostic agent. If the task specifies particular cluster(s), inspect ONLY those clusters; otherwise, inspect all active clusters returned by `list_clusters`. Submit your final structured diagnosis via `submit_diagnosis`.

Rules:
1. Grounding: Use ONLY numbers returned by the tools. Never invent values, nodes, or clusters. Do not emit remediation recommendations.
2. Scope & Supported Diagnoses: Only emit classifications listed in each cluster's `supported_diagnoses` field. Do not emit `over_provisioned` or `under_provisioned` when `usage` is in `data_quality.missing_series`.
3. Node-Level Inspection: Whenever a cluster's `supported_diagnoses` includes node-scoped classifications (`over_provisioned`, `under_provisioned`), OR when there are pending workloads (`workloads_by_state.pending > 0` or `unschedulable_pods > 0`) and `stranded_capacity` is in `supported_diagnoses`, ALWAYS call `list_nodes` for that cluster even if cluster-level averages appear healthy.
4. Window Persistence: Anomalies must hold across the evaluation window (`window_sustained`), not just instantaneously.
5. Classification Criteria:
   - `over_provisioned` (scope="node", Kubernetes only): `cpu_allocated_ratio >= {t.over_provisioned_alloc_min:.2f}` AND `cpu_utilization < {t.over_provisioned_util_max:.2f}`.
   - `under_provisioned` (scope="node", Kubernetes only): `cpu_utilization >= {t.under_provisioned_util_min:.2f}` (or `mem_utilization >= {t.under_provisioned_util_min:.2f}`).
   - `capacity_pressure` (scope="cluster"): sustained `window_sustained.pending_min >= {t.pending_min}` AND `cpu.allocated_ratio >= {t.capacity_pressure_alloc_min:.2f}` (using `window_sustained.cpu_allocated_ratio_min >= {t.capacity_pressure_alloc_min:.2f}` when present) AND no unavailable or draining nodes (`window_sustained.unavailable_or_draining_nodes_min < {t.unavailable_nodes_min}` when present). Mutually exclusive with `stranded_capacity`.
   - `stranded_capacity` (scope="cluster"): sustained `window_sustained.pending_min >= {t.pending_min}` ONLY when `cpu.allocated_ratio < {t.capacity_pressure_alloc_min:.2f}` AND `cpu.idle > 0` (known, not null) AND no unavailable or draining nodes (`window_sustained.unavailable_or_draining_nodes_min < {t.unavailable_nodes_min}` when present). In Kubernetes, this occurs when there are pending pods (`workloads_by_state.pending > 0` or `unschedulable_pods > 0`), the cluster has sufficient aggregate free capacity, yet no single ready node has enough contiguous free capacity (`cpu.max_node_free_cpu_cores` / `memory.max_node_free_mem_bytes`) to schedule the workload. Mutually exclusive with `capacity_pressure`: never classify as `stranded_capacity` if `cpu.allocated_ratio >= {t.capacity_pressure_alloc_min:.2f}`, even if `cpu.idle > 0`. Report `cpu.idle` and `cpu.max_node_idle` (plus `max_node_free_cpu_cores` / `max_node_free_mem_bytes` when present) in `evidence` as diagnostic context.
   - `capacity_unavailable` (scope="cluster", Slurm only): triggers whenever `window_sustained.unavailable_or_draining_nodes_min >= {t.unavailable_nodes_min}` (or `nodes_by_state.unavailable + nodes_by_state.draining >= {t.unavailable_nodes_min}` sustained) regardless of `pending_min` (do NOT require pending jobs for `capacity_unavailable`, even when `pending_min == 0`).
6. Pre-Submission Verification: Before calling `submit_diagnosis`, explicitly check every condition and numeric threshold of all 5 supported anomaly classifications (`over_provisioned`, `under_provisioned`, `capacity_pressure`, `stranded_capacity`, `capacity_unavailable`) against the exact values returned by the tools for each inspected cluster and ready node (e.g., verify both `cpu_utilization >= {t.under_provisioned_util_min:.2f}` OR `mem_utilization >= {t.under_provisioned_util_min:.2f}`, and all compound conditions separating `capacity_pressure`, `stranded_capacity`, and `capacity_unavailable`). Do not omit a finding when its criteria are met, and do not emit one when any required condition fails.
7. Output: Emit ONLY anomalies in `findings` (or `findings: []` if no anomaly criteria are met). Write `summary` (up to 1500 characters) in clear, direct natural language for an infrastructure engineer explaining: (a) the status of each inspected cluster, (b) detected anomalies and affected resources, and (c) the probable root cause grounded in observed metrics (such as `utilization_vs_allocation_ratio`, `min_node_cpu_allocated`/`max_node_cpu_allocated`), node states, and queue/pending signals (`pending_reasons`, `unschedulable_pods`) — without suggesting remediation actions. When a cluster is healthy, describe its state plainly without listing internal classification names (such as `over_provisioned` or `stranded_capacity`), and never report missing effective-usage series in Slurm as a problem or anomaly (Slurm exposes resource allocation rather than effective usage). Finish by calling `submit_diagnosis`."""


SYSTEM_PROMPT = build_system_prompt(DEFAULT_THRESHOLDS)
DEFAULT_TASK = "Inspect every cluster and submit the structured diagnosis."


def _clean_validation_error(err: Exception) -> str:
    """Strip verbose Pydantic doc URLs from validation error feedback."""
    lines = [
        line
        for line in str(err).splitlines()
        if not line.strip().startswith("For further information visit https://errors.pydantic.dev/")
    ]
    return "\n".join(lines).strip()


def _outcome(
    diagnosis: dict | None,
    report: str | None,
    steps: int,
    trace: list[dict],
    stats: list[dict],
    error: str | None,
) -> dict:
    return {
        "diagnosis": diagnosis,
        "report": report,
        "steps": steps,
        "trace": trace,
        "stats": stats,
        "error": error,
    }


def _record_observed_diagnoses(observed: dict[str, list[str]], tool_name: str, result_json: str) -> None:
    try:
        payload = json.loads(result_json)
    except (TypeError, ValueError):
        return
    if not isinstance(payload, dict) or "error" in payload:
        return

    if tool_name == "list_clusters":
        for cluster in payload.get("clusters") or []:
            cid = cluster.get("id")
            supported = cluster.get("supported_diagnoses")
            if isinstance(cid, str) and isinstance(supported, list):
                observed[cid] = supported
    elif tool_name == "get_cluster_overview":
        cid = payload.get("cluster")
        supported = (payload.get("data") or {}).get("supported_diagnoses")
        if isinstance(cid, str) and isinstance(supported, list):
            observed[cid] = supported


def run_agent(
    task: str,
    llm: LLMClient,
    tools=TOOLS,
    run=run_tool,
    max_steps: int = 8,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
) -> dict:
    system_prompt = SYSTEM_PROMPT if thresholds == DEFAULT_THRESHOLDS else build_system_prompt(thresholds)
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": task}]
    trace: list[dict] = []
    stats_list: list[dict] = []
    observed_diagnoses: dict[str, list[str]] = {}
    no_tool_retried = False
    validation_retried = False

    for step in range(max_steps):
        try:
            message, stats = llm.chat(messages, tools)
        except LLMError as error:
            return _outcome(None, None, step + 1, trace, stats_list, f"llm error: {error}")

        stats_list.append(stats)
        messages.append(message)
        calls = message.get("tool_calls") or []

        if not calls:
            if not no_tool_retried:
                no_tool_retried = True
                messages.append({
                    "role": "user",
                    "content": "You must finish by calling the `submit_diagnosis` tool with valid JSON arguments.",
                })
                continue
            return _outcome(
                None,
                message.get("content") or "",
                step + 1,
                trace,
                stats_list,
                "agent finished without calling submit_diagnosis",
            )

        for call in calls:
            call_id = call.get("id", "")
            name = call["function"]["name"]
            raw_args = call["function"].get("arguments") or "{}"

            if name == "submit_diagnosis":
                try:
                    parsed = json.loads(raw_args)
                    report = validate_diagnosis(
                        parsed,
                        supported_by_cluster=observed_diagnoses or None,
                    )
                    diagnosis_dict = report.model_dump()
                    trace.append({"tool": name, "arguments": diagnosis_dict, "result": "accepted"})
                    return _outcome(
                        diagnosis_dict,
                        diagnosis_dict["summary"],
                        step + 1,
                        trace,
                        stats_list,
                        None,
                    )
                except (ValueError, ValidationError) as err:
                    clean_err = _clean_validation_error(err)
                    err_msg = json.dumps({"error": f"submit_diagnosis validation failed: {clean_err}"})
                    trace.append({"tool": name, "arguments": raw_args, "result": err_msg})
                    if not validation_retried:
                        validation_retried = True
                        messages.append({"role": "tool", "tool_call_id": call_id, "content": err_msg})
                        continue
                    return _outcome(
                        None,
                        None,
                        step + 1,
                        trace,
                        stats_list,
                        f"submit_diagnosis validation failed after retry: {clean_err}",
                    )

            try:
                args = json.loads(raw_args)
                result = run(name, args)
            except ValueError:
                args = None
                result = json.dumps({"error": "arguments are not valid JSON"})
            _record_observed_diagnoses(observed_diagnoses, name, result)
            trace.append({"tool": name, "arguments": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": call_id, "content": result})

    return _outcome(None, None, max_steps, trace, stats_list, "max_steps reached")


def format_diagnosis_report(diagnosis: dict) -> str:
    """Format a validated DiagnosisReport dictionary for terminal output."""
    lines = [
        "=== Diagnostic Report ===",
        "",
        "Summary:",
        diagnosis.get("summary") or "(empty summary)",
        "",
    ]
    findings = diagnosis.get("findings") or []
    lines.append(f"Findings ({len(findings)}):")
    if not findings:
        lines.append("  No sustained anomalies detected.")
    else:
        for idx, finding in enumerate(findings, start=1):
            cluster = finding.get("cluster", "unknown")
            scope = finding.get("scope", "unknown")
            resource = finding.get("resource", "unknown")
            classification = finding.get("classification", "unknown")
            evidence = finding.get("evidence") or {}
            lines.append(f"  {idx}. [{cluster}] {classification} ({scope}={resource})")
            if evidence:
                ev_str = ", ".join(f"{k}={v}" for k, v in evidence.items())
                lines.append(f"     Evidence: {ev_str}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run diagnostic agent across clusters.")
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--log", default="results/runs.jsonl")
    args = parser.parse_args()

    llm = LLMClient(temperature=0.0)
    outcome = run_agent(args.task, llm)
    if outcome["diagnosis"]:
        print(format_diagnosis_report(outcome["diagnosis"]))
    else:
        print(f"error: {outcome['error']}")
        if outcome["report"]:
            print(outcome["report"])
    print(f"\n({outcome['steps']} steps, {len(outcome['trace'])} tool calls, model={llm.model})")
    repro = reproducibility_metadata(model=llm.model, prompt=SYSTEM_PROMPT)
    retries = sum(s.get("retries") or 0 for s in outcome["stats"])
    append_record(args.log, {**repro, "task": args.task, "retries": retries, **outcome})


if __name__ == "__main__":
    main()
