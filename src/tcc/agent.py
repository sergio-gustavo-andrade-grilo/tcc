"""The agent loop: LLM -> tool calls -> results -> ... -> submit_diagnosis."""
import argparse
import json

from pydantic import ValidationError

from tcc.llm import LLMClient, LLMError
from tcc.runlog import append_record, reproducibility_metadata
from tcc.schema import ORCHESTRATOR_DIAGNOSES, Thresholds
from tcc.tools import TOOLS, run_tool, validate_diagnosis


def build_system_prompt(
    thresholds: Thresholds = Thresholds(),
    include_workload_diagnostics: bool = True,
) -> str:
    del thresholds  # Thresholds are evaluated inside run_rule_checks, not hardcoded in the prompt.
    wdiag_step = (
        " Always call `get_workload_diagnostics(cluster)` on every inspected cluster "
        "(in addition to checking pending/failed workloads) so recent Warning events or "
        "silent workload/job failures and error logs are not missed."
        if include_workload_diagnostics
        else ""
    )
    wdiag_cite = ", `get_workload_diagnostics`" if include_workload_diagnostics else ""
    return f"""You are a multi-cluster infrastructure diagnostic agent. If the task specifies particular cluster(s), inspect ONLY those clusters; otherwise, inspect all active clusters returned by `list_clusters`. Submit your final structured diagnosis via `submit_diagnosis`.

Workflow & Rules:
1. Discover & Run Rule Checks: Call `list_clusters` to discover active clusters and their `supported_diagnoses`, then call `run_rule_checks(cluster, window_s)` for each inspected cluster to evaluate deterministic candidate rules for its supported classifications.
2. Targeted Investigation & Override (Be Concise with Tool Calls): Inspect raw telemetry using `get_cluster_overview` and `list_nodes` to confirm or discard each candidate returned by `run_rule_checks`. Be selective with investigation tools so you finish well within the step budget: call `list_pending_workloads` ONLY when `workloads_by_state.pending > 0`, `unschedulable_pods > 0`, or `held > 0`; call `get_metric_history` ONLY on specific metrics where you need to verify temporal persistence/transience or when `workloads_by_state.failed > 0` (`metric='failed_jobs'`). Never exhaustively poll all metrics on healthy clusters.{wdiag_step} You may override `run_rule_checks` (confirming an omitted anomaly or discarding a false positive) whenever the underlying telemetry evidence shows another cause.
3. Out-of-Taxonomy Observations: Record real operational anomalies outside the 5 classification types (`over_provisioned`, `under_provisioned`, `capacity_pressure`, `stranded_capacity`, `capacity_unavailable`) in `observations` (with `cluster`, `text`, and `evidence`), such as failed workload bursts, `CrashLoopBackOff`/`ImagePullBackOff` pods, cordoned/unschedulable nodes, or unexpected missing telemetry. Note that Slurm natively exposes resource allocation rather than effective usage, so never report missing effective-usage series in Slurm as an anomaly or observation.
4. Grounded Explanations & Cross-Cluster Synthesis:
   - Emit ONLY confirmed anomalies in `findings` (or `findings: []` when no anomaly criteria are met).
   - For each finding, write a concise `explanation` (1 to 3 factual sentences) explaining the observed cause grounded in `evidence`.
   - Write `cross_cluster_summary` (up to 1500 characters) synthesizing the comparative state across all inspected clusters, detected anomalies, affected resources, observations, and evidence-based causes. When a cluster is healthy, describe its state plainly without listing internal classification names.
   - Cite ONLY numbers explicitly returned by the diagnostic tools (`run_rule_checks`, `get_cluster_overview`, `list_nodes`, `list_pending_workloads`, `get_metric_history`{wdiag_cite}, `list_clusters`). Never invent or extrapolate numbers.
   - Never emit remediation recommendations or prescriptive advice (no "recommend", "suggest", "advise", "should increase/scale/drain/...", etc.). Report only observed facts and causes, and finish by calling `submit_diagnosis`."""


SYSTEM_PROMPT = build_system_prompt(Thresholds())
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
    elif tool_name == "run_rule_checks":
        cid = payload.get("cluster")
        orch = (payload.get("data") or {}).get("orchestrator")
        if isinstance(cid, str) and orch in ORCHESTRATOR_DIAGNOSES:
            observed[cid] = ORCHESTRATOR_DIAGNOSES[orch]


def run_agent(
    task: str,
    llm: LLMClient,
    tools=TOOLS,
    run=run_tool,
    max_steps: int = 18,
    thresholds: Thresholds = Thresholds(),
) -> dict:
    has_wdiag = any(
        isinstance(t, dict) and (t.get("function") or {}).get("name") == "get_workload_diagnostics"
        for t in (tools or [])
    )
    system_prompt = (
        SYSTEM_PROMPT
        if thresholds == Thresholds() and has_wdiag
        else build_system_prompt(thresholds, include_workload_diagnostics=has_wdiag)
    )
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": task}]
    trace: list[dict] = []
    stats_list: list[dict] = []
    observed_diagnoses: dict[str, list[str]] = {}
    tool_outputs: list[dict | str] = []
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
                        tool_outputs=tool_outputs,
                    )
                    diagnosis_dict = report.model_dump()
                    trace.append({"tool": name, "arguments": diagnosis_dict, "result": "accepted"})
                    return _outcome(
                        diagnosis_dict,
                        diagnosis_dict["cross_cluster_summary"],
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
            try:
                tool_outputs.append(json.loads(result))
            except (TypeError, ValueError):
                tool_outputs.append(result)
            trace.append({"tool": name, "arguments": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": call_id, "content": result})

    return _outcome(None, None, max_steps, trace, stats_list, "max_steps reached")


def format_diagnosis_report(diagnosis: dict) -> str:
    """Format a validated DiagnosisReport dictionary for terminal output."""
    summary_text = (
        diagnosis.get("cross_cluster_summary")
        or diagnosis.get("summary")
        or "(empty summary)"
    )
    lines = [
        "=== Diagnostic Report ===",
        "",
        "Summary:",
        summary_text,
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
            explanation = finding.get("explanation")
            evidence = finding.get("evidence") or {}
            lines.append(f"  {idx}. [{cluster}] {classification} ({scope}={resource})")
            if explanation:
                lines.append(f"     Explanation: {explanation}")
            if evidence:
                ev_str = ", ".join(f"{k}={v}" for k, v in evidence.items())
                lines.append(f"     Evidence: {ev_str}")
    observations = diagnosis.get("observations") or []
    if observations:
        lines.append("")
        lines.append(f"Observations ({len(observations)}):")
        for idx, obs in enumerate(observations, start=1):
            lines.append(f"  {idx}. [{obs.get('cluster', 'unknown')}] {obs.get('text', '')}")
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
