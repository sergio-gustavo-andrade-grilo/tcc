"""The agent loop: LLM -> tool calls -> results -> ... -> submit_diagnosis."""
import argparse
import json

from pydantic import ValidationError

from tcc.llm import LLMClient
from tcc.runlog import append_record
from tcc.tools import TOOLS, run_tool, validate_diagnosis

SYSTEM_PROMPT = """You are a multi-cluster infrastructure diagnostic agent. Inspect all active clusters using the provided tools and submit your final structured diagnosis via `submit_diagnosis`.

Rules:
1. Grounding: Use ONLY numbers returned by the tools. Never invent values, nodes, or clusters. Do not emit recommendations.
2. Scope & Supported Diagnoses: Only emit classifications listed in each cluster's `supported_diagnoses` field. Do not emit `over_provisioned` or `under_provisioned` when `usage` is in `data_quality.missing_series`.
3. Window Persistence: Anomalies must hold across the evaluation window (`window_sustained`), not just instantaneously.
4. Classification Criteria:
   - `over_provisioned` (scope="node", Kubernetes only): `cpu_allocated_ratio >= 0.70` AND `cpu_utilization < 0.25`.
   - `under_provisioned` (scope="node", Kubernetes only): `cpu_utilization >= 0.85` (or `mem_utilization >= 0.85`).
   - `capacity_pressure` (scope="cluster"): `window_sustained.pending_min >= 1` AND cluster CPU is saturated (`cpu.allocated_ratio >= 0.85` or `window_sustained.cpu_allocated_ratio_min >= 0.85`).
   - `stranded_capacity` (scope="cluster"): `window_sustained.pending_min >= 1` AND cluster is NOT saturated (`cpu.allocated_ratio < 0.85`), meaning free CPUs exist across nodes (`cpu.idle >= 2` or total unallocated >= 2) but are fragmented so no single ready node has enough contiguous capacity (`max_node_idle < 2` or `max_node_free < 2`).
   - `capacity_unavailable` (scope="cluster" or "node"): `window_sustained.unavailable_or_draining_nodes_min >= 1` (or `nodes_by_state.unavailable + nodes_by_state.draining >= 1` sustained).
5. Output: Emit ONLY anomalies in `findings`. If no anomaly criteria are met, return `findings: []`. Finish by calling `submit_diagnosis`."""

DEFAULT_TASK = "Inspect every cluster and submit the structured diagnosis."


def run_agent(task: str, llm: LLMClient, tools=TOOLS, run=run_tool, max_steps: int = 8) -> dict:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task}]
    trace, stats_list = [], []
    validation_retried = False

    for step in range(max_steps):
        message, stats = llm.chat(messages, tools)
        stats_list.append(stats)
        messages.append(message)
        calls = message.get("tool_calls") or []

        if not calls:
            if not validation_retried:
                validation_retried = True
                messages.append({
                    "role": "user",
                    "content": "You must finish by calling the `submit_diagnosis` tool with valid JSON arguments.",
                })
                continue
            return {
                "diagnosis": None,
                "report": message.get("content") or "",
                "steps": step + 1,
                "trace": trace,
                "stats": stats_list,
                "error": "agent finished without calling submit_diagnosis",
            }

        for call in calls:
            name = call["function"]["name"]
            raw_args = call["function"].get("arguments") or "{}"

            if name == "submit_diagnosis":
                try:
                    parsed = json.loads(raw_args)
                    report = validate_diagnosis(parsed)
                    diagnosis_dict = report.model_dump()
                    trace.append({"tool": name, "arguments": diagnosis_dict, "result": "accepted"})
                    return {
                        "diagnosis": diagnosis_dict,
                        "report": diagnosis_dict["summary"],
                        "steps": step + 1,
                        "trace": trace,
                        "stats": stats_list,
                        "error": None,
                    }
                except (ValueError, ValidationError) as err:
                    err_msg = json.dumps({"error": f"submit_diagnosis validation failed: {err}"})
                    trace.append({"tool": name, "arguments": raw_args, "result": err_msg})
                    if not validation_retried:
                        validation_retried = True
                        messages.append({"role": "tool", "tool_call_id": call["id"], "content": err_msg})
                        continue
                    return {
                        "diagnosis": None,
                        "report": None,
                        "steps": step + 1,
                        "trace": trace,
                        "stats": stats_list,
                        "error": f"submit_diagnosis validation failed after retry: {err}",
                    }

            try:
                args = json.loads(raw_args)
                result = run(name, args)
            except ValueError:
                args = None
                result = json.dumps({"error": "arguments are not valid JSON"})
            trace.append({"tool": name, "arguments": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})

    return {
        "diagnosis": None,
        "report": None,
        "steps": max_steps,
        "trace": trace,
        "stats": stats_list,
        "error": "max_steps reached",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run diagnostic agent across clusters.")
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--log", default="results/runs.jsonl")
    args = parser.parse_args()

    llm = LLMClient(temperature=0.0)
    outcome = run_agent(args.task, llm)
    if outcome["diagnosis"]:
        print(json.dumps(outcome["diagnosis"], indent=2))
    else:
        print(f"error: {outcome['error']}\n{outcome['report']}")
    print(f"\n({outcome['steps']} steps, {len(outcome['trace'])} tool calls, model={llm.model})")
    append_record(args.log, {"model": llm.model, "task": args.task, **outcome})


if __name__ == "__main__":
    main()