import json
import subprocess

from tcc import tools as tools_mod
from tcc.agent import build_system_prompt, run_agent
from tcc.grounding import check_numeric_grounding
from tcc.tools import (
    TOOLS,
    TOOLS_NO_INV,
    _parse_k8s_warning_events,
    _parse_scontrol_jobs,
    get_workload_diagnostics,
    run_tool,
    validate_diagnosis,
)


def test_parse_k8s_warning_events_filters_orders_and_limits():
    raw = json.dumps({
        "items": [
            {
                "type": "Normal",
                "reason": "Scheduled",
                "message": "Successfully assigned default/p1 to kwok-node-1",
                "lastTimestamp": "2026-12-14T00:00:01Z",
                "involvedObject": {"namespace": "default", "kind": "Pod", "name": "p1"},
                "count": 1,
            },
            {
                "type": "Warning",
                "reason": "FailedScheduling",
                "message": "0/1 nodes are available: 1 node(s) had untolerated taint {dedicated: gpu}.",
                "eventTime": "2026-12-14T00:00:02Z",
                "involvedObject": {"namespace": "ml", "kind": "Pod", "name": "gpu-job"},
                "series": {"count": 4},
            },
            {
                "type": "Warning",
                "reason": "Failed",
                "message": 'Failed to pull image "registry.local/ml-worker:broken-sha": rpc error: manifest unknown',
                "lastTimestamp": "2026-12-14T00:00:05Z",
                "involvedObject": {"namespace": "default", "kind": "Pod", "name": "ml-worker"},
                "count": 3,
            },
        ]
    })

    events, total = _parse_k8s_warning_events(raw, limit=1)
    assert total == 2
    assert len(events) == 1
    assert events[0] == {
        "namespace": "default",
        "kind": "Pod",
        "name": "ml-worker",
        "reason": "Failed",
        "message": 'Failed to pull image "registry.local/ml-worker:broken-sha": rpc error: manifest unknown',
        "count": 3,
    }

    all_events, total_all = _parse_k8s_warning_events(raw, limit=10)
    assert total_all == 2
    assert [e["reason"] for e in all_events] == ["Failed", "FailedScheduling"]
    assert all_events[1]["namespace"] == "ml"
    assert all_events[1]["count"] == 4


def test_get_workload_diagnostics_kubernetes_and_fallback(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({
                "items": [{
                    "type": "Warning",
                    "reason": "FailedScheduling",
                    "message": "untolerated taint {dedicated: gpu}",
                    "lastTimestamp": "2026-12-14T00:00:10Z",
                    "involvedObject": {"namespace": "default", "kind": "Pod", "name": "tainted-pending-pod"},
                    "count": 2,
                }]
            }),
            stderr="",
        )

    monkeypatch.setattr(tools_mod.subprocess, "run", fake_run)
    res = get_workload_diagnostics("tcc-a", limit=5)
    assert calls[0][:4] == ["kubectl", "--context", "kwok-tcc-a", "get"]
    assert res["cluster"] == "tcc-a"
    assert res["data"]["orchestrator"] == "kubernetes"
    assert res["data"]["events"][0]["reason"] == "FailedScheduling"

    def timeout_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, timeout=5)

    monkeypatch.setattr(tools_mod.subprocess, "run", timeout_run)
    fallback = get_workload_diagnostics("tcc-b")
    assert fallback["data"]["events"] == []
    assert "note" in fallback["data"]


def test_parse_scontrol_jobs_and_read_log_tail(monkeypatch):
    scontrol_out = "\n".join([
        (
            "JobId=2340 JobName=wrap UserId=root(0) JobState=FAILED Reason=NonZeroExitCode "
            "ExitCode=1:0 NumCPUs=1 BatchHost=compute-1 "
            "SubmitLine=sbatch -o /app/slurm-oom.out --wrap echo err; sleep 45; exit 1 "
            "WorkDir=/app StdErr= StdIn=/dev/null StdOut=/app/slurm-oom.out"
        ),
        (
            "JobId=2341 JobName=big-job UserId=root(0) JobState=PENDING Reason=PartitionNodeLimit "
            "ExitCode=0:0 NumCPUs=9 StdOut=/dev/null"
        ),
        (
            "JobId=2339 JobName=done-job UserId=root(0) JobState=COMPLETED Reason=None "
            "ExitCode=0:0 NumCPUs=1 StdOut=/app/done.out"
        ),
    ])

    jobs, total = _parse_scontrol_jobs(scontrol_out, limit=10)
    assert total == 2
    assert jobs[0]["job_id"] == 2341
    assert jobs[0]["state"] == "PENDING"
    assert jobs[0]["reason"] == "PartitionNodeLimit"
    assert jobs[0]["num_cpus"] == 9
    assert jobs[1]["job_id"] == 2340
    assert jobs[1]["state"] == "FAILED"
    assert jobs[1]["exit_code"] == "1:0"
    assert jobs[1]["stdout_path"] == "/app/slurm-oom.out"

    oom_log = "RuntimeError: CUDA out of memory. Tried to allocate 24.00 GiB\n"

    def fake_run(cmd, **kwargs):
        if cmd[:4] == ["docker", "exec", "slurm-controller-1", "scontrol"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=scontrol_out, stderr="")
        if cmd[:5] == ["docker", "exec", "slurm-controller-1", "tail", "-c"]:
            assert cmd[5] == "1500"
            assert cmd[6] == "/app/slurm-oom.out"
            return subprocess.CompletedProcess(cmd, 0, stdout=oom_log, stderr="")
        raise AssertionError(f"unexpected cmd: {cmd}")

    monkeypatch.setattr(tools_mod.subprocess, "run", fake_run)
    diag = get_workload_diagnostics("hpc-1", limit=10)
    assert diag["data"]["orchestrator"] == "slurm"
    assert len(diag["data"]["jobs"]) == 2
    assert "log_tail" not in diag["data"]["jobs"][0]  # PENDING job
    assert diag["data"]["jobs"][1]["log_tail"] == oom_log
    assert "_batch_host" not in diag["data"]["jobs"][1]


def test_workload_diagnostics_arm_exposure_and_grounding():
    full_names = {t["function"]["name"] for t in TOOLS}
    no_inv_names = {t["function"]["name"] for t in TOOLS_NO_INV}
    assert "get_workload_diagnostics" in full_names
    assert "get_workload_diagnostics" not in no_inv_names

    no_inv_prompt = build_system_prompt(include_workload_diagnostics=False)
    assert "get_workload_diagnostics" in build_system_prompt(include_workload_diagnostics=True)
    assert "get_workload_diagnostics" not in no_inv_prompt
    assert "list_pending_workloads" not in no_inv_prompt
    assert "get_metric_history" not in no_inv_prompt
    for allowed_name in ("list_clusters", "get_cluster_overview", "list_nodes", "run_rule_checks", "submit_diagnosis"):
        assert allowed_name in no_inv_prompt

    disallowed = json.loads(
        run_tool("get_metric_history", {"cluster": "tcc-a", "metric": "cpu_idle"}, allowed_tools=no_inv_names)
    )
    assert "error" in disallowed and "not allowed" in disallowed["error"]

    unknown = json.loads(run_tool("get_workload_diagnostics", {"cluster": "unknown-cluster"}))
    assert "error" in unknown

    tool_output = {
        "cluster": "hpc-1",
        "data": {
            "orchestrator": "slurm",
            "jobs": [{
                "job_id": 2340,
                "state": "FAILED",
                "exit_code": "1:0",
                "num_cpus": 1,
                "stdout_path": "/app/slurm-oom.out",
                "log_tail": "RuntimeError: CUDA out of memory. Tried to allocate 24.00 GiB\n",
            }],
        },
    }
    submission = {
        "summary": "Cluster hpc-1 has a failed job (JobId 2340) due to CUDA out of memory trying to allocate 24.00 GiB.",
        "cross_cluster_summary": "Cluster hpc-1 has a failed job (JobId 2340) due to CUDA out of memory trying to allocate 24.00 GiB.",
        "findings": [],
        "observations": [{
            "cluster": "hpc-1",
            "text": "Job 2340 failed with CUDA out of memory (tried to allocate 24.00 GiB).",
            "evidence": {"job_id": 2340},
        }],
    }
    report = validate_diagnosis(submission, supported_by_cluster={"hpc-1": ["capacity_pressure"]}, tool_outputs=[tool_output])
    assert report.observations[0].cluster == "hpc-1"

    record = {
        "summary": submission["summary"],
        "cross_cluster_summary": submission["cross_cluster_summary"],
        "predictions": [],
        "observations": submission["observations"],
        "trace": [
            {"tool": "get_workload_diagnostics", "arguments": {"cluster": "hpc-1"}, "result": json.dumps(tool_output)},
            {"tool": "submit_diagnosis", "arguments": submission, "result": "accepted"},
        ],
    }
    g = check_numeric_grounding(record)
    assert g["ungrounded"] == []
    assert g["rate"] == 1.0


def test_run_agent_uses_prompt_matching_tools_exposure():
    seen_prompts = []

    class CaptureLLM:
        def chat(self, messages, tools=None):
            seen_prompts.append(messages[0]["content"])
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "submit_diagnosis",
                        "arguments": json.dumps({
                            "summary": "All clusters healthy.",
                            "cross_cluster_summary": "All clusters healthy.",
                            "findings": [],
                            "observations": [],
                        }),
                    },
                }],
            }, {"model": "fake", "prompt_tokens": 1, "completion_tokens": 1, "retries": 0}

    run_agent("Inspect tcc-a", CaptureLLM(), tools=TOOLS_NO_INV)
    run_agent("Inspect tcc-a", CaptureLLM(), tools=TOOLS)
    assert "get_workload_diagnostics" not in seen_prompts[0]
    assert "list_pending_workloads" not in seen_prompts[0]
    assert "get_metric_history" not in seen_prompts[0]
    assert "get_workload_diagnostics" in seen_prompts[1]


def test_run_agent_enforces_strict_allowed_tools_isolation():
    class RogueToolLLM:
        def __init__(self):
            self.step = 0

        def chat(self, messages, tools=None):
            self.step += 1
            if self.step == 1:
                return {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "get_metric_history",
                            "arguments": json.dumps({"cluster": "tcc-a", "metric": "cpu_idle"}),
                        },
                    }],
                }, {"model": "fake", "prompt_tokens": 1, "completion_tokens": 1, "retries": 0}
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call-2",
                    "type": "function",
                    "function": {
                        "name": "submit_diagnosis",
                        "arguments": json.dumps({
                            "summary": "All clusters healthy.",
                            "cross_cluster_summary": "All clusters healthy.",
                            "findings": [],
                            "observations": [],
                        }),
                    },
                }],
            }, {"model": "fake", "prompt_tokens": 1, "completion_tokens": 1, "retries": 0}

    outcome = run_agent("Inspect tcc-a", RogueToolLLM(), tools=TOOLS_NO_INV)
    assert outcome["error"] is None
    assert outcome["trace"][0]["tool"] == "get_metric_history"
    err_payload = json.loads(outcome["trace"][0]["result"])
    assert "not allowed" in err_payload["error"]
