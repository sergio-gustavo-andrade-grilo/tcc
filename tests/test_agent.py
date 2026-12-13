import json

import httpx

from tcc import agent as agent_mod
from tcc import prometheus as prom_mod
from tcc.agent import SYSTEM_PROMPT, build_system_prompt, format_diagnosis_report, run_agent
from tcc.llm import LLMError
from tcc.schema import Thresholds


def _sample(labels: dict, value: float = 1.0) -> dict:
    return {"metric": labels, "value": [1700000000, str(value)]}


def _install_mock_prometheus(monkeypatch):
    def resolver(q: str) -> list[dict]:
        if q == "count by (cluster) (kube_node_info)":
            return [_sample({"cluster": "tcc-a"}, 1)]
        if q == "count by (cluster) (slurm_node_cpus)":
            return [_sample({"cluster": "hpc-1"}, 2)]
        # Kubernetes (tcc-a): kwok-node-1 over_provisioned (alloc=26/32=0.8125, util=1/32=0.03125)
        if q.startswith("kube_node_info"):
            return [_sample({"node": "kwok-node-1"})]
        if "kube_node_status_condition" in q:
            return [_sample({"node": "kwok-node-1"}, 1)]
        if q.startswith("kube_node_spec_unschedulable"):
            return [_sample({"node": "kwok-node-1"}, 0)]
        if "kube_node_status_allocatable" in q and 'resource="cpu"' in q:
            return [_sample({"node": "kwok-node-1"}, 32)]
        if "kube_node_status_allocatable" in q and 'resource="memory"' in q:
            return [_sample({"node": "kwok-node-1"}, 256 * 1024**3)]
        if "kube_pod_container_resource_requests" in q and 'resource="cpu"' in q:
            return [_sample({"node": "kwok-node-1"}, 26)]
        if "kube_pod_container_resource_requests" in q and 'resource="memory"' in q:
            return [_sample({"node": "kwok-node-1"}, 32 * 1024**3)]
        if "container_cpu_usage_seconds_total" in q:
            return [_sample({"node": "kwok-node-1"}, 1)]
        if "container_memory_working_set_bytes" in q:
            return [_sample({"node": "kwok-node-1"}, 2 * 1024**3)]
        if "kube_pod_status_phase" in q and "min_over_time" in q:
            return [_sample({}, 0)]
        if "sum by (phase)" in q:
            return [_sample({"phase": "Running"}, 1)]
        # Slurm (hpc-1): healthy
        if q.startswith("slurm_node_cpus{"):
            return [_sample({"node": "compute-1"}, 4), _sample({"node": "compute-2"}, 4)]
        if q.startswith("slurm_node_cpus_effective{"):
            return [_sample({"node": "compute-1"}, 4), _sample({"node": "compute-2"}, 4)]
        if q.startswith("slurm_node_cpus_alloc{"):
            return [_sample({"node": "compute-1"}, 0), _sample({"node": "compute-2"}, 0)]
        if q.startswith("slurm_node_cpus_idle{"):
            return [_sample({"node": "compute-1"}, 4), _sample({"node": "compute-2"}, 4)]
        if q.startswith("slurm_nodes{"):
            return [_sample({}, 2)]
        if q.startswith("min_over_time"):
            return [_sample({}, 0)]
        return []

    real_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        promql = request.url.params.get("query", "")
        return httpx.Response(200, json={"status": "success", "data": {"result": resolver(promql)}})

    monkeypatch.setattr(
        prom_mod.httpx,
        "Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler)),
    )


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, tools=None):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply, {"model": "fake-llm", "prompt_tokens": 10, "completion_tokens": 5, "retries": 0}


def _tool_call(call_id: str, name: str, args: dict | str) -> dict:
    raw = args if isinstance(args, str) else json.dumps(args)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": raw},
    }


def _assert_contract(outcome: dict) -> None:
    assert set(outcome.keys()) == {"diagnosis", "report", "steps", "trace", "stats", "error"}
    assert isinstance(outcome["trace"], list)
    assert isinstance(outcome["stats"], list)
    assert isinstance(outcome["steps"], int)


def test_system_prompt_formats_thresholds_and_cluster_scope():
    assert "inspect ONLY those clusters" in SYSTEM_PROMPT
    assert "run_rule_checks" in SYSTEM_PROMPT
    assert "get_cluster_overview" in SYSTEM_PROMPT
    assert "list_nodes" in SYSTEM_PROMPT
    assert "list_pending_workloads" in SYSTEM_PROMPT
    assert "get_metric_history" in SYSTEM_PROMPT
    assert "override" in SYSTEM_PROMPT
    assert "observations" in SYSTEM_PROMPT
    assert "explanation" in SYSTEM_PROMPT
    assert "cross_cluster_summary" in SYSTEM_PROMPT
    assert "1500" in SYSTEM_PROMPT
    assert "never report missing effective-usage series in Slurm" in SYSTEM_PROMPT

    tool_names = [t["function"]["name"] for t in agent_mod.TOOLS]
    assert "list_pending_workloads" in tool_names
    assert "get_metric_history" in tool_names
    assert "run_rule_checks" in tool_names

    for threshold_literal in ("0.70", "0.25", "0.85", "0.95", "0.80"):
        assert threshold_literal not in SYSTEM_PROMPT

    prompt_with_thresholds = build_system_prompt(Thresholds(over_provisioned_alloc_min=0.80))
    assert "0.80" not in prompt_with_thresholds
    assert "run_rule_checks" in prompt_with_thresholds


def test_agent_loop_with_real_tools_and_submit_diagnosis(monkeypatch):
    _install_mock_prometheus(monkeypatch)
    llm = ScriptedLLM([
        {"role": "assistant", "content": None, "tool_calls": [_tool_call("1", "list_clusters", {})]},
        {"role": "assistant", "content": None, "tool_calls": [_tool_call("2", "get_cluster_overview", {"cluster": "tcc-a", "window_s": 30})]},
        {"role": "assistant", "content": None, "tool_calls": [_tool_call("3", "list_nodes", {"cluster": "tcc-a", "window_s": 30})]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                _tool_call(
                    "4",
                    "submit_diagnosis",
                    {
                        "findings": [
                            {
                                "cluster": "tcc-a",
                                "scope": "node",
                                "resource": "kwok-node-1",
                                "classification": "over_provisioned",
                                "evidence": {"cpu_allocated_ratio": 0.8125, "cpu_utilization": 0.0312},
                                "explanation": "Node kwok-node-1 reserves 0.8125 CPU while actual utilization is 0.0312.",
                            }
                        ],
                        "cross_cluster_summary": "Node kwok-node-1 in tcc-a is over-provisioned.",
                    },
                )
            ],
        },
    ])

    outcome = run_agent("Inspect cluster 'tcc-a'.", llm)
    _assert_contract(outcome)
    assert outcome["error"] is None
    assert outcome["steps"] == 4
    assert outcome["report"] == "Node kwok-node-1 in tcc-a is over-provisioned."
    assert len(outcome["diagnosis"]["findings"]) == 1
    assert outcome["diagnosis"]["findings"][0]["classification"] == "over_provisioned"
    assert [t["tool"] for t in outcome["trace"]] == [
        "list_clusters",
        "get_cluster_overview",
        "list_nodes",
        "submit_diagnosis",
    ]


def test_agent_separate_no_tool_and_validation_retry_flags(monkeypatch):
    _install_mock_prometheus(monkeypatch)
    llm = ScriptedLLM([
        # Step 1: plain text without tool calls -> consumes ONLY no_tool_retried
        {"role": "assistant", "content": "Let me think..."},
        # Step 2: inspect clusters
        {"role": "assistant", "content": None, "tool_calls": [_tool_call("1", "list_clusters", {})]},
        # Step 3: invalid submit_diagnosis -> validation_retried must still be available!
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                _tool_call(
                    "2",
                    "submit_diagnosis",
                    {
                        "findings": [
                            {
                                "cluster": "hpc-1",
                                "scope": "node",
                                "resource": "compute-1",
                                "classification": "over_provisioned",
                                "evidence": {"cpu_allocated_ratio": 0.8},
                                "explanation": "Compute node compute-1 shows high allocation ratio.",
                            }
                        ],
                        "cross_cluster_summary": "Invalid Slurm classification.",
                    },
                )
            ],
        },
        # Step 4: corrected submit_diagnosis -> accepted!
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                _tool_call(
                    "3",
                    "submit_diagnosis",
                    {"findings": [], "cross_cluster_summary": "Cluster hpc-1 is healthy."},
                )
            ],
        },
    ])

    outcome = run_agent("Inspect hpc-1.", llm)
    _assert_contract(outcome)
    assert outcome["error"] is None
    assert outcome["steps"] == 4
    assert outcome["diagnosis"]["findings"] == []
    assert "not supported" in outcome["trace"][1]["result"]
    assert outcome["trace"][2]["result"] == "accepted"


def test_agent_self_corrects_invalid_node_resource_on_retry(monkeypatch):
    _install_mock_prometheus(monkeypatch)
    llm = ScriptedLLM([
        {"role": "assistant", "content": None, "tool_calls": [_tool_call("1", "list_clusters", {})]},
        {"role": "assistant", "content": None, "tool_calls": [_tool_call("2", "list_nodes", {"cluster": "tcc-a", "window_s": 30})]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                _tool_call(
                    "3",
                    "submit_diagnosis",
                    {
                        "findings": [
                            {
                                "cluster": "tcc-a",
                                "scope": "node",
                                "resource": "kwok-node-99",
                                "classification": "over_provisioned",
                                "evidence": {"cpu_allocated_ratio": 0.8125, "cpu_utilization": 0.0312},
                                "explanation": "Node kwok-node-99 reserves 0.8125 CPU with 0.0312 utilization.",
                            }
                        ],
                        "cross_cluster_summary": "Node kwok-node-99 is over-provisioned.",
                    },
                )
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                _tool_call(
                    "4",
                    "submit_diagnosis",
                    {
                        "findings": [
                            {
                                "cluster": "tcc-a",
                                "scope": "node",
                                "resource": "kwok-node-1",
                                "classification": "over_provisioned",
                                "evidence": {"cpu_allocated_ratio": 0.8125, "cpu_utilization": 0.0312},
                                "explanation": "Node kwok-node-1 reserves 0.8125 CPU with 0.0312 utilization.",
                            }
                        ],
                        "cross_cluster_summary": "Node kwok-node-1 is over-provisioned.",
                    },
                )
            ],
        },
    ])

    outcome = run_agent("Inspect tcc-a.", llm)
    _assert_contract(outcome)
    assert outcome["error"] is None
    assert outcome["steps"] == 4
    assert outcome["diagnosis"]["findings"][0]["resource"] == "kwok-node-1"
    assert "unknown node 'kwok-node-99'" in outcome["trace"][2]["result"]
    assert outcome["trace"][3]["result"] == "accepted"


def test_agent_self_corrects_after_recommendation_rejection(monkeypatch):
    _install_mock_prometheus(monkeypatch)
    llm = ScriptedLLM([
        {"role": "assistant", "content": None, "tool_calls": [_tool_call("1", "run_rule_checks", {"cluster": "tcc-a", "window_s": 30})]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                _tool_call(
                    "2",
                    "submit_diagnosis",
                    {
                        "cross_cluster_summary": "Node kwok-node-1 is over-provisioned; we recommend reducing CPU requests.",
                        "findings": [
                            {
                                "cluster": "tcc-a",
                                "scope": "node",
                                "resource": "kwok-node-1",
                                "classification": "over_provisioned",
                                "evidence": {"cpu_allocated_ratio": 0.8125, "cpu_utilization": 0.0312},
                                "explanation": "Node kwok-node-1 reserves 0.8125 CPU while using 0.0312.",
                            }
                        ],
                    },
                )
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                _tool_call(
                    "3",
                    "submit_diagnosis",
                    {
                        "cross_cluster_summary": "Cluster tcc-a has node kwok-node-1 over-provisioned based on reservation vs usage.",
                        "findings": [
                            {
                                "cluster": "tcc-a",
                                "scope": "node",
                                "resource": "kwok-node-1",
                                "classification": "over_provisioned",
                                "evidence": {"cpu_allocated_ratio": 0.8125, "cpu_utilization": 0.0312},
                                "explanation": "Node kwok-node-1 reserves 0.8125 CPU while actual utilization is 0.0312.",
                            }
                        ],
                    },
                )
            ],
        },
    ])

    outcome = run_agent("Inspect tcc-a.", llm)
    _assert_contract(outcome)
    assert outcome["error"] is None
    assert "prescriptive recommendation" in outcome["trace"][1]["result"]
    assert outcome["trace"][2]["result"] == "accepted"


def test_agent_self_corrects_after_ungrounded_number_rejection(monkeypatch):
    _install_mock_prometheus(monkeypatch)
    llm = ScriptedLLM([
        {"role": "assistant", "content": None, "tool_calls": [_tool_call("1", "run_rule_checks", {"cluster": "tcc-a", "window_s": 30})]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                _tool_call(
                    "2",
                    "submit_diagnosis",
                    {
                        "cross_cluster_summary": "Cluster tcc-a has an over-provisioned node.",
                        "findings": [
                            {
                                "cluster": "tcc-a",
                                "scope": "node",
                                "resource": "kwok-node-1",
                                "classification": "over_provisioned",
                                "evidence": {"cpu_allocated_ratio": 0.8125, "cpu_utilization": 0.0312},
                                "explanation": "Node kwok-node-1 reserves 99.9% CPU with minimal utilization.",
                            }
                        ],
                    },
                )
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                _tool_call(
                    "3",
                    "submit_diagnosis",
                    {
                        "cross_cluster_summary": "Cluster tcc-a has node kwok-node-1 reserving 81.25% CPU while using 3.12%.",
                        "findings": [
                            {
                                "cluster": "tcc-a",
                                "scope": "node",
                                "resource": "kwok-node-1",
                                "classification": "over_provisioned",
                                "evidence": {"cpu_allocated_ratio": 0.8125, "cpu_utilization": 0.0312},
                                "explanation": "Node kwok-node-1 reserves 81.25% CPU while utilization is 3.12%.",
                            }
                        ],
                    },
                )
            ],
        },
    ])

    outcome = run_agent("Inspect tcc-a.", llm)
    _assert_contract(outcome)
    assert outcome["error"] is None
    assert "99.9%" in outcome["trace"][1]["result"]
    assert outcome["trace"][2]["result"] == "accepted"


def test_agent_fails_after_second_invalid_submit_diagnosis(monkeypatch):
    _install_mock_prometheus(monkeypatch)
    bad_submit = _tool_call(
        "1",
        "submit_diagnosis",
        {
            "findings": [
                {
                    "cluster": "hpc-1",
                    "scope": "node",
                    "resource": "compute-1",
                    "classification": "over_provisioned",
                    "evidence": {},
                    "explanation": "Node compute-1 is over-provisioned.",
                }
            ],
            "cross_cluster_summary": "Invalid Slurm finding.",
        },
    )
    llm = ScriptedLLM([
        {"role": "assistant", "content": None, "tool_calls": [bad_submit]},
        {"role": "assistant", "content": None, "tool_calls": [bad_submit]},
    ])

    outcome = run_agent("Inspect hpc-1.", llm)
    _assert_contract(outcome)
    assert outcome["diagnosis"] is None
    assert outcome["error"].startswith("submit_diagnosis validation failed after retry:")


def test_agent_validation_feedback_strips_pydantic_doc_urls(monkeypatch):
    _install_mock_prometheus(monkeypatch)
    seen_messages = []

    class CapturingLLM:
        def __init__(self):
            self.replies = [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        _tool_call(
                            "1",
                            "submit_diagnosis",
                            {
                                "findings": [
                                    {
                                        "scope": "cluster",
                                        "resource": "hpc-1",
                                        "classification": "capacity_pressure",
                                        "evidence": {"pending_min": 1},
                                        "explanation": "Cluster has pending workloads.",
                                    }
                                ],
                                "cross_cluster_summary": "Missing cluster field.",
                            },
                        )
                    ],
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        _tool_call(
                            "2",
                            "submit_diagnosis",
                            {"findings": [], "cross_cluster_summary": "Cluster hpc-1 is healthy."},
                        )
                    ],
                },
            ]

        def chat(self, messages, tools=None):
            seen_messages.append(list(messages))
            return self.replies.pop(0), {"model": "fake-llm", "retries": 0}

    outcome = run_agent("Inspect hpc-1.", CapturingLLM())
    assert outcome["error"] is None
    err_result = outcome["trace"][0]["result"]
    assert "Field required" in err_result
    assert "errors.pydantic.dev" not in err_result
    assert "For further information visit" not in err_result
    tool_feedback = seen_messages[1][-1]["content"]
    assert "errors.pydantic.dev" not in tool_feedback


def test_agent_retries_when_no_tool_calls_then_fails_cleanly():
    llm = ScriptedLLM([
        {"role": "assistant", "content": "plain text 1"},
        {"role": "assistant", "content": "plain text 2"},
    ])
    outcome = run_agent("task", llm)
    _assert_contract(outcome)
    assert outcome["diagnosis"] is None
    assert outcome["error"] == "agent finished without calling submit_diagnosis"


def test_agent_handles_llm_error_with_consistent_contract():
    llm = ScriptedLLM([LLMError("HTTP 503: unavailable")])
    outcome = run_agent("task", llm)
    _assert_contract(outcome)
    assert outcome["diagnosis"] is None
    assert outcome["error"] == "llm error: HTTP 503: unavailable"


def test_agent_stops_at_max_steps(monkeypatch):
    _install_mock_prometheus(monkeypatch)

    class LoopingLLM:
        def chat(self, messages, tools=None):
            return {"role": "assistant", "content": None, "tool_calls": [_tool_call("1", "list_clusters", {})]}, {"model": "fake", "retries": 0}

    outcome = run_agent("task", LoopingLLM(), max_steps=3)
    _assert_contract(outcome)
    assert outcome["diagnosis"] is None
    assert outcome["steps"] == 3
    assert outcome["error"] == "max_steps reached"


def test_format_diagnosis_report_and_cli_main(monkeypatch, tmp_path, capsys):
    healthy = format_diagnosis_report({"findings": [], "cross_cluster_summary": "All clusters operating normally."})
    assert "Diagnostic Report" in healthy
    assert "All clusters operating normally." in healthy
    assert "No sustained anomalies detected." in healthy

    anomalous = format_diagnosis_report({
        "findings": [
            {
                "cluster": "tcc-a",
                "scope": "node",
                "resource": "kwok-node-1",
                "classification": "over_provisioned",
                "evidence": {"cpu_allocated_ratio": 0.8125, "cpu_utilization": 0.0312},
                "explanation": "Node kwok-node-1 reserves 0.8125 CPU with 0.0312 utilization.",
            }
        ],
        "observations": [
            {
                "cluster": "tcc-a",
                "text": "Cluster tcc-a reported 4 failed workloads.",
                "evidence": {"failed": 4},
            }
        ],
        "cross_cluster_summary": "Node kwok-node-1 has high CPU reservation with low actual utilization.",
    })
    assert "[tcc-a] over_provisioned (node=kwok-node-1)" in anomalous
    assert "Explanation: Node kwok-node-1 reserves 0.8125 CPU" in anomalous
    assert "Observations (1):" in anomalous
    assert "cpu_allocated_ratio=0.8125" in anomalous
    assert "TP=" not in anomalous and "FP=" not in anomalous and "FN=" not in anomalous

    _install_mock_prometheus(monkeypatch)
    fake_llm = ScriptedLLM([
        {"role": "assistant", "content": None, "tool_calls": [_tool_call("1", "list_clusters", {})]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                _tool_call("2", "submit_diagnosis", {"findings": [], "cross_cluster_summary": "Both tcc-a and hpc-1 inspected."})
            ],
        },
    ])
    fake_llm.model = "fake-llm"
    log_path = tmp_path / "runs.jsonl"

    monkeypatch.setattr(agent_mod, "LLMClient", lambda temperature=0.0: fake_llm)
    monkeypatch.setattr("sys.argv", ["tcc.agent", "--log", str(log_path)])
    agent_mod.main()

    out = capsys.readouterr().out
    assert "=== Diagnostic Report ===" in out
    assert "Both tcc-a and hpc-1 inspected." in out
    assert "TP=" not in out and "FP=" not in out and "FN=" not in out
    assert log_path.exists()
