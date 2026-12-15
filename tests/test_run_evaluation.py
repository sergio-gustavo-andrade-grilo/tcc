import json
import subprocess

from scripts import run_evaluation as run_eval_mod
from scripts import summarize as summarize_mod
from scripts.run_evaluation import (
    SCENARIOS,
    _agent_eval_metadata,
    compute_override_counts,
    extract_rule_check_candidates,
    metrics_from_counts,
    scenario_suite,
    score_expected_substrings,
    score_predictions,
    shuffle_scenarios_for_repeat,
)
from tcc.schema import DiagnosisReport
from scripts.summarize import (
    CLASSIFICATIONS,
    SCOPES,
    breakdown_by_finding_field,
    breakdown_by_subset,
    check_numeric_grounding,
    extract_numbers_recursive,
    mean_std,
    micro_prf,
    scenario_subset,
    summarize_group,
    summarize_investigation_metrics,
    wilson_ci,
)
from tcc.llm import LLMClient
from tcc.runlog import append_record, new_run_id, reproducibility_metadata
from tcc.schema import ORCHESTRATOR_DIAGNOSES


def test_score_predictions_uses_full_key_counter():
    expected = [
        {"cluster": "tcc-a", "scope": "node", "resource": "kwok-node-1", "classification": "over_provisioned"},
    ]
    wrong_resource = [
        {"cluster": "tcc-a", "scope": "node", "resource": "kwok-node-2", "classification": "over_provisioned"},
    ]
    assert score_predictions(wrong_resource, expected) == (0, 1, 1)

    wrong_scope = [
        {"cluster": "tcc-a", "scope": "cluster", "resource": "kwok-node-1", "classification": "over_provisioned"},
    ]
    assert score_predictions(wrong_scope, expected) == (0, 1, 1)

    duplicate = expected + expected
    assert score_predictions(duplicate, expected) == (1, 1, 0)

    multi_exp = [
        {"cluster": "tcc-a", "scope": "node", "resource": "kwok-node-1", "classification": "over_provisioned"},
        {"cluster": "hpc-1", "scope": "cluster", "resource": "hpc-1", "classification": "capacity_unavailable"},
    ]
    assert score_predictions(list(reversed(multi_exp)), multi_exp) == (2, 0, 0)
    assert score_predictions([], []) == (0, 0, 0)


def test_metrics_from_counts():
    assert metrics_from_counts(2, 0, 0) == {"tp": 2, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert metrics_from_counts(1, 1, 1) == {"tp": 1, "fp": 1, "fn": 1, "precision": 0.5, "recall": 0.5, "f1": 0.5}


def test_scenarios_structural_invariants():
    ids = [sc["id"] for sc in SCENARIOS]
    assert len(ids) == len(set(ids))
    assert len(SCENARIOS) == 34
    assert "k8s_boundary_full_no_pending" in ids
    assert "slurm_positive_draining_with_pending" in ids
    assert "k8s_multi_cluster_concurrent" in ids
    assert {
        "holdout_k8s_over_provisioned",
        "holdout_k8s_under_provisioned",
        "holdout_k8s_transient_burst",
        "holdout_k8s_near_threshold",
        "holdout_k8s_tcc_b_isolated",
        "holdout_slurm_capacity_pressure",
    } <= set(ids)
    assert {
        "inv_k8s_impossible_pod_request",
        "inv_slurm_impossible_job_request",
        "inv_slurm_failed_jobs_burst",
        "inv_k8s_missing_telemetry",
        "inv_k8s_cordoned_node",
        "inv_cross_cluster_k8s_pending_slurm_idle",
    } <= set(ids)
    assert {
        "txt_k8s_taint_unschedulable",
        "txt_k8s_image_pull_error",
        "txt_slurm_oom_stderr",
        "txt_slurm_partition_limit",
    } <= set(ids)
    assert any(sc["orchestrator"] == "multi" for sc in SCENARIOS)

    suites = [scenario_suite(sc) for sc in SCENARIOS]
    assert suites.count("base") == 16
    assert suites.count("extended") == 1
    assert suites.count("holdout") == 6
    assert suites.count("investigation") == 7
    assert suites.count("textual") == 4

    for sc in SCENARIOS:
        for exp in sc["expected"]:
            assert {"cluster", "scope", "resource", "classification"} <= set(exp.keys())
            orch = "kubernetes" if exp["cluster"] in ("tcc-a", "tcc-b") else "slurm"
            assert exp["classification"] in ORCHESTRATOR_DIAGNOSES[orch]


def test_reproducibility_metadata_and_append_record(tmp_path):
    log_path = tmp_path / "eval.jsonl"
    rid = new_run_id()
    meta = reproducibility_metadata(model="test-model", prompt="system prompt", run_id=rid)
    assert meta["run_id"] == rid
    assert meta["model"] == "test-model"
    assert len(meta["prompt_hash"]) == 64
    assert len(meta["thresholds_hash"]) == 64
    assert len(meta["schema_hash"]) == 64
    assert isinstance(meta["git_commit"], str) and len(meta["git_commit"]) > 0
    assert isinstance(meta["git_dirty"], bool)

    append_record(log_path, {**meta, "trace": [{"tool": "list_clusters"}]})
    line = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert "timestamp" in line
    assert line["run_id"] == rid
    assert line["thresholds_hash"] == meta["thresholds_hash"]
    assert line["git_dirty"] == meta["git_dirty"]
    assert line["trace"] == [{"tool": "list_clusters"}]


def test_agent_eval_metadata_captures_reproducibility_fields():
    llm = LLMClient(base_url="https://example.test/v1/", api_key="k", model="cfg-model", temperature=0.0)
    stats_with_reasoning = [
        {"model": "resolved-model-v1", "reasoning_tokens": 12},
        {"model": "resolved-model-v1", "reasoning_tokens": 8},
    ]
    meta = _agent_eval_metadata(llm, stats_with_reasoning, max_steps=8)
    assert meta == {
        "temperature": 0.0,
        "max_steps": 8,
        "base_url": "https://example.test/v1",
        "api_model": "resolved-model-v1",
        "reasoning_tokens": 20,
    }

    meta_no_reasoning = _agent_eval_metadata(llm, [{"model": "resolved-model-v1"}], max_steps=8)
    assert "reasoning_tokens" not in meta_no_reasoning
    assert meta_no_reasoning["api_model"] == "resolved-model-v1"


def test_extract_numbers_recursive_and_check_numeric_grounding():
    extracted = extract_numbers_recursive({
        "summary": "Cluster hpc-1 (kwok-node-1) allocated 81.25% and pending_min=2.",
        "nested": {"window_sustained": {"unavailable_or_draining_nodes_min": 1}, "ignored": True},
    })
    assert extracted == [(81.25, True), (2.0, False), (1.0, False)]

    grounded_rec = {
        "arm": "agent",
        "status": "ok",
        "summary": "Cluster hpc-1 has 2 nodes, allocated_ratio=0.75 (75%), pending_min=1.",
        "predictions": [
            {
                "cluster": "hpc-1",
                "scope": "cluster",
                "resource": "hpc-1",
                "classification": "capacity_unavailable",
                "evidence": {
                    "window_sustained": {"unavailable_or_draining_nodes_min": 1},
                    "nodes_by_state": {"ready": 1, "draining": 1},
                },
            }
        ],
        "trace": [
            {
                "tool": "list_clusters",
                "arguments": {},
                "result": json.dumps({"clusters": [{"id": "hpc-1", "node_count": 2}]}),
            },
            {
                "tool": "get_cluster_overview",
                "arguments": {"cluster": "hpc-1"},
                "result": json.dumps({
                    "cluster": "hpc-1",
                    "data": {
                        "nodes_by_state": {"ready": 1, "draining": 1},
                        "cpu": {"allocated_ratio": 0.75},
                        "window_sustained": {"pending_min": 1, "unavailable_or_draining_nodes_min": 1},
                    },
                }),
            },
            {"tool": "submit_diagnosis", "arguments": {}, "result": "accepted"},
        ],
    }
    res = check_numeric_grounding(grounded_rec)
    # Summary small ints (2, 1) are ignored; 0.75, 75%, plus 3 evidence values = 5 checked
    assert res["total"] == 5
    assert res["grounded"] == 5
    assert res["rate"] == 1.0
    assert res["ungrounded"] == []

    rounded_pct_rec = {
        "arm": "agent",
        "status": "ok",
        "summary": "Rule 5: node kwok-node-1 has 1 ready node and 90.6% CPU utilization.",
        "predictions": [],
        "trace": [
            {
                "tool": "list_nodes",
                "arguments": {"cluster": "tcc-a"},
                "result": json.dumps({"nodes": [{"id": "kwok-node-1", "cpu_utilization": 0.9063}]}),
            },
            {"tool": "submit_diagnosis", "arguments": {}, "result": "accepted"},
        ],
    }
    res_pct = check_numeric_grounding(rounded_pct_rec)
    assert res_pct["total"] == 1
    assert res_pct["grounded"] == 1
    assert res_pct["rate"] == 1.0
    assert res_pct["ungrounded"] == []

    rounded_decimal_rec = {
        "arm": "agent",
        "status": "ok",
        "summary": (
            "Node kwok-node-1 has cpu_utilization=0.91, mem_utilization=0.09, "
            "and cpu_allocated_ratio=0.16."
        ),
        "predictions": [],
        "trace": [
            {
                "tool": "list_nodes",
                "arguments": {"cluster": "tcc-a"},
                "result": json.dumps({
                    "nodes": [
                        {
                            "id": "kwok-node-1",
                            "cpu_utilization": 0.9063,
                            "mem_utilization": 0.0938,
                            "cpu_allocated_ratio": 0.1562,
                        }
                    ]
                }),
            },
            {"tool": "submit_diagnosis", "arguments": {}, "result": "accepted"},
        ],
    }
    res_dec = check_numeric_grounding(rounded_decimal_rec)
    assert res_dec["total"] == 3
    assert res_dec["grounded"] == 3
    assert res_dec["rate"] == 1.0
    assert res_dec["ungrounded"] == []

    ungrounded_rec = {
        **grounded_rec,
        "summary": "Cluster hpc-1 has 99 nodes.",
        "predictions": [{"evidence": {"nested": {"fake_metric": 42.5}}}],
    }
    res_bad = check_numeric_grounding(ungrounded_rec)
    assert res_bad["total"] == 2
    assert res_bad["grounded"] == 0
    assert res_bad["rate"] == 0.0
    assert res_bad["ungrounded"] == [99.0, 42.5]


def test_check_numeric_grounding_covers_new_report_fields():
    rec = {
        "arm": "agent",
        "status": "ok",
        "summary": "Cluster tcc-a reserves 81.25% CPU while cluster hpc-1 has 12 failed jobs.",
        "cross_cluster_summary": "Cluster tcc-a reserves 81.25% CPU while cluster hpc-1 has 12 failed jobs.",
        "predictions": [
            {
                "cluster": "tcc-a",
                "scope": "node",
                "resource": "kwok-node-1",
                "classification": "over_provisioned",
                "evidence": {"cpu_allocated_ratio": 0.8125, "cpu_utilization": 0.0312},
                "explanation": "Node kwok-node-1 reserves 81.25% CPU with 3.12% utilization across 1 node.",
            }
        ],
        "observations": [
            {
                "cluster": "hpc-1",
                "text": "Cluster hpc-1 experienced 12 failed jobs in the window.",
                "evidence": {"failed": 12},
            }
        ],
        "trace": [
            {
                "tool": "get_cluster_overview",
                "result": json.dumps({"data": {"cpu": {"allocated_ratio": 0.8125}}}),
            },
            {
                "tool": "list_nodes",
                "result": json.dumps({"data": {"nodes": [{"id": "kwok-node-1", "cpu_utilization": 0.0312}]}}),
            },
            {
                "tool": "get_metric_history",
                "result": json.dumps({"data": {"metric": "failed_jobs", "max": 12}}),
            },
            {"tool": "submit_diagnosis", "result": "accepted"},
        ],
    }
    res = check_numeric_grounding(rec)
    # No double counting of identical summary/cross_cluster_summary:
    # summary (81.25%, 12) + evidence (0.8125, 0.0312) + explanation (81.25%, 3.12%; 1 ignored) + obs (12) = 7
    assert res["total"] == 7
    assert res["grounded"] == 7
    assert res["ungrounded"] == []

    bad = {
        **rec,
        "predictions": [{**rec["predictions"][0], "explanation": "Node reserves 95.5% CPU."}],
        "observations": [{"cluster": "hpc-1", "text": "Observed 44 failed jobs.", "evidence": {"failed": 12}}],
    }
    res_bad = check_numeric_grounding(bad)
    assert res_bad["ungrounded"] == [95.5, 44.0]


def test_breakdown_by_finding_field():
    rows = [
        {
            "status": "ok",
            "expected": [
                {"cluster": "tcc-a", "scope": "node", "resource": "kwok-node-1", "classification": "over_provisioned"},
                {"cluster": "hpc-1", "scope": "cluster", "resource": "hpc-1", "classification": "capacity_unavailable"},
            ],
            "predictions": [
                {"cluster": "tcc-a", "scope": "node", "resource": "kwok-node-1", "classification": "over_provisioned"},
            ],
        },
        {
            "status": "ok",
            "expected": [],
            "predictions": [
                {"cluster": "tcc-a", "scope": "node", "resource": "kwok-node-1", "classification": "over_provisioned"},
            ],
        },
        {
            "status": "error",
            "expected": [
                {"cluster": "hpc-1", "scope": "cluster", "resource": "hpc-1", "classification": "capacity_pressure"},
            ],
            "predictions": None,
        },
    ]

    by_cls = {r["value"]: r for r in breakdown_by_finding_field(rows, "classification", CLASSIFICATIONS)}
    assert by_cls["over_provisioned"] == {
        "value": "over_provisioned",
        "support": 1,
        "tp": 1,
        "fp": 1,
        "fn": 0,
        "p": "0.500",
        "r": "1.000",
        "f1": "0.667",
    }
    assert by_cls["capacity_unavailable"] == {
        "value": "capacity_unavailable",
        "support": 1,
        "tp": 0,
        "fp": 0,
        "fn": 1,
        "p": "1.000",
        "r": "0.000",
        "f1": "0.000",
    }
    assert by_cls["capacity_pressure"]["support"] == 0

    by_scope = {r["value"]: r for r in breakdown_by_finding_field(rows, "scope", SCOPES)}
    assert by_scope["node"]["tp"] == 1 and by_scope["node"]["fp"] == 1 and by_scope["node"]["fn"] == 0
    assert by_scope["cluster"]["tp"] == 0 and by_scope["cluster"]["fp"] == 0 and by_scope["cluster"]["fn"] == 1


def test_summarize_group_and_helpers():
    lo, hi = wilson_ci(8, 10)
    assert 0.4 < lo < 0.8 < hi < 1.0
    assert micro_prf(2, 0, 0, True) == ("1.000", "1.000", "1.000")
    assert micro_prf(0, 0, 0, False) == ("N/A", "N/A", "N/A")
    assert mean_std([1.0, 3.0]) == "2.00 ± 1.41"

    rows = [
        {
            "arm": "agent",
            "status": "ok",
            "tp": 1,
            "fp": 0,
            "fn": 0,
            "latency_s": 2.0,
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "summary": "Cluster hpc-1 has pending_min=1.",
            "predictions": [{"evidence": {"nested": {"pending_min": 1}}}],
            "trace": [
                {"tool": "get_cluster_overview", "result": json.dumps({"window_sustained": {"pending_min": 1}})},
                {"tool": "submit_diagnosis", "result": "accepted"},
            ],
        },
        {
            "arm": "agent",
            "status": "error",
            "tp": None,
            "fp": None,
            "fn": None,
            "latency_s": 4.0,
            "prompt_tokens": 200,
            "completion_tokens": 50,
            "trace": [],
        },
    ]
    summary = summarize_group(rows)
    assert summary["n"] == 2
    assert summary["valid"] == 1
    assert summary["first_try"] == 1
    assert summary["exact"] == 1
    assert summary["tp"] == 1 and summary["fp"] == 0 and summary["fn"] == 0
    assert summary["grounding_rate"] == 1.0
    assert summary["grounding"] == "100.0%"


def test_shuffle_scenarios_for_repeat_deterministic():
    original_ids = [sc["id"] for sc in SCENARIOS]
    r1_a = [sc["id"] for sc in shuffle_scenarios_for_repeat(SCENARIOS, seed=42, repeat=1)]
    r1_b = [sc["id"] for sc in shuffle_scenarios_for_repeat(SCENARIOS, seed=42, repeat=1)]
    r2 = [sc["id"] for sc in shuffle_scenarios_for_repeat(SCENARIOS, seed=42, repeat=2)]
    other_seed = [sc["id"] for sc in shuffle_scenarios_for_repeat(SCENARIOS, seed=99, repeat=1)]

    assert r1_a == r1_b
    assert set(r1_a) == set(original_ids)
    assert r1_a != original_ids
    assert r1_a != r2
    assert r1_a != other_seed
    # Does not mutate input list
    assert [sc["id"] for sc in SCENARIOS] == original_ids


def test_run_evaluation_logs_seed_and_shuffles_per_repeat(monkeypatch, tmp_path):
    out_path = tmp_path / "eval.jsonl"
    holdout_scenarios = [sc for sc in SCENARIOS if scenario_suite(sc) == "holdout"]
    for sc in holdout_scenarios:
        monkeypatch.setitem(sc, "setup", lambda: None)
        monkeypatch.setitem(sc, "wait_s", 0)

    monkeypatch.setattr(run_eval_mod, "reset_slurm", lambda: None)
    monkeypatch.setattr(run_eval_mod, "reset_k8s", lambda require_secondary=False: None)
    monkeypatch.setattr(run_eval_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        run_eval_mod.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0] if a else [], 0, stdout="", stderr=""),
    )
    monkeypatch.setattr(
        run_eval_mod,
        "run_deterministic",
        lambda clusters=None, window_s=300: DiagnosisReport(
            cross_cluster_summary="All clusters healthy.",
            findings=[],
        ),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_evaluation",
            "--arms",
            "deterministic",
            "--suite",
            "holdout",
            "--repeats",
            "2",
            "--seed",
            "123",
            "--out",
            str(out_path),
        ],
    )

    run_eval_mod.main()

    records = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == len(holdout_scenarios) * 2
    assert len(holdout_scenarios) == 6
    assert all(r["status"] == "ok" for r in records)
    assert all(r["seed"] == 123 for r in records)
    assert all(isinstance(r.get("thresholds_hash"), str) and len(r["thresholds_hash"]) == 64 for r in records)
    r1_order = [r["scenario"] for r in records if r["repeat"] == 1]
    r2_order = [r["scenario"] for r in records if r["repeat"] == 2]
    assert r1_order == [sc["id"] for sc in shuffle_scenarios_for_repeat(holdout_scenarios, 123, 1)]
    assert r2_order == [sc["id"] for sc in shuffle_scenarios_for_repeat(holdout_scenarios, 123, 2)]


def test_summarize_breakdown_by_subset():
    assert scenario_subset("slurm_healthy_idle") == "base"
    assert scenario_subset("k8s_multi_cluster_concurrent") == "extended"
    assert scenario_subset("holdout_k8s_over_provisioned") == "holdout"
    assert scenario_subset("inv_k8s_impossible_pod_request") == "investigation"
    assert scenario_subset("txt_k8s_taint_unschedulable") == "textual"

    rows = [
        {"arm": "agent", "scenario": "slurm_healthy_idle", "status": "ok", "tp": 0, "fp": 0, "fn": 0, "expected": [], "latency_s": 1.0},
        {"arm": "agent", "scenario": "k8s_multi_cluster_concurrent", "status": "ok", "tp": 2, "fp": 0, "fn": 0, "expected": [{}], "latency_s": 2.0},
        {"arm": "agent", "scenario": "holdout_k8s_over_provisioned", "status": "ok", "tp": 1, "fp": 0, "fn": 0, "expected": [{}], "latency_s": 1.5},
        {"arm": "agent", "scenario": "holdout_k8s_under_provisioned", "status": "ok", "tp": 0, "fp": 0, "fn": 1, "expected": [{}], "latency_s": 1.5},
        {"arm": "agent", "scenario": "inv_k8s_cordoned_node", "status": "ok", "tp": 0, "fp": 0, "fn": 0, "expected": [], "latency_s": 1.2},
    ]
    by_subset = {(b["arm"], b["subset"]): b for b in breakdown_by_subset(rows)}
    assert by_subset[("agent", "base")]["exact"] == 1
    assert by_subset[("agent", "base")]["acc"] == "100.0%"
    assert by_subset[("agent", "extended")]["exact"] == 1
    assert by_subset[("agent", "extended")]["acc"] == "100.0%"
    assert by_subset[("agent", "holdout")]["exact"] == 1
    assert by_subset[("agent", "holdout")]["valid"] == 2
    assert by_subset[("agent", "holdout")]["acc"] == "50.0%"
    assert by_subset[("agent", "investigation")]["exact"] == 1
    assert by_subset[("agent", "investigation")]["acc"] == "100.0%"


def test_expected_facts_observations_and_override_metrics(monkeypatch, tmp_path):
    facts = score_expected_substrings(
        expected_facts=["ml-train-pod", "1000", "9", "missing-fact"],
        expected_observations=["failed", "5", "tcc-b"],
        cross_cluster_summary="Pod ML-TRAIN-POD requested 1000 CPUs with 4,294,967,296.0 bytes memory.",
        findings=[{"explanation": "Insufficient node CPU."}],
        observations=[{"cluster": "hpc-1", "text": "Observed 15 FAILED jobs and 5 pending."}],
    )
    assert facts == {
        "expected_facts_matched": 2,
        "expected_facts_total": 4,
        "expected_obs_matched": 2,
        "expected_obs_total": 3,
    }
    # Ensure "9" does not match inside "4,294,967,296.0" and "5" does not match inside "15"
    no_digit_leak = score_expected_substrings(
        expected_facts=["9", "4", "0"],
        expected_observations=["5"],
        cross_cluster_summary="Memory capacity is 4,294,967,296.0 bytes.",
        findings=[],
        observations=[{"cluster": "hpc-1", "text": "Observed 15 jobs."}],
    )
    assert no_digit_leak["expected_facts_matched"] == 0
    assert no_digit_leak["expected_obs_matched"] == 0

    # Paraphrased observation text with literal evidence in observations[].evidence
    ev_match = score_expected_substrings(
        expected_facts=["manifest unknown", "24.00"],
        expected_observations=["manifest unknown", "cuda out of memory"],
        cross_cluster_summary="Image pull failure and OOM job detected.",
        findings=[],
        observations=[
            {
                "cluster": "tcc-b",
                "text": "Pod image could not be fetched from registry.",
                "evidence": {"reason": "Failed", "message": "rpc error: manifest unknown"},
            },
            {
                "cluster": "hpc-1",
                "text": "Slurm job exited due to GPU memory exhaustion.",
                "evidence": {"log_tail": "RuntimeError: CUDA out of memory. Tried to allocate 24.00 GiB"},
            },
        ],
    )
    assert ev_match == {
        "expected_facts_matched": 2,
        "expected_facts_total": 2,
        "expected_obs_matched": 2,
        "expected_obs_total": 2,
    }

    trace = [
        {
            "tool": "run_rule_checks",
            "arguments": {"cluster": "tcc-a"},
            "result": json.dumps({
                "cluster": "tcc-a",
                "data": {
                    "orchestrator": "kubernetes",
                    "checks": [
                        {
                            "classification": "over_provisioned",
                            "met": True,
                            "findings": [
                                {"cluster": "tcc-a", "scope": "node", "resource": "kwok-node-1", "classification": "over_provisioned"}
                            ],
                        },
                        {
                            "classification": "stranded_capacity",
                            "met": False,
                            "findings": [],
                        },
                    ],
                },
            }),
        },
        {
            "tool": "run_rule_checks",
            "arguments": {"cluster": "hpc-1"},
            "result": json.dumps({
                "cluster": "hpc-1",
                "data": {
                    "orchestrator": "slurm",
                    "checks": [
                        {
                            "classification": "capacity_unavailable",
                            "met": True,
                            "findings": [
                                {"cluster": "hpc-1", "scope": "cluster", "resource": "hpc-1", "classification": "capacity_unavailable"}
                            ],
                        }
                    ],
                },
            }),
        },
    ]
    cands = extract_rule_check_candidates(trace)
    assert cands == [
        ("tcc-a", "node", "kwok-node-1", "over_provisioned"),
        ("hpc-1", "cluster", "hpc-1", "capacity_unavailable"),
    ]
    # Agent keeps tcc-a finding, discards hpc-1 finding, and adds a stranded_capacity finding
    preds = [
        {"cluster": "tcc-a", "scope": "node", "resource": "kwok-node-1", "classification": "over_provisioned"},
        {"cluster": "tcc-a", "scope": "cluster", "resource": "tcc-a", "classification": "stranded_capacity"},
    ]
    assert compute_override_counts(cands, preds) == (1, 1)

    # End-to-end check on run_evaluation.main() for an investigation scenario with agent arm
    out_path = tmp_path / "inv.jsonl"
    sc = next(s for s in SCENARIOS if s["id"] == "inv_k8s_impossible_pod_request")
    monkeypatch.setitem(sc, "setup", lambda: None)
    monkeypatch.setitem(sc, "wait_s", 0)
    monkeypatch.setattr(run_eval_mod, "reset_slurm", lambda: None)
    monkeypatch.setattr(run_eval_mod, "reset_k8s", lambda require_secondary=False: None)
    monkeypatch.setattr(run_eval_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        run_eval_mod.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0] if a else [], 0, stdout="", stderr=""),
    )

    class _FakeLLM:
        model = "fake-llm"
        temperature = 0.0
        base_url = "https://example.test/v1"

    monkeypatch.setattr(run_eval_mod, "LLMClient", lambda temperature=0.0: _FakeLLM())
    monkeypatch.setattr(
        run_eval_mod,
        "run_agent",
        lambda task, llm, tools=None, max_steps=8: {
            "diagnosis": {
                "cross_cluster_summary": "Cluster tcc-a has pending pod ml-train-pod requesting 1000 CPUs.",
                "summary": "Cluster tcc-a has pending pod ml-train-pod requesting 1000 CPUs.",
                "findings": [
                    {
                        "cluster": "tcc-a",
                        "scope": "cluster",
                        "resource": "tcc-a",
                        "classification": "stranded_capacity",
                        "evidence": {"pending_min": 1, "cpu_idle": 32.0},
                        "explanation": "Pod ml-train-pod requests 1000 CPUs while total idle CPU is 32.0.",
                    }
                ],
                "observations": [],
            },
            "report": "Cluster tcc-a has pending pod ml-train-pod requesting 1000 CPUs.",
            "steps": 3,
            "trace": [
                {
                    "tool": "run_rule_checks",
                    "arguments": {"cluster": "tcc-a", "window_s": 30},
                    "result": json.dumps({
                        "cluster": "tcc-a",
                        "data": {
                            "orchestrator": "kubernetes",
                            "checks": [
                                {
                                    "classification": "stranded_capacity",
                                    "met": True,
                                    "findings": [
                                        {"cluster": "tcc-a", "scope": "cluster", "resource": "tcc-a", "classification": "stranded_capacity"}
                                    ],
                                }
                            ],
                        },
                    }),
                },
                {
                    "tool": "list_pending_workloads",
                    "arguments": {"cluster": "tcc-a"},
                    "result": json.dumps({
                        "cluster": "tcc-a",
                        "data": {
                            "workloads": [{"name": "ml-train-pod", "requests": {"cpu_cores": 1000.0}}],
                            "total_pending": 1,
                        },
                    }),
                },
                {"tool": "submit_diagnosis", "arguments": {}, "result": "accepted"},
            ],
            "stats": [{"model": "fake-llm", "prompt_tokens": 10, "completion_tokens": 5, "retries": 0}],
            "error": None,
        },
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_evaluation",
            "--arms",
            "agent",
            "--suite",
            "investigation",
            "--only",
            "inv_k8s_impossible_pod_request",
            "--out",
            str(out_path),
        ],
    )
    run_eval_mod.main()

    rec = json.loads(out_path.read_text(encoding="utf-8").strip())
    assert rec["observations"] == []
    assert "ml-train-pod" in rec["cross_cluster_summary"]
    assert rec["expected_facts_matched"] == 2
    assert rec["expected_facts_total"] == 2
    assert rec["expected_obs_matched"] == 0
    assert rec["expected_obs_total"] == 0
    assert rec["rule_check_candidates"] == [["tcc-a", "cluster", "tcc-a", "stranded_capacity"]]
    assert rec["override_discarded"] == 0
    assert rec["override_added"] == 0
    assert rec["recommendations_count"] == 0


def test_summarize_supports_v5_and_v6_investigation_metrics(tmp_path, monkeypatch, capsys):
    # v5-style log without new investigation fields
    v5_path = tmp_path / "v5.jsonl"
    v5_rows = [
        {
            "arm": "agent",
            "scenario": "slurm_healthy_idle",
            "category": "negative",
            "status": "ok",
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "expected": [],
            "predictions": [],
            "latency_s": 1.0,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "trace": [{"tool": "list_clusters", "result": "{}"}],
        },
        {
            "arm": "deterministic",
            "scenario": "slurm_healthy_idle",
            "category": "negative",
            "status": "ok",
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "expected": [],
            "predictions": [],
            "latency_s": 0.1,
            "trace": [],
        },
    ]
    v5_path.write_text("\n".join(json.dumps(r) for r in v5_rows) + "\n", encoding="utf-8")

    monkeypatch.setattr("sys.argv", ["summarize", "--input", str(v5_path)])
    summarize_mod.main()
    v5_out = capsys.readouterr().out
    assert "7. INVESTIGATION, OVERRIDE & EXPLANATION METRICS" in v5_out
    assert summarize_investigation_metrics([v5_rows[0]])["facts"] == "N/A"
    assert summarize_investigation_metrics([v5_rows[0]])["override"] == "N/A"
    assert summarize_investigation_metrics([v5_rows[0]])["recs"] == "N/A"

    # v6-style log with investigation fields
    v6_path = tmp_path / "v6.jsonl"
    v6_rows = [
        {
            "arm": "agent",
            "scenario": "inv_slurm_failed_jobs_burst",
            "category": "negative",
            "status": "ok",
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "expected": [],
            "predictions": [],
            "cross_cluster_summary": "Cluster hpc-1 observed 12 failed jobs.",
            "observations": [{"cluster": "hpc-1", "text": "Observed 12 failed jobs.", "evidence": {"failed": 12}}],
            "expected_facts_matched": 1,
            "expected_facts_total": 1,
            "expected_obs_matched": 1,
            "expected_obs_total": 1,
            "rule_check_candidates": [["hpc-1", "cluster", "hpc-1", "capacity_pressure"]],
            "override_discarded": 1,
            "override_added": 0,
            "recommendations_count": 0,
            "latency_s": 2.0,
            "prompt_tokens": 50,
            "completion_tokens": 20,
            "trace": [
                {"tool": "get_metric_history", "result": json.dumps({"max": 12})},
                {"tool": "submit_diagnosis", "result": "accepted"},
            ],
        }
    ]
    v6_path.write_text(json.dumps(v6_rows[0]) + "\n", encoding="utf-8")

    inv_metrics = summarize_investigation_metrics(v6_rows)
    assert inv_metrics["facts"] == "1/1 (100.0%)"
    assert inv_metrics["obs"] == "1/1 (100.0%)"
    assert inv_metrics["override"] == "disc=1/1 (100.0%), add=0/1 (0.0%)"
    assert inv_metrics["recs"] == "0"
    assert inv_metrics["grounding"] == "100.0%"

    monkeypatch.setattr("sys.argv", ["summarize", "--input", str(v6_path)])
    summarize_mod.main()
    v6_out = capsys.readouterr().out
    assert "1/1 (100.0%)" in v6_out
    assert "disc=1/1 (100.0%), add=0/1 (0.0%)" in v6_out


def test_textual_expectations_summarize_suite_filter_and_resume(tmp_path, monkeypatch, capsys):
    by_id = {sc["id"]: sc for sc in SCENARIOS}
    assert by_id["txt_k8s_image_pull_error"]["expected"] == []
    assert by_id["txt_slurm_oom_stderr"]["expected"] == []
    assert [e["classification"] for e in by_id["txt_k8s_taint_unschedulable"]["expected"]] == ["stranded_capacity"]
    assert [e["classification"] for e in by_id["txt_slurm_partition_limit"]["expected"]] == ["stranded_capacity"]

    # summarize --suite filter
    mixed_path = tmp_path / "mixed.jsonl"
    mixed_rows = [
        {"arm": "agent", "scenario": "slurm_healthy_idle", "category": "negative", "status": "ok", "tp": 0, "fp": 0, "fn": 0, "expected": [], "predictions": [], "latency_s": 1.0, "trace": []},
        {"arm": "agent", "scenario": "txt_slurm_oom_stderr", "category": "negative", "status": "ok", "tp": 0, "fp": 0, "fn": 0, "expected": [], "predictions": [], "latency_s": 1.5, "trace": []},
    ]
    mixed_path.write_text("\n".join(json.dumps(r) for r in mixed_rows) + "\n", encoding="utf-8")

    monkeypatch.setattr("sys.argv", ["summarize", "--input", str(mixed_path), "--suite", "textual"])
    summarize_mod.main()
    txt_out = capsys.readouterr().out
    assert "txt_slurm_oom_stderr" in txt_out
    assert "slurm_healthy_idle" not in txt_out

    # run_evaluation --resume skips already recorded status=='ok' (repeat, scenario, arm) and retries errors
    out_path = tmp_path / "resume.jsonl"
    out_path.write_text(
        "\n".join([
            json.dumps({"repeat": 1, "scenario": "slurm_healthy_idle", "arm": "deterministic", "status": "ok"}),
            json.dumps({"repeat": 1, "scenario": "slurm_healthy_idle", "arm": "template", "status": "error"}),
        ]) + "\n",
        encoding="utf-8",
    )
    sc = by_id["slurm_healthy_idle"]
    monkeypatch.setitem(sc, "setup", lambda: None)
    monkeypatch.setitem(sc, "wait_s", 0)
    monkeypatch.setattr(run_eval_mod, "reset_slurm", lambda: None)
    monkeypatch.setattr(run_eval_mod, "reset_k8s", lambda require_secondary=False: None)
    monkeypatch.setattr(run_eval_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        run_eval_mod.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0] if a else [], 0, stdout="", stderr=""),
    )
    monkeypatch.setattr("sys.argv", ["run_evaluation", "--arms", "deterministic", "--only", "slurm_healthy_idle", "--repeats", "1", "--output", str(out_path), "--resume"])
    run_eval_mod.main()
    resumed_rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(resumed_rows) == 1
    assert resumed_rows[0]["arm"] == "deterministic"
