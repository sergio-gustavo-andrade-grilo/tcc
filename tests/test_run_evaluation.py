import json
import subprocess

from scripts import run_evaluation as run_eval_mod
from scripts.run_evaluation import (
    SCENARIOS,
    _agent_eval_metadata,
    metrics_from_counts,
    scenario_suite,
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
    assert len(SCENARIOS) == 23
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
    assert any(sc["orchestrator"] == "multi" for sc in SCENARIOS)

    suites = [scenario_suite(sc) for sc in SCENARIOS]
    assert suites.count("base") == 16
    assert suites.count("extended") == 1
    assert suites.count("holdout") == 6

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

    rows = [
        {"arm": "agent", "scenario": "slurm_healthy_idle", "status": "ok", "tp": 0, "fp": 0, "fn": 0, "expected": [], "latency_s": 1.0},
        {"arm": "agent", "scenario": "k8s_multi_cluster_concurrent", "status": "ok", "tp": 2, "fp": 0, "fn": 0, "expected": [{}], "latency_s": 2.0},
        {"arm": "agent", "scenario": "holdout_k8s_over_provisioned", "status": "ok", "tp": 1, "fp": 0, "fn": 0, "expected": [{}], "latency_s": 1.5},
        {"arm": "agent", "scenario": "holdout_k8s_under_provisioned", "status": "ok", "tp": 0, "fp": 0, "fn": 1, "expected": [{}], "latency_s": 1.5},
    ]
    by_subset = {(b["arm"], b["subset"]): b for b in breakdown_by_subset(rows)}
    assert by_subset[("agent", "base")]["exact"] == 1
    assert by_subset[("agent", "base")]["acc"] == "100.0%"
    assert by_subset[("agent", "extended")]["exact"] == 1
    assert by_subset[("agent", "extended")]["acc"] == "100.0%"
    assert by_subset[("agent", "holdout")]["exact"] == 1
    assert by_subset[("agent", "holdout")]["valid"] == 2
    assert by_subset[("agent", "holdout")]["acc"] == "50.0%"
