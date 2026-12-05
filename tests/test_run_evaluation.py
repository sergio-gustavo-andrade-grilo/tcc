import json

from scripts.run_evaluation import SCENARIOS, _agent_eval_metadata, metrics_from_counts, score_predictions
from scripts.summarize import (
    check_numeric_grounding,
    extract_numbers_recursive,
    mean_std,
    micro_prf,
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
    assert "k8s_boundary_full_no_pending" in ids
    assert "slurm_positive_draining_with_pending" in ids
    assert any(sc["orchestrator"] == "multi" for sc in SCENARIOS)

    for sc in SCENARIOS:
        for exp in sc["expected"]:
            assert {"cluster", "scope", "resource", "classification"} <= set(exp.keys())
            orch = "kubernetes" if exp["cluster"] == "tcc-a" else "slurm"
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
    assert res["total"] == 7
    assert res["grounded"] == 7
    assert res["rate"] == 1.0
    assert res["ungrounded"] == []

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
