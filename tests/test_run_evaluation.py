import json

from scripts.run_evaluation import SCENARIOS, metrics_from_counts, score_predictions
from scripts.summarize import compute_group_stats, format_summary, load_records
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


def test_summarize_computes_metrics_and_formats_tables(tmp_path):
    log_path = tmp_path / "eval_runs.jsonl"
    records = [
        {
            "run_id": "r1",
            "arm": "deterministic",
            "category": "positive",
            "scenario": "s1",
            "status": "ok",
            "tp": 1,
            "fp": 0,
            "fn": 0,
            "latency_s": 0.1,
            "error": None,
        },
        {
            "run_id": "r1",
            "arm": "agent",
            "category": "positive",
            "scenario": "s1",
            "status": "ok",
            "tp": 1,
            "fp": 1,
            "fn": 0,
            "latency_s": 2.0,
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "error": None,
        },
        {
            "run_id": "r1",
            "arm": "agent",
            "category": "negative",
            "scenario": "s2",
            "status": "error",
            "tp": None,
            "fp": None,
            "fn": None,
            "latency_s": 4.0,
            "prompt_tokens": 200,
            "completion_tokens": 50,
            "error": "timeout",
        },
    ]
    for rec in records:
        append_record(log_path, rec)

    loaded = load_records(log_path, run_id="r1")
    assert len(loaded) == 3

    agent_stats = compute_group_stats([r for r in loaded if r["arm"] == "agent"])
    assert agent_stats["runs"] == 2
    assert agent_stats["valid"] == 1
    assert agent_stats["failures"] == 1
    assert agent_stats["fail_rate"] == 0.5
    assert agent_stats["exact_acc"] == 0.0
    assert agent_stats["fp_rate"] == 1.0
    assert agent_stats["precision"] == 0.5
    assert agent_stats["recall"] == 1.0
    assert agent_stats["latency_mean"] == 3.0
    assert agent_stats["tokens_mean"] == 200.0

    summary_text = format_summary(loaded)
    assert "Summary by Arm" in summary_text
    assert "Summary by Arm and Category" in summary_text
    assert "Summary by Scenario and Arm" in summary_text
    assert "deterministic" in summary_text
    assert "agent" in summary_text
