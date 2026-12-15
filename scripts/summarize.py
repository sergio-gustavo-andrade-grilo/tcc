#!/usr/bin/env python3
import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from tcc.grounding import check_numeric_grounding, extract_numbers_recursive

CLASSIFICATIONS = (
    "over_provisioned",
    "under_provisioned",
    "capacity_pressure",
    "stranded_capacity",
    "capacity_unavailable",
)
SCOPES = ("cluster", "node")
EXTENDED_SCENARIO_IDS = {"k8s_multi_cluster_concurrent"}
SUBSETS = ("base", "extended", "holdout", "investigation", "textual")


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def micro_prf(tp: int, fp: int, fn: int, has_positives: bool) -> tuple[str, str, str]:
    if not has_positives and tp == 0 and fn == 0:
        return ("N/A", "N/A", "N/A")
    p = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return (f"{p:.3f}", f"{r:.3f}", f"{f1:.3f}")


def mean_std(vals: list[float]) -> str:
    if not vals:
        return "N/A"
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.2f} ± {s:.2f}"


def summarize_group(rows: list[dict]) -> dict:
    n = len(rows)
    valid = [r for r in rows if r.get("status") == "ok"]
    n_valid = len(valid)
    exact = sum(1 for r in valid if r.get("fp", 0) == 0 and r.get("fn", 0) == 0)
    first_try = sum(
        1
        for r in valid
        if sum(1 for s in r.get("trace", []) if s.get("tool") == "submit_diagnosis") <= 1
    )

    tp = sum(r.get("tp", 0) for r in valid)
    fp = sum(r.get("fp", 0) for r in valid)
    fn = sum(r.get("fn", 0) for r in valid)
    has_pos = any(len(r.get("expected", [])) > 0 for r in valid)
    p_str, r_str, f1_str = micro_prf(tp, fp, fn, has_pos)

    lo, hi = wilson_ci(exact, n_valid)
    lats = [float(r["latency_s"]) for r in valid if "latency_s" in r]
    toks = [
        int(r.get("prompt_tokens", 0)) + int(r.get("completion_tokens", 0))
        for r in valid
        if "prompt_tokens" in r
    ]

    g_grounded = 0
    g_total = 0
    for r in valid:
        g = check_numeric_grounding(r)
        g_grounded += g["grounded"]
        g_total += g["total"]
    grounding_rate = (g_grounded / g_total) if g_total > 0 else None

    return {
        "n": n,
        "valid": n_valid,
        "first_try": first_try,
        "exact": exact,
        "wilson": f"[{lo*100:.1f}%, {hi*100:.1f}%]",
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "p": p_str,
        "r": r_str,
        "f1": f1_str,
        "lat": mean_std(lats),
        "tokens": mean_std(toks) if any(toks) else "0",
        "grounded_nums": g_grounded,
        "reported_nums": g_total,
        "grounding_rate": grounding_rate,
        "grounding": f"{grounding_rate * 100:.1f}%" if grounding_rate is not None else "N/A",
    }


def _finding_key(finding: dict) -> tuple[str, str, str, str]:
    return (
        finding["cluster"],
        finding["scope"],
        finding["resource"],
        finding["classification"],
    )


def breakdown_by_finding_field(
    rows: list[dict],
    field: str,
    ordered_values: tuple[str, ...],
) -> list[dict]:
    """Compute TP/FP/FN/Support/P/R/F1 grouped by a finding attribute ('classification' or 'scope')."""
    idx = {"cluster": 0, "scope": 1, "resource": 2, "classification": 3}[field]
    valid = [r for r in rows if r.get("status") == "ok"]
    tp_by_val: Counter[str] = Counter()
    fp_by_val: Counter[str] = Counter()
    fn_by_val: Counter[str] = Counter()

    for r in valid:
        pred_counts = Counter(_finding_key(f) for f in (r.get("predictions") or []))
        exp_counts = Counter(_finding_key(f) for f in (r.get("expected") or []))
        for k, cnt in (pred_counts & exp_counts).items():
            tp_by_val[k[idx]] += cnt
        for k, cnt in (pred_counts - exp_counts).items():
            fp_by_val[k[idx]] += cnt
        for k, cnt in (exp_counts - pred_counts).items():
            fn_by_val[k[idx]] += cnt

    seen = set(tp_by_val) | set(fp_by_val) | set(fn_by_val)
    values = list(ordered_values) + sorted(seen - set(ordered_values))
    results = []
    for val in values:
        tp, fp, fn = tp_by_val[val], fp_by_val[val], fn_by_val[val]
        support = tp + fn
        p_str, r_str, f1_str = micro_prf(tp, fp, fn, support > 0)
        results.append({
            "value": val,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "p": p_str,
            "r": r_str,
            "f1": f1_str,
        })
    return results


def scenario_subset(scenario_id: str) -> str:
    """Classify a scenario identifier into 'base', 'extended', 'holdout', 'investigation', or 'textual'."""
    if scenario_id.startswith("txt_"):
        return "textual"
    if scenario_id.startswith("inv_"):
        return "investigation"
    if scenario_id.startswith("holdout_"):
        return "holdout"
    if scenario_id in EXTENDED_SCENARIO_IDS:
        return "extended"
    return "base"


def summarize_investigation_metrics(rows: list[dict]) -> dict:
    """Aggregate expected_facts, expected_observations, override, recommendations, and grounding metrics."""
    valid = [r for r in rows if r.get("status") == "ok"]
    summary = summarize_group(rows)

    facts_matched = sum(r.get("expected_facts_matched") or 0 for r in valid if r.get("expected_facts_total"))
    facts_total = sum(r.get("expected_facts_total") or 0 for r in valid if r.get("expected_facts_total"))
    obs_matched = sum(r.get("expected_obs_matched") or 0 for r in valid if r.get("expected_obs_total"))
    obs_total = sum(r.get("expected_obs_total") or 0 for r in valid if r.get("expected_obs_total"))

    has_override = any(
        "rule_check_candidates" in r or r.get("override_discarded") is not None
        for r in valid
    )
    cand_total = sum(
        len(r.get("rule_check_candidates") or [])
        for r in valid
        if "rule_check_candidates" in r
    )
    ov_discarded = sum(
        r.get("override_discarded") or 0
        for r in valid
        if r.get("override_discarded") is not None
    )
    ov_added = sum(
        r.get("override_added") or 0
        for r in valid
        if r.get("override_added") is not None
    )

    has_recs = any(r.get("recommendations_count") is not None for r in valid)
    recs_total = sum(
        r.get("recommendations_count") or 0
        for r in valid
        if r.get("recommendations_count") is not None
    )

    if not has_override:
        override_str = "N/A"
    elif cand_total > 0:
        override_str = (
            f"disc={ov_discarded}/{cand_total} ({ov_discarded / cand_total * 100:.1f}%), "
            f"add={ov_added}/{cand_total} ({ov_added / cand_total * 100:.1f}%)"
        )
    else:
        override_str = f"disc={ov_discarded}/0, add={ov_added}/0"

    return {
        "facts_matched": facts_matched,
        "facts_total": facts_total,
        "facts": f"{facts_matched}/{facts_total} ({facts_matched / facts_total * 100:.1f}%)" if facts_total > 0 else "N/A",
        "obs_matched": obs_matched,
        "obs_total": obs_total,
        "obs": f"{obs_matched}/{obs_total} ({obs_matched / obs_total * 100:.1f}%)" if obs_total > 0 else "N/A",
        "candidates_total": cand_total if has_override else None,
        "override_discarded": ov_discarded if has_override else None,
        "override_added": ov_added if has_override else None,
        "override": override_str,
        "recommendations_count": recs_total if has_recs else None,
        "recs": str(recs_total) if has_recs else "N/A",
        "grounding": summary["grounding"],
    }


def breakdown_by_subset(rows: list[dict]) -> list[dict]:
    """Compute exact-match accuracy and micro-averaged metrics by arm and scenario subset."""
    arms = sorted({r["arm"] for r in rows})
    row_subsets = {r.get("suite") or scenario_subset(r.get("scenario", "")) for r in rows}
    subsets = [s for s in SUBSETS if s in row_subsets] + sorted(row_subsets - set(SUBSETS))
    results: list[dict] = []
    for arm in arms:
        for subset in subsets:
            sub = [
                r for r in rows
                if r["arm"] == arm and (r.get("suite") or scenario_subset(r.get("scenario", ""))) == subset
            ]
            if not sub:
                continue
            s = summarize_group(sub)
            acc = (s["exact"] / s["valid"]) if s["valid"] > 0 else None
            results.append({
                "arm": arm,
                "subset": subset,
                **s,
                "accuracy": acc,
                "acc": f"{acc * 100:.1f}%" if acc is not None else "N/A",
            })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize TCC evaluation runs.")
    parser.add_argument("--input", default="results/eval_runs.jsonl", help="Path to JSONL file")
    parser.add_argument(
        "--suite",
        choices=["all", *SUBSETS],
        default="all",
        help="Optional suite filter ('base', 'extended', 'holdout', 'investigation', 'textual', or 'all').",
    )
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
    if args.suite != "all":
        rows = [
            r for r in rows
            if (r.get("suite") or scenario_subset(r.get("scenario", ""))) == args.suite
        ]
    arms = sorted({r["arm"] for r in rows})

    print("=" * 106)
    print("1. SUMMARY BY ARM (MICRO-AVERAGED)")
    print("=" * 106)
    header = f"{'Arm':<14} {'Valid':<8} {'1stTry':<8} {'Exact':<10} {'Wilson95':<17} {'TP/FP/FN':<11} {'P':<6} {'R':<6} {'F1':<6} {'Ground':<8} {'Lat(s)':<14} {'Tokens'}"
    print(header)
    print("-" * 106)
    for arm in arms:
        s = summarize_group([r for r in rows if r["arm"] == arm])
        print(
            f"{arm:<14} {s['valid']}/{s['n']:<5} {s['first_try']}/{s['valid']:<5} "
            f"{s['exact']}/{s['valid']:<7} {s['wilson']:<17} "
            f"{s['tp']}/{s['fp']}/{s['fn']:<7} {s['p']:<6} {s['r']:<6} {s['f1']:<6} {s['grounding']:<8} "
            f"{s['lat']:<14} {s['tokens']}"
        )

    print("\n" + "=" * 96)
    print("2. SUMMARY BY ARM AND CATEGORY (FP COUNT ON NEGATIVE/BOUNDARY/TRANSIENT)")
    print("=" * 96)
    cats = sorted({r.get("category", "unknown") for r in rows})
    print(f"{'Arm':<14} {'Category':<12} {'Exact':<10} {'TP/FP/FN':<11} {'P':<6} {'R':<6} {'F1':<6} {'Lat(s)'}")
    print("-" * 96)
    for arm in arms:
        for cat in cats:
            sub = [r for r in rows if r["arm"] == arm and r.get("category") == cat]
            if not sub:
                continue
            s = summarize_group(sub)
            print(
                f"{arm:<14} {cat:<12} {s['exact']}/{s['valid']:<7} "
                f"{s['tp']}/{s['fp']}/{s['fn']:<7} {s['p']:<6} {s['r']:<6} {s['f1']:<6} {s['lat']}"
            )

    print("\n" + "=" * 96)
    print("3. SUMMARY BY SCENARIO AND ARM (k/n EXACT MATCH)")
    print("=" * 96)
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    print(f"{'Scenario':<38} {'Arm':<14} {'Exact':<8} {'TP/FP/FN':<11} {'P':<6} {'R':<6} {'F1':<6} {'Lat(s)'}")
    print("-" * 96)
    for sc in scenarios:
        for arm in arms:
            sub = [r for r in rows if r["scenario"] == sc and r["arm"] == arm]
            if not sub:
                continue
            s = summarize_group(sub)
            print(
                f"{sc:<38} {arm:<14} {s['exact']}/{s['valid']:<5} "
                f"{s['tp']}/{s['fp']}/{s['fn']:<7} {s['p']:<6} {s['r']:<6} {s['f1']:<6} {s['lat']}"
            )

    print("\n" + "=" * 96)
    print("4. SUMMARY BY ARM AND CLASSIFICATION")
    print("=" * 96)
    print(f"{'Arm':<14} {'Classification':<24} {'Support':<8} {'TP/FP/FN':<11} {'P':<6} {'R':<6} {'F1'}")
    print("-" * 96)
    for arm in arms:
        arm_rows = [r for r in rows if r["arm"] == arm]
        for b in breakdown_by_finding_field(arm_rows, "classification", CLASSIFICATIONS):
            print(
                f"{arm:<14} {b['value']:<24} {b['support']:<8} "
                f"{b['tp']}/{b['fp']}/{b['fn']:<7} {b['p']:<6} {b['r']:<6} {b['f1']}"
            )

    print("\n" + "=" * 96)
    print("5. SUMMARY BY ARM AND SCOPE")
    print("=" * 96)
    print(f"{'Arm':<14} {'Scope':<24} {'Support':<8} {'TP/FP/FN':<11} {'P':<6} {'R':<6} {'F1'}")
    print("-" * 96)
    for arm in arms:
        arm_rows = [r for r in rows if r["arm"] == arm]
        for b in breakdown_by_finding_field(arm_rows, "scope", SCOPES):
            print(
                f"{arm:<14} {b['value']:<24} {b['support']:<8} "
                f"{b['tp']}/{b['fp']}/{b['fn']:<7} {b['p']:<6} {b['r']:<6} {b['f1']}"
            )

    print("\n" + "=" * 106)
    print("6. SUMMARY BY ARM AND SUBSET (BASE / EXTENDED / HOLDOUT)")
    print("=" * 106)
    print(f"{'Arm':<14} {'Subset':<12} {'Exact':<10} {'Acc':<8} {'Wilson95':<17} {'TP/FP/FN':<11} {'P':<6} {'R':<6} {'F1':<6} {'Lat(s)'}")
    print("-" * 106)
    for b in breakdown_by_subset(rows):
        print(
            f"{b['arm']:<14} {b['subset']:<12} {b['exact']}/{b['valid']:<7} {b['acc']:<8} "
            f"{b['wilson']:<17} {b['tp']}/{b['fp']}/{b['fn']:<7} "
            f"{b['p']:<6} {b['r']:<6} {b['f1']:<6} {b['lat']}"
        )

    print("\n" + "=" * 116)
    print("7. INVESTIGATION, OVERRIDE & EXPLANATION METRICS")
    print("=" * 116)
    print(f"{'Arm':<14} {'Facts':<18} {'Observations':<18} {'Override (disc / add)':<40} {'Recs':<8} {'Ground'}")
    print("-" * 116)
    for arm in arms:
        inv = summarize_investigation_metrics([r for r in rows if r["arm"] == arm])
        print(
            f"{arm:<14} {inv['facts']:<18} {inv['obs']:<18} "
            f"{inv['override']:<40} {inv['recs']:<8} {inv['grounding']}"
        )


if __name__ == "__main__":
    main()
