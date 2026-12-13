#!/usr/bin/env python3
import argparse
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.-])(-?\d+(?:\.\d+)?)(?![A-Za-z0-9_-]|\.\d)(%?)")
CLASSIFICATIONS = (
    "over_provisioned",
    "under_provisioned",
    "capacity_pressure",
    "stranded_capacity",
    "capacity_unavailable",
)
SCOPES = ("cluster", "node")
EXTENDED_SCENARIO_IDS = {"k8s_multi_cluster_concurrent"}
SUBSETS = ("base", "extended", "holdout")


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


def _extract_numbers_with_precision(value: Any) -> list[tuple[float, bool, int | None]]:
    """Recursively extract (number, is_percent, decimal_places) from nested dicts, lists, scalars, and strings."""
    found: list[tuple[float, bool, int | None]] = []
    if isinstance(value, bool) or value is None:
        return found
    if isinstance(value, (int, float)):
        num = float(value)
        if math.isfinite(num):
            found.append((num, False, None))
        return found
    if isinstance(value, str):
        for match in _NUMBER_RE.finditer(value):
            raw_num = match.group(1)
            decimals = len(raw_num.split(".", 1)[1]) if "." in raw_num else 0
            found.append((float(raw_num), bool(match.group(2)), decimals))
        return found
    if isinstance(value, dict):
        for item in value.values():
            found.extend(_extract_numbers_with_precision(item))
        return found
    if isinstance(value, (list, tuple)):
        for item in value:
            found.extend(_extract_numbers_with_precision(item))
    return found


def extract_numbers_recursive(value: Any) -> list[tuple[float, bool]]:
    """Recursively extract (number, is_percent) pairs from nested dicts, lists, scalars, and strings."""
    return [(num, is_pct) for num, is_pct, _ in _extract_numbers_with_precision(value)]


def _extract_tool_numbers(trace: list[dict]) -> list[float]:
    """Collect all numeric values returned by diagnostic tools (excluding submit_diagnosis)."""
    nums: list[float] = []
    for step in trace:
        if step.get("tool") == "submit_diagnosis":
            continue
        raw_result = step.get("result")
        payload: Any = raw_result
        if isinstance(raw_result, str):
            try:
                payload = json.loads(raw_result)
            except ValueError:
                payload = raw_result
        nums.extend(val for val, _ in extract_numbers_recursive(payload))
    return nums


def _is_trivial_small_int(val: float, is_percent: bool) -> bool:
    """Ignore small bare integers in prose so counts/rule numbers don't skew grounding."""
    return not is_percent and val.is_integer() and abs(val) <= 10


def _is_number_grounded(
    val: float,
    is_percent: bool,
    tool_nums: list[float],
    decimals: int | None = None,
) -> bool:
    abs_tol = 1e-6
    if decimals is not None and decimals > 0:
        abs_tol = max(abs_tol, 0.5 * (10.0 ** (-decimals)) + 1e-9)
    pct_abs_tol = 1e-6
    if is_percent and decimals is not None:
        pct_abs_tol = max(pct_abs_tol, 0.5 * (10.0 ** (-(decimals + 2))) + 1e-9)

    for ref in tool_nums:
        if math.isclose(val, ref, rel_tol=1e-2, abs_tol=abs_tol):
            return True
        if is_percent and (
            math.isclose(val, ref, rel_tol=1e-2, abs_tol=abs_tol)
            or math.isclose(val / 100.0, ref, rel_tol=1e-2, abs_tol=pct_abs_tol)
        ):
            return True
    return False


def check_numeric_grounding(record: dict) -> dict[str, Any]:
    """Verify recursively whether numbers in summary and evidence appear in trace tool outputs."""
    trace = record.get("trace") or []
    tool_steps = [s for s in trace if s.get("tool") != "submit_diagnosis"]
    if not tool_steps:
        return {"grounded": 0, "total": 0, "rate": None, "ungrounded": []}

    tool_nums = _extract_tool_numbers(trace)

    summary = record.get("summary")
    findings = record.get("predictions")
    if summary is None or findings is None:
        accepted = [
            s for s in trace
            if s.get("tool") == "submit_diagnosis" and s.get("result") == "accepted" and isinstance(s.get("arguments"), dict)
        ]
        if accepted:
            args = accepted[-1]["arguments"]
            if summary is None:
                summary = args.get("summary")
            if findings is None:
                findings = args.get("findings")

    reported: list[tuple[float, bool, int | None]] = []
    if summary:
        reported.extend(
            (val, is_pct, decimals)
            for val, is_pct, decimals in _extract_numbers_with_precision(summary)
            if not _is_trivial_small_int(val, is_pct)
        )
    for finding in findings or []:
        if isinstance(finding, dict) and "evidence" in finding:
            reported.extend(_extract_numbers_with_precision(finding["evidence"]))

    grounded = 0
    ungrounded: list[float] = []
    for val, is_pct, decimals in reported:
        if _is_number_grounded(val, is_pct, tool_nums, decimals=decimals):
            grounded += 1
        else:
            ungrounded.append(val)

    total = len(reported)
    return {
        "grounded": grounded,
        "total": total,
        "rate": (grounded / total) if total > 0 else None,
        "ungrounded": ungrounded,
    }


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
    """Classify a scenario identifier into 'base', 'extended', or 'holdout'."""
    if scenario_id.startswith("holdout_"):
        return "holdout"
    if scenario_id in EXTENDED_SCENARIO_IDS:
        return "extended"
    return "base"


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
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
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


if __name__ == "__main__":
    main()
