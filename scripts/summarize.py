"""Summarize JSONL evaluation results by arm, scenario category, and scenario."""
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def load_records(path: str | Path, run_id: str | None = None) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    records: list[dict] = []
    with p.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if run_id is not None and rec.get("run_id") != run_id:
                continue
            records.append(rec)
    return records


def _is_failed(rec: dict) -> bool:
    if rec.get("status") == "error":
        return True
    if rec.get("status") == "ok":
        return False
    return rec.get("error") is not None or rec.get("predictions") is None


def _mean_std_ci(values: list[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    mean = statistics.mean(values)
    if len(values) < 2:
        return mean, 0.0, 0.0
    std = statistics.stdev(values)
    ci95 = 1.96 * std / math.sqrt(len(values))
    return mean, std, ci95


def compute_group_stats(records: list[dict]) -> dict:
    runs = len(records)
    valid_recs = [r for r in records if not _is_failed(r)]
    failures = runs - len(valid_recs)
    valid = len(valid_recs)

    tp = sum(int(r.get("tp") or 0) for r in valid_recs)
    fp = sum(int(r.get("fp") or 0) for r in valid_recs)
    fn = sum(int(r.get("fn") or 0) for r in valid_recs)

    exact_matches = sum(1 for r in valid_recs if (r.get("fp") or 0) == 0 and (r.get("fn") or 0) == 0)
    fp_runs = sum(1 for r in valid_recs if (r.get("fp") or 0) > 0)

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if valid > 0 else None)
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if valid > 0 else None)
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else (0.0 if valid > 0 else None)
    )

    latencies = [float(r["latency_s"]) for r in records if r.get("latency_s") is not None]
    tokens = [
        float((r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0))
        for r in records
        if r.get("prompt_tokens") is not None or r.get("completion_tokens") is not None
    ]

    lat_mean, lat_std, lat_ci = _mean_std_ci(latencies)
    tok_mean, tok_std, tok_ci = _mean_std_ci(tokens)

    return {
        "runs": runs,
        "valid": valid,
        "failures": failures,
        "fail_rate": (failures / runs) if runs > 0 else 0.0,
        "exact_acc": (exact_matches / valid) if valid > 0 else None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fp_rate": (fp_runs / valid) if valid > 0 else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "latency_mean": lat_mean,
        "latency_std": lat_std,
        "latency_ci95": lat_ci,
        "tokens_mean": tok_mean,
        "tokens_std": tok_std,
        "tokens_ci95": tok_ci,
    }


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:5.1f}%" if val is not None else "   N/A"


def _fmt_stat(mean: float | None, std: float | None, ci: float | None, dec: int = 2) -> str:
    if mean is None:
        return "N/A"
    return f"{mean:.{dec}f} ± {std:.{dec}f} (CI95 ±{ci:.{dec}f})"


def format_summary(records: list[dict]) -> str:
    if not records:
        return "No evaluation records found."

    lines: list[str] = []

    def append_table(title: str, grouped: dict[tuple[str, ...], list[dict]], key_headers: list[str]) -> None:
        lines.append(f"\n=== {title} ===")
        header = (
            " | ".join(f"{h:<18}" for h in key_headers)
            + " |  runs | valid | exact_acc |   prec |    rec |     f1 | fp_rate | fail_rate | latency_s                    | tokens"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for key in sorted(grouped):
            st = compute_group_stats(grouped[key])
            key_str = " | ".join(f"{k:<18}" for k in key)
            prec = f"{st['precision']:6.3f}" if st["precision"] is not None else "   N/A"
            rec = f"{st['recall']:6.3f}" if st["recall"] is not None else "   N/A"
            f1 = f"{st['f1']:6.3f}" if st["f1"] is not None else "   N/A"
            lat_s = _fmt_stat(st["latency_mean"], st["latency_std"], st["latency_ci95"], dec=3)
            tok_s = _fmt_stat(st["tokens_mean"], st["tokens_std"], st["tokens_ci95"], dec=1)
            lines.append(
                f"{key_str} | {st['runs']:>5} | {st['valid']:>5} | {_fmt_pct(st['exact_acc']):>9} | "
                f"{prec} | {rec} | {f1} | {_fmt_pct(st['fp_rate']):>7} | {_fmt_pct(st['fail_rate']):>9} | "
                f"{lat_s:<28} | {tok_s}"
            )

    by_arm: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    by_cat: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    by_sc: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for r in records:
        arm = str(r.get("arm", "unknown"))
        cat = str(r.get("category", "unknown"))
        sc = str(r.get("scenario", "unknown"))
        by_arm[(arm,)].append(r)
        by_cat[(arm, cat)].append(r)
        by_sc[(sc, arm)].append(r)

    append_table("Summary by Arm", by_arm, ["arm"])
    append_table("Summary by Arm and Category", by_cat, ["arm", "category"])
    append_table("Summary by Scenario and Arm", by_sc, ["scenario", "arm"])
    return "\n".join(lines).lstrip("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize TCC evaluation JSONL results.")
    parser.add_argument("--input", default="results/eval_runs.jsonl", help="Path to JSONL evaluation log.")
    parser.add_argument("--run-id", default=None, help="Optional run_id filter.")
    args = parser.parse_args()

    records = load_records(args.input, run_id=args.run_id)
    print(format_summary(records))


if __name__ == "__main__":
    main()
