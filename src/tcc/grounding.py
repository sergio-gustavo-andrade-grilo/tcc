"""Numeric extraction and grounding verification shared by validation and evaluation."""
import json
import math
import re
from typing import Any

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.-])(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![A-Za-z0-9_-]|\.\d)(%?)")
_BYTES_DIVISORS = (float(1024**3), float(10**9))


def extract_numbers_with_precision(value: Any) -> list[tuple[float, bool, int | None]]:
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
            clean_num = match.group(1).replace(",", "")
            decimals = len(clean_num.split(".", 1)[1]) if "." in clean_num else 0
            found.append((float(clean_num), bool(match.group(2)), decimals))
        return found
    if isinstance(value, dict):
        for item in value.values():
            found.extend(extract_numbers_with_precision(item))
        return found
    if isinstance(value, (list, tuple)):
        for item in value:
            found.extend(extract_numbers_with_precision(item))
    return found


def extract_numbers_recursive(value: Any) -> list[tuple[float, bool]]:
    """Recursively extract (number, is_percent) pairs from nested dicts, lists, scalars, and strings."""
    return [(num, is_pct) for num, is_pct, _ in extract_numbers_with_precision(value)]


def _extract_raw_numbers_from_text(text: str) -> list[tuple[str, float, bool, int]]:
    """Extract (raw_token, value, is_percent, decimal_places) from free text."""
    found: list[tuple[str, float, bool, int]] = []
    for match in _NUMBER_RE.finditer(text):
        raw_num = match.group(1)
        clean_num = raw_num.replace(",", "")
        pct = match.group(2)
        decimals = len(clean_num.split(".", 1)[1]) if "." in clean_num else 0
        found.append((f"{raw_num}{pct}", float(clean_num), bool(pct), decimals))
    return found


def extract_tool_numbers_from_outputs(tool_outputs: list[Any] | Any) -> list[float]:
    """Collect all numeric values from arbitrary tool output payloads or JSON strings."""
    items = tool_outputs if isinstance(tool_outputs, list) else [tool_outputs]
    nums: list[float] = []
    for raw_result in items:
        payload: Any = raw_result
        if isinstance(raw_result, str):
            try:
                payload = json.loads(raw_result)
            except ValueError:
                payload = raw_result
        nums.extend(val for val, _ in extract_numbers_recursive(payload))
    return nums


def extract_tool_numbers(trace: list[dict]) -> list[float]:
    """Collect all numeric values returned by diagnostic tools (excluding submit_diagnosis)."""
    outputs = [
        step.get("result")
        for step in trace
        if step.get("tool") != "submit_diagnosis"
    ]
    return extract_tool_numbers_from_outputs(outputs)


def is_trivial_small_int(val: float, is_percent: bool, max_abs: int = 10) -> bool:
    """Ignore small bare integers in prose so counts/rule numbers don't skew grounding."""
    return not is_percent and val.is_integer() and abs(val) <= max_abs


def is_number_grounded(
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
        if not is_percent and abs(ref) >= 1024**2:
            for divisor in _BYTES_DIVISORS:
                if math.isclose(val, ref / divisor, rel_tol=1e-2, abs_tol=abs_tol):
                    return True
    return False


def _collect_ungrounded_tokens(
    value: Any,
    tool_nums: list[float],
    trivial_ints: frozenset[int],
    ungrounded: list[str],
) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        num = float(value)
        if not math.isfinite(num):
            return
        if num.is_integer() and int(num) in trivial_ints:
            return
        if not is_number_grounded(num, False, tool_nums, decimals=None):
            ungrounded.append(str(value))
        return
    if isinstance(value, str):
        for raw_token, val, is_pct, decimals in _extract_raw_numbers_from_text(value):
            if not is_pct and val.is_integer() and int(val) in trivial_ints:
                continue
            if not is_number_grounded(val, is_pct, tool_nums, decimals=decimals):
                ungrounded.append(raw_token)
        return
    if isinstance(value, dict):
        for item in value.values():
            _collect_ungrounded_tokens(item, tool_nums, trivial_ints, ungrounded)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _collect_ungrounded_tokens(item, tool_nums, trivial_ints, ungrounded)


def find_ungrounded_numbers(
    text: Any,
    tool_outputs: list[Any] | Any,
    trivial_ints: frozenset[int] = frozenset({0, 1, 2, 3}),
) -> list[str]:
    """Return raw numeric tokens in text or nested evidence values not supported by tool_outputs."""
    tool_nums = extract_tool_numbers_from_outputs(tool_outputs)
    ungrounded: list[str] = []
    _collect_ungrounded_tokens(text, tool_nums, trivial_ints, ungrounded)
    return ungrounded


def check_numeric_grounding(record: dict) -> dict[str, Any]:
    """Verify recursively whether numbers in summaries, explanations, observations, and evidence appear in trace tool outputs."""
    trace = record.get("trace") or []
    tool_steps = [s for s in trace if s.get("tool") != "submit_diagnosis"]
    if not tool_steps:
        return {"grounded": 0, "total": 0, "rate": None, "ungrounded": []}

    tool_nums = extract_tool_numbers(trace)

    summary = record.get("summary")
    cross_cluster_summary = record.get("cross_cluster_summary")
    findings = record.get("predictions")
    observations = record.get("observations")

    accepted = [
        s for s in trace
        if s.get("tool") == "submit_diagnosis" and s.get("result") == "accepted" and isinstance(s.get("arguments"), dict)
    ]
    if accepted:
        args = accepted[-1]["arguments"]
        if summary is None:
            summary = args.get("summary")
        if cross_cluster_summary is None:
            cross_cluster_summary = args.get("cross_cluster_summary")
        if findings is None:
            findings = args.get("findings")
        if observations is None:
            observations = args.get("observations")

    summary_texts: list[str] = []
    for text in (summary, cross_cluster_summary):
        if isinstance(text, str) and text and text not in summary_texts:
            summary_texts.append(text)

    reported: list[tuple[float, bool, int | None]] = []
    for text in summary_texts:
        reported.extend(
            (val, is_pct, decimals)
            for val, is_pct, decimals in extract_numbers_with_precision(text)
            if not is_trivial_small_int(val, is_pct)
        )
    for finding in findings or []:
        if not isinstance(finding, dict):
            continue
        if "evidence" in finding:
            reported.extend(extract_numbers_with_precision(finding["evidence"]))
        explanation = finding.get("explanation")
        if isinstance(explanation, str) and explanation:
            reported.extend(
                (val, is_pct, decimals)
                for val, is_pct, decimals in extract_numbers_with_precision(explanation)
                if not is_trivial_small_int(val, is_pct)
            )
    for obs in observations or []:
        if isinstance(obs, dict):
            obs_text = obs.get("text")
            if isinstance(obs_text, str) and obs_text:
                reported.extend(
                    (val, is_pct, decimals)
                    for val, is_pct, decimals in extract_numbers_with_precision(obs_text)
                    if not is_trivial_small_int(val, is_pct)
                )

    grounded = 0
    ungrounded: list[float] = []
    for val, is_pct, decimals in reported:
        if is_number_grounded(val, is_pct, tool_nums, decimals=decimals):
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
