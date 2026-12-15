import hashlib
import json
import subprocess
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from tcc.schema import DEFAULT_THRESHOLDS, ORCHESTRATOR_DIAGNOSES, DiagnosisReport, Thresholds


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def new_run_id() -> str:
    return str(uuid.uuid4())


@lru_cache(maxsize=1)
def git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return res.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def git_dirty() -> bool | None:
    try:
        res = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return bool(res.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return None


def thresholds_hash(thresholds: Thresholds = DEFAULT_THRESHOLDS) -> str:
    return sha256_text(json.dumps(asdict(thresholds), sort_keys=True))


@lru_cache(maxsize=1)
def schema_hash() -> str:
    payload = {
        "diagnosis_report": DiagnosisReport.model_json_schema(),
        "orchestrator_diagnoses": ORCHESTRATOR_DIAGNOSES,
    }
    return sha256_text(json.dumps(payload, sort_keys=True))


def reproducibility_metadata(
    model: str | None = None,
    prompt: str | None = None,
    thresholds: Thresholds = DEFAULT_THRESHOLDS,
    run_id: str | None = None,
) -> dict:
    return {
        "run_id": run_id,
        "model": model,
        "prompt_hash": sha256_text(prompt) if prompt is not None else None,
        "thresholds_hash": thresholds_hash(thresholds),
        "schema_hash": schema_hash(),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
    }


def append_record(path: str | Path, record: dict) -> None:
    """One JSON line per run: the raw material for the evaluation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()
