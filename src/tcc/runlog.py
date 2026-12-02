import json
from datetime import datetime, timezone
from pathlib import Path


def append_record(path: str | Path, record: dict) -> None:
    """One JSON line per run: the raw material for the evaluation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")