
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

WORKLOAD = Path("broker/scenarios/hpc-seed2-compressed.json")
LOCK_FILE = Path(__file__).resolve().with_suffix(".lock")


def main():
    with LOCK_FILE.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another workload submission process is already running.")
            sys.exit(1)

        data = json.loads(WORKLOAD.read_text())
        jobs = sorted(data["jobs"], key=lambda job: job["submit_s"])

        start = time.monotonic()

        print(f"Submitting {len(jobs)} jobs...", flush=True)

        for job in jobs:
            target_time = job["submit_s"]
            elapsed = time.monotonic() - start

            if target_time > elapsed:
                time.sleep(target_time - elapsed)

            runtime = job["runtime_s"]
            estimate = job["estimate_s"]

            script = f"""#!/bin/bash
#SBATCH --job-name={job['id']}
#SBATCH --nodes=1
#SBATCH --time={int(estimate // 3600):02d}:{int((estimate % 3600) // 60):02d}:{int(estimate % 60):02d}

sleep {runtime}
"""

            result = subprocess.run(
                ["sbatch"],
                input=script,
                text=True,
                capture_output=True,
                check=True,
            )

            print(
                f"{job['id']}: {result.stdout.strip()} "
                f"(runtime={runtime}s, limit={estimate}s)",
                flush=True,
            )

        print("All jobs submitted.", flush=True)


if __name__ == "__main__":
    main()

