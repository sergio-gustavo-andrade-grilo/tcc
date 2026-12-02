import json
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED_JSON = HERE / "hpc-seed1.json"
OUT_DIR = HERE / "slurm_dump_seed1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIM_START = datetime(2025, 1, 1, 0, 0, 0)


def fmt_dt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def fmt_timelimit(seconds: float) -> str:
    total = max(1, int(round(seconds)))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days > 0:
        return f"{days}-{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def main() -> None:
    data = json.loads(SEED_JSON.read_text(encoding="utf-8"))
    params = data.get("params", {})
    num_nodes = int(params["nodes"])
    duration_s = float(params["duration_s"])
    jobs = data["jobs"]

    # 1. slurm.conf mínimo de 64 nós (n1..n64 no padrão default)
    slurm_conf = (
        f"NodeName=n[1-{num_nodes}] CPUs=1 State=UNKNOWN\n"
        f"PartitionName=standard Nodes=n[1-{num_nodes}] Default=YES State=UP\n"
    )
    (OUT_DIR / "slurm.conf").write_text(slurm_conf, encoding="utf-8")

    # 2. sacct_jobs.csv delimitado por '|' com as colunas esperadas pelo SlurmDataReader
    header = (
        "JobID|Submit|Start|End|State|Partition|User|Account|"
        "ReqNodes|AllocNodes|Timelimit|QOS|JobName"
    )
    lines = [header]

    for idx, job in enumerate(jobs, start=1):
        submit_s = float(job["submit_s"])
        raw_runtime_s = float(job.get("runtime_s", 1.0))
        runtime_s = max(1.0, raw_runtime_s)
        estimate_s = max(runtime_s, float(job.get("estimate_s", runtime_s)))
        nodes = max(1, int(job["nodes"]))

        submit_dt = SIM_START + timedelta(seconds=submit_s)
        start_dt = submit_dt
        end_dt = start_dt + timedelta(seconds=runtime_s)

        job_id = str(idx)
        state = "TIMEOUT" if raw_runtime_s > float(job.get("estimate_s", runtime_s)) else "COMPLETED"
        user = f"user_{(idx % 20) + 1:02d}"
        account = f"acct_{(idx % 5) + 1:02d}"
        job_name = str(job.get("id", f"job-{idx:05d}"))

        lines.append(
            f"{job_id}|{fmt_dt(submit_dt)}|{fmt_dt(start_dt)}|{fmt_dt(end_dt)}|"
            f"{state}|standard|{user}|{account}|{nodes}|{nodes}|"
            f"{fmt_timelimit(estimate_s)}|normal|{job_name}"
        )

    (OUT_DIR / "sacct_jobs.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    sim_end = SIM_START + timedelta(seconds=duration_s)
    conf_yaml = (
        f'job_dump: "{OUT_DIR / "sacct_jobs.csv"}"\n'
        f'slurm_conf: "{OUT_DIR / "slurm.conf"}"\n'
        f'system: "default"\n'
        f'considered_partitions: ["standard"]\n'
        f"sim_start: '{fmt_dt(SIM_START)}'\n"
        f"sim_end: '{fmt_dt(sim_end)}'\n"
        f"initialize: False\n"
        f"Pdefault: 600\n"
    )
    (OUT_DIR / "seed1_conf.yaml").write_text(conf_yaml, encoding="utf-8")
    print(f"Gerados {len(jobs)} jobs e {num_nodes} nós em {OUT_DIR}/")


if __name__ == "__main__":
    main()
