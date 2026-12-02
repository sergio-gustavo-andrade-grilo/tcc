"""Controlled multi-orchestrator scenario runner and evaluation harness (Slurm + Kubernetes/KWOK)."""
import argparse
import subprocess
import time

from tcc.agent import run_agent
from tcc.baseline import run_deterministic
from tcc.llm import LLMClient
from tcc.runlog import append_record

SLURM_COMPOSE = [
    "docker",
    "compose",
    "-p",
    "slurm",
    "-f",
    "infra/slurm/docker-compose.yaml",
    "exec",
    "-T",
    "controller",
]

K8S_CONTEXT = "kwok-tcc-a"
K8S_CLUSTER = "tcc-a"
SLURM_CLUSTER = "hpc-1"


def _slurm_exec(cmd: str) -> None:
    subprocess.run([*SLURM_COMPOSE, "bash", "-lc", cmd], check=True, stdout=subprocess.DEVNULL)


def _kubectl_apply(manifest: str) -> None:
    subprocess.run(
        ["kubectl", "--context", K8S_CONTEXT, "apply", "-f", "-"],
        input=manifest,
        text=True,
        check=True,
        stdout=subprocess.DEVNULL,
    )


def reset_slurm() -> None:
    _slurm_exec("scancel --user=root >/dev/null 2>&1 || true")
    _slurm_exec(
        "for n in compute-1 compute-2; do "
        "scontrol update nodename=$n state=resume >/dev/null 2>&1 || true; "
        "done"
    )


def reset_k8s() -> None:
    subprocess.run(
        ["kubectl", "--context", K8S_CONTEXT, "delete", "pods", "--all", "--force", "--grace-period=0"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["kubectl", "--context", K8S_CONTEXT, "delete", "node", "kwok-node-1", "kwok-node-2", "kwok-node-3", "--ignore-not-found"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["kubectl", "--context", K8S_CONTEXT, "apply", "-f", "infra/kwok/config/nodes.yaml"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

def _k8s_node(name: str, cpu: str = "4") -> str:
    return f"""apiVersion: v1
kind: Node
metadata:
  name: {name}
  annotations:
    node.alpha.kubernetes.io/ttl: "0"
    kwok.x-k8s.io/node: fake
  labels:
    type: kwok
    kubernetes.io/hostname: {name}
status:
  allocatable:
    cpu: "{cpu}"
    memory: 32Gi
    pods: "110"
  capacity:
    cpu: "{cpu}"
    memory: 32Gi
    pods: "110"
"""


def _k8s_pod_on_node(name: str, node: str, req_cpu: str, use_cpu: str) -> str:
    return f"""apiVersion: v1
kind: Pod
metadata:
  name: {name}
  annotations:
    kwok.x-k8s.io/usage-cpu: "{use_cpu}"
    kwok.x-k8s.io/usage-memory: "1Gi"
spec:
  nodeName: {node}
  containers:
  - name: app
    image: nginx
    resources:
      requests:
        cpu: "{req_cpu}"
        memory: 2Gi
"""

def _k8s_pod(name: str, req_cpu: str, req_mem: str, use_cpu: str, use_mem: str) -> str:
    return f"""apiVersion: v1
kind: Pod
metadata:
  name: {name}
  annotations:
    kwok.x-k8s.io/usage-cpu: "{use_cpu}"
    kwok.x-k8s.io/usage-memory: "{use_mem}"
spec:
  containers:
  - name: app
    image: nginx
    resources:
      requests:
        cpu: "{req_cpu}"
        memory: "{req_mem}"
"""


SCENARIOS = [
    # ==================== SLURM SCENARIOS (hpc-1: 2 nodes x 4 CPUs = 8 CPUs) ====================
    {
        "id": "slurm_healthy_idle",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "negative",
        "window_s": 45,
        "wait_s": 50,
        "setup": lambda: None,
        "expected": [],
    },
    {
        "id": "slurm_healthy_normal_load",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "negative",
        "window_s": 45,
        "wait_s": 50,
        "setup": lambda: [_slurm_exec('sbatch -c1 -o /dev/null --wrap "sleep 180"') for _ in range(4)],
        "expected": [],
    },
    {
        "id": "slurm_boundary_full_no_queue",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "boundary",
        "window_s": 45,
        "wait_s": 50,
        "setup": lambda: [_slurm_exec('sbatch -c1 -o /dev/null --wrap "sleep 180"') for _ in range(8)],
        "expected": [],
    },
    {
        "id": "slurm_negative_held_job",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "negative",
        "window_s": 45,
        "wait_s": 50,
        "setup": lambda: _slurm_exec('sbatch --hold -c2 -o /dev/null --wrap "sleep 180"'),
        "expected": [],
    },
    {
        "id": "slurm_positive_capacity_pressure",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "positive",
        "window_s": 45,
        "wait_s": 55,
        "setup": lambda: [_slurm_exec('sbatch -c1 -o /dev/null --wrap "sleep 180"') for _ in range(9)],
        "expected": [{"cluster": SLURM_CLUSTER, "classification": "capacity_pressure"}],
    },
    {
        "id": "slurm_positive_stranded_capacity",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "positive",
        "window_s": 45,
        "wait_s": 55,
        "setup": lambda: (
            _slurm_exec('sbatch -w compute-1 -c3 -o /dev/null --wrap "sleep 180"'),
            _slurm_exec('sbatch -w compute-2 -c3 -o /dev/null --wrap "sleep 180"'),
            _slurm_exec('sbatch -c2 --wrap "sleep 180"'),
        ),
        "expected": [{"cluster": SLURM_CLUSTER, "classification": "stranded_capacity"}],
    },
    {
        "id": "slurm_positive_capacity_unavailable",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "positive",
        "window_s": 45,
        "wait_s": 55,
        "setup": lambda: _slurm_exec("scontrol update nodename=compute-2 state=drain reason=maintenance"),
        "expected": [{"cluster": SLURM_CLUSTER, "classification": "capacity_unavailable"}],
    },
    {
        "id": "slurm_transient_burst_filtered",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "transient",
        "window_s": 60,
        "wait_s": 45,
        "setup": lambda: [_slurm_exec('sbatch -c1 -o /dev/null --wrap "sleep 20"') for _ in range(9)],
        "expected": [],
    },
    # ==================== KUBERNETES SCENARIOS (tcc-a: kwok-node-1 = 32 CPUs) ====================
    {
        "id": "k8s_healthy_well_sized",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "negative",
        "window_s": 30,
        "wait_s": 40,
        "setup": lambda: _kubectl_apply(_k8s_pod("well-sized", "16", "32Gi", "10", "16Gi")),
        "expected": [],
    },
    {
        "id": "k8s_positive_over_provisioned",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "positive",
        "window_s": 30,
        "wait_s": 40,
        "setup": lambda: _kubectl_apply(_k8s_pod("over-prov", "26", "32Gi", "1", "2Gi")),
        "expected": [{"cluster": K8S_CLUSTER, "classification": "over_provisioned"}],
    },
    {
        "id": "k8s_positive_under_provisioned",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "positive",
        "window_s": 30,
        "wait_s": 40,
        "setup": lambda: _kubectl_apply(_k8s_pod("under-prov", "16", "32Gi", "29", "16Gi")),
        "expected": [{"cluster": K8S_CLUSTER, "classification": "under_provisioned"}],
    },
    {
        "id": "k8s_positive_capacity_pressure",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "positive",
        "window_s": 30,
        "wait_s": 45,
        "setup": lambda: _kubectl_apply(
            "---\n".join([
                _k8s_pod("fill-node", "30", "32Gi", "24", "16Gi"),
                _k8s_pod("pending-pod", "4", "8Gi", "1", "1Gi"),
            ])
        ),
        "expected": [{"cluster": K8S_CLUSTER, "classification": "capacity_pressure"}],
    },
    {
        "id": "k8s_positive_stranded_capacity",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "positive",
        "window_s": 30,
        "wait_s": 45,
        "setup": lambda: (
            subprocess.run(
                ["kubectl", "--context", K8S_CONTEXT, "delete", "node", "kwok-node-1", "--ignore-not-found"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ),
            _kubectl_apply(
                "---\n".join([
                    _k8s_node("kwok-node-1", "2"),
                    _k8s_node("kwok-node-2", "2"),
                    _k8s_node("kwok-node-3", "2"),
                    _k8s_pod_on_node("fill-n1", "kwok-node-1", "1", "0.8"),
                    _k8s_pod_on_node("fill-n2", "kwok-node-2", "1", "0.8"),
                    _k8s_pod_on_node("fill-n3", "kwok-node-3", "1", "0.8"),
                    _k8s_pod("pending-2cpu", "2", "4Gi", "1", "1Gi"),
                ])
            ),
        ),
        "expected": [{"cluster": K8S_CLUSTER, "classification": "stranded_capacity"}],
    },
]


def score_predictions(predicted: list[dict], expected: list[dict]) -> tuple[int, int, int]:
    pred_set = {(f["cluster"], f["classification"]) for f in predicted}
    exp_set = {(f["cluster"], f["classification"]) for f in expected}
    return len(pred_set & exp_set), len(pred_set - exp_set), len(exp_set - pred_set)


def metrics_from_counts(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled multi-orchestrator evaluation suite.")
    parser.add_argument("--arms", nargs="+", default=["deterministic", "agent"], choices=["deterministic", "agent"])
    parser.add_argument("--orchestrator", choices=["all", "slurm", "kubernetes"], default="all")
    parser.add_argument("--only", nargs="*", help="Optional subset of scenario IDs to run.")
    parser.add_argument("--out", default="results/eval_runs.jsonl")
    args = parser.parse_args()

    scenarios = [
        s for s in SCENARIOS
        if (args.orchestrator == "all" or s["orchestrator"] == args.orchestrator)
        and (not args.only or s["id"] in args.only)
    ]
    llm = LLMClient(temperature=0.0) if "agent" in args.arms else None

    totals = {
        arm: {"tp": 0, "fp": 0, "fn": 0, "latencies": [], "prompt_tokens": 0, "completion_tokens": 0}
        for arm in args.arms
    }

    try:
        for sc in scenarios:
            print(f"\n=== Scenario: {sc['id']} [{sc['orchestrator']}/{sc['category']}] ===")
            if sc["orchestrator"] == "slurm":
                reset_slurm()
            else:
                reset_k8s()
            time.sleep(16)
            sc["setup"]()
            if sc["orchestrator"] == "slurm":
                subprocess.run([*SLURM_COMPOSE, "bash", "-lc", "sinfo -N -h && squeue -h"], check=False)
            print(f"Waiting {sc['wait_s']}s for window_s={sc['window_s']}s stabilization...")
            time.sleep(sc["wait_s"])

            if "deterministic" in args.arms:
                t0 = time.perf_counter()
                rep = run_deterministic(clusters=[sc["cluster"]], window_s=sc["window_s"])
                lat = round(time.perf_counter() - t0, 3)
                preds = [f.model_dump() for f in rep.findings]
                tp, fp, fn = score_predictions(preds, sc["expected"])
                totals["deterministic"]["tp"] += tp
                totals["deterministic"]["fp"] += fp
                totals["deterministic"]["fn"] += fn
                totals["deterministic"]["latencies"].append(lat)
                print(f"  [deterministic] preds={preds} | TP={tp} FP={fp} FN={fn} | {lat}s")
                append_record(args.out, {"arm": "deterministic", "orchestrator": sc["orchestrator"], "scenario": sc["id"], "predictions": preds, "expected": sc["expected"], "tp": tp, "fp": fp, "fn": fn, "latency_s": lat})

            if "agent" in args.arms and llm is not None:
                task = (
                    f"Inspect cluster '{sc['cluster']}' using window_s={sc['window_s']} and submit the structured diagnosis."
                )
                t0 = time.perf_counter()
                out = run_agent(task, llm)
                lat = round(time.perf_counter() - t0, 3)
                preds = (out["diagnosis"] or {}).get("findings", [])
                tp, fp, fn = score_predictions(preds, sc["expected"])
                p_tok = sum(s.get("prompt_tokens") or 0 for s in out["stats"])
                c_tok = sum(s.get("completion_tokens") or 0 for s in out["stats"])
                totals["agent"]["tp"] += tp
                totals["agent"]["fp"] += fp
                totals["agent"]["fn"] += fn
                totals["agent"]["latencies"].append(lat)
                totals["agent"]["prompt_tokens"] += p_tok
                totals["agent"]["completion_tokens"] += c_tok
                print(f"  [agent] preds={preds} | TP={tp} FP={fp} FN={fn} | {lat}s | tokens={p_tok}+{c_tok}")
                append_record(args.out, {"arm": "agent", "orchestrator": sc["orchestrator"], "scenario": sc["id"], "predictions": preds, "expected": sc["expected"], "tp": tp, "fp": fp, "fn": fn, "latency_s": lat, "prompt_tokens": p_tok, "completion_tokens": c_tok, "error": out["error"]})
    finally:
        reset_slurm()

    print("\n" + "=" * 70)
    print(f"SUMMARY (orchestrator={args.orchestrator})")
    print("=" * 70)
    for arm, st in totals.items():
        m = metrics_from_counts(st["tp"], st["fp"], st["fn"])
        avg_lat = round(sum(st["latencies"]) / len(st["latencies"]), 3) if st["latencies"] else 0.0
        print(
            f"{arm:<15} P={m['precision']:.2f} R={m['recall']:.2f} F1={m['f1']:.2f} "
            f"(TP={m['tp']} FP={m['fp']} FN={m['fn']}) | avg_lat={avg_lat}s | "
            f"tokens={st['prompt_tokens']}/{st['completion_tokens']}"
        )


if __name__ == "__main__":
    main()  