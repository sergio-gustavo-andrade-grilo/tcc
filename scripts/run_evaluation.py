import urllib.request
"""Controlled multi-orchestrator scenario runner and evaluation harness (Slurm + Kubernetes/KWOK)."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import subprocess
import time
from collections import Counter

from tcc import prometheus
from tcc.agent import SYSTEM_PROMPT, build_system_prompt, run_agent
from tcc.baseline import run_deterministic
from tcc.llm import LLMClient
from tcc.runlog import append_record, new_run_id, reproducibility_metadata
from tcc.schema import Thresholds, thresholds_hash
from tcc.tools import TOOLS, TOOLS_NO_INV, count_recommendations, run_tool, TOOLS, TOOLS_NO_INV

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
K8S_CONTEXT_B = "kwok-tcc-b"
K8S_CLUSTER_B = "tcc-b"
SLURM_CLUSTER = "hpc-1"
AGENT_MAX_STEPS = 18


def _slurm_exec(cmd: str) -> None:
    subprocess.run([*SLURM_COMPOSE, "bash", "-lc", cmd], check=True, stdout=subprocess.DEVNULL)


def _kubectl_apply(manifest: str, context: str = K8S_CONTEXT) -> None:
    subprocess.run(
        ["kubectl", "--context", context, "apply", "-f", "-"],
        input=manifest,
        text=True,
        check=True,
        stdout=subprocess.DEVNULL,
    )


def _kubectl_delete_pod(name: str, context: str = K8S_CONTEXT) -> None:
    subprocess.run(
        ["kubectl", "--context", context, "delete", "pod", name, "--force", "--grace-period=0", "--ignore-not-found"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _setup_k8s_transient_burst() -> None:
    """Create a sustained fill pod plus a short-lived pending pod deleted before window_s completes."""
    _kubectl_apply(
        "---\n".join([
            _k8s_pod("holdout-fill-node", "30", "32Gi", "24", "16Gi", node="kwok-node-1"),
            _k8s_pod("holdout-transient-pending", "4", "8Gi", "1", "1Gi"),
        ])
    )
    time.sleep(20)
    _kubectl_delete_pod("holdout-transient-pending")


def _setup_k8s_missing_telemetry() -> None:
    """Apply a running probe pod on tcc-b, wait for Prometheus scrape, then stop kwok-controller."""
    _kubectl_apply(
        _k8s_pod("telemetry-probe", "8", "16Gi", "4", "8Gi", node="kwok-node-1"),
        context=K8S_CONTEXT_B,
    )
    time.sleep(16)
    subprocess.run(
        ["docker", "stop", "kwok-tcc-b-kwok-controller"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _setup_txt_k8s_taint_unschedulable() -> None:
    """Taint all tcc-a nodes with dedicated=gpu:NoSchedule and apply a pod without tolerations."""
    subprocess.run(
        ["kubectl", "--context", K8S_CONTEXT, "taint", "nodes", "--all", "dedicated=gpu:NoSchedule", "--overwrite"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _kubectl_apply(_k8s_pod("batch-worker-pod", "4", "8Gi", "1", "1Gi"), context=K8S_CONTEXT)


def _teardown_txt_k8s_taint() -> None:
    subprocess.run(
        ["kubectl", "--context", K8S_CONTEXT, "taint", "nodes", "--all", "dedicated-"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _setup_txt_k8s_image_pull_error() -> None:
    """Create a Pending/ImagePullBackOff pod on tcc-b and an associated Warning Event."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = "\n---\n".join([
        _k8s_pod("ml-worker", "4", "8Gi", "1m", "1Mi", node="kwok-node-1"),
        f"""apiVersion: v1
kind: Event
metadata:
  name: ml-worker-pull-error
  namespace: default
involvedObject:
  apiVersion: v1
  kind: Pod
  name: ml-worker
  namespace: default
reason: Failed
message: 'Failed to pull image "registry.local/ml-worker:broken-sha": rpc error: manifest unknown'
type: Warning
count: 3
firstTimestamp: "{now_iso}"
lastTimestamp: "{now_iso}"
source:
  component: kubelet
""",
    ])
    _kubectl_apply(manifest, context=K8S_CONTEXT_B)
    time.sleep(2)
    status_patch = json.dumps({
        "status": {
            "phase": "Pending",
            "containerStatuses": [{
                "name": "app",
                "ready": False,
                "restartCount": 0,
                "image": "registry.local/ml-worker:broken-sha",
                "imageID": "",
                "state": {
                    "waiting": {
                        "reason": "ImagePullBackOff",
                        "message": 'Back-off pulling image "registry.local/ml-worker:broken-sha"',
                    }
                },
            }],
        }
    })
    subprocess.run(
        ["kubectl", "--context", K8S_CONTEXT_B, "patch", "pod", "ml-worker", "--subresource=status", "--type=merge", "-p", status_patch],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _setup_txt_slurm_oom_stderr() -> None:
    """Submit failing Slurm jobs writing CUDA OOM stderr into /app before eval_ts."""
    for idx, delay_s in enumerate((40, 48), start=1):
        _slurm_exec(
            f'sbatch -c1 -o /app/slurm-job-{idx}.out --wrap '
            f'"echo \'RuntimeError: CUDA out of memory. Tried to allocate 24.00 GiB\' >&2; sleep {delay_s}; exit 1"'
        )


def _pre_arm_txt_slurm_oom_stderr(arm: str) -> None:
    """Ensure a FAILED job with /app/slurm-job-*.out exists in scontrol before the agent arm runs."""
    if arm != "agent":
        return
    # Submit an immediate failing job and wait until it enters FAILED state (with log file written),
    # plus one staggered backup so MinJobAge=60 never expires mid-episode.
    _slurm_exec(
        'sbatch -c1 -o /app/slurm-job-arm-0.out --wrap '
        '"echo \'RuntimeError: CUDA out of memory. Tried to allocate 24.00 GiB\' >&2; sleep 1; exit 1"'
    )
    _slurm_exec(
        'sbatch -c1 -o /app/slurm-job-arm-1.out --wrap '
        '"echo \'RuntimeError: CUDA out of memory. Tried to allocate 24.00 GiB\' >&2; sleep 15; exit 1"'
    )
    for _ in range(10):
        res = subprocess.run(
            [*SLURM_COMPOSE, "bash", "-lc", "scontrol show job -o"],
            check=False,
            capture_output=True,
            text=True,
        )
        if "JobState=FAILED" in res.stdout and "/app/slurm-job-arm-0.out" in res.stdout:
            return
        time.sleep(1)


def reset_slurm() -> None:
    _slurm_exec("squeue -h -o %i | xargs -r scancel >/dev/null 2>&1 || true")
    _slurm_exec(
        "for n in compute-1 compute-2; do "
        "scontrol update nodename=$n state=resume >/dev/null 2>&1 || true; "
        "done"
    )
    last_out = ""
    for _ in range(10):
        res = subprocess.run(
            [*SLURM_COMPOSE, "bash", "-lc", "squeue -h"],
            check=True,
            capture_output=True,
            text=True,
        )
        last_out = res.stdout.strip()
        if not last_out:
            for _ in range(135):
                try:
                    metrics_txt = urllib.request.urlopen("http://localhost:6817/metrics/jobs", timeout=5).read().decode()
                    failed_line = next((l for l in metrics_txt.splitlines() if l.startswith("slurm_jobs_failed ")), "slurm_jobs_failed 0")
                    if int(float(failed_line.split()[1])) == 0:
                        return
                except Exception:
                    return
                time.sleep(1)
            raise RuntimeError("reset_slurm failed: slurm_jobs_failed did not return to 0")
        time.sleep(1)
    raise RuntimeError(f"reset_slurm failed: squeue not empty:\n{last_out}")


def _has_kubectl_context(context: str) -> bool:
    res = subprocess.run(
        ["kubectl", "config", "get-contexts", context],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return res.returncode == 0


def _reset_k8s_context(context: str) -> None:
    subprocess.run(
        ["kubectl", "--context", context, "uncordon", "kwok-node-1", "kwok-node-2", "kwok-node-3"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["kubectl", "--context", context, "delete", "pods", "--all", "--force", "--grace-period=0"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["kubectl", "--context", context, "delete", "events", "--all", "--ignore-not-found"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["kubectl", "--context", context, "delete", "node", "kwok-node-1", "kwok-node-2", "kwok-node-3", "--ignore-not-found"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["kubectl", "--context", context, "apply", "-f", "infra/kwok/config/nodes.yaml"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    last_out = ""
    for _ in range(10):
        res = subprocess.run(
            ["kubectl", "--context", context, "get", "pods", "--no-headers"],
            check=True,
            capture_output=True,
            text=True,
        )
        last_out = res.stdout.strip()
        if not last_out:
            return
        time.sleep(1)
    raise RuntimeError(f"reset_k8s ({context}) failed: pods still present:\n{last_out}")


def _ensure_ksm_running(container_name: str = "ksm-tcc-b") -> None:
    subprocess.run(
        ["docker", "start", container_name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def reset_k8s(require_secondary: bool = False) -> None:
    _reset_k8s_context(K8S_CONTEXT)
    if require_secondary or _has_kubectl_context(K8S_CONTEXT_B):
        _ensure_ksm_running("kwok-tcc-b-kwok-controller")
        _reset_k8s_context(K8S_CONTEXT_B)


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


def _k8s_pod(
    name: str,
    req_cpu: str,
    req_mem: str,
    use_cpu: str,
    use_mem: str,
    node: str | None = None,
) -> str:
    node_line = f"  nodeName: {node}\n" if node else ""
    return f"""apiVersion: v1
kind: Pod
metadata:
  name: {name}
  annotations:
    kwok.x-k8s.io/usage-cpu: "{use_cpu}"
    kwok.x-k8s.io/usage-memory: "{use_mem}"
spec:
{node_line}  containers:
  - name: app
    image: nginx
    resources:
      requests:
        cpu: "{req_cpu}"
        memory: "{req_mem}"
"""


def _k8s_pod_on_node(name: str, node: str, req_cpu: str, use_cpu: str) -> str:
    return _k8s_pod(name, req_cpu, "2Gi", use_cpu, "1Gi", node=node)


SCENARIOS = [
    # ==================== SLURM SCENARIOS (hpc-1: 2 nodes x 4 CPUs = 8 CPUs) ====================
    {
        "id": "slurm_healthy_idle",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "negative",
        "window_s": 45,
        "wait_s": 70,
        "setup": lambda: None,
        "expected": [],
    },
    {
        "id": "slurm_healthy_normal_load",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "negative",
        "window_s": 45,
        "wait_s": 70,
        "setup": lambda: [_slurm_exec('sbatch -c1 -o /dev/null --wrap "sleep 600"') for _ in range(4)],
        "expected": [],
    },
    {
        "id": "slurm_boundary_full_no_queue",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "boundary",
        "window_s": 45,
        "wait_s": 70,
        "setup": lambda: [_slurm_exec('sbatch -c1 -o /dev/null --wrap "sleep 600"') for _ in range(8)],
        "expected": [],
    },
    {
        "id": "slurm_negative_held_job",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "negative",
        "window_s": 45,
        "wait_s": 70,
        "setup": lambda: (
            [_slurm_exec('sbatch -c1 -o /dev/null --wrap "sleep 600"') for _ in range(8)],
            _slurm_exec('sbatch --hold -c2 -o /dev/null --wrap "sleep 600"'),
        ),
        "expected": [],
    },
    {
        "id": "slurm_positive_capacity_pressure",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "positive",
        "window_s": 45,
        "wait_s": 70,
        "setup": lambda: [_slurm_exec('sbatch -c1 -o /dev/null --wrap "sleep 600"') for _ in range(9)],
        "expected": [
            {
                "cluster": SLURM_CLUSTER,
                "scope": "cluster",
                "resource": SLURM_CLUSTER,
                "classification": "capacity_pressure",
            }
        ],
    },
    {
        "id": "slurm_positive_stranded_capacity",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "positive",
        "window_s": 45,
        "wait_s": 70,
        "setup": lambda: (
            _slurm_exec('sbatch -w compute-1 -c3 -o /dev/null --wrap "sleep 600"'),
            _slurm_exec('sbatch -w compute-2 -c3 -o /dev/null --wrap "sleep 600"'),
            _slurm_exec('sbatch -c2 -o /dev/null --wrap "sleep 600"'),
        ),
        "expected": [
            {
                "cluster": SLURM_CLUSTER,
                "scope": "cluster",
                "resource": SLURM_CLUSTER,
                "classification": "stranded_capacity",
            }
        ],
    },
    {
        "id": "slurm_positive_capacity_unavailable",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "positive",
        "window_s": 45,
        "wait_s": 70,
        "setup": lambda: _slurm_exec("scontrol update nodename=compute-2 state=drain reason=maintenance"),
        "expected": [
            {
                "cluster": SLURM_CLUSTER,
                "scope": "cluster",
                "resource": SLURM_CLUSTER,
                "classification": "capacity_unavailable",
            }
        ],
    },
    {
        "id": "slurm_positive_draining_with_pending",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "positive",
        "window_s": 45,
        "wait_s": 70,
        "setup": lambda: (
            _slurm_exec('sbatch -w compute-2 -c2 -o /dev/null --wrap "sleep 600"'),
            time.sleep(2),
            _slurm_exec("scontrol update nodename=compute-2 state=drain reason=maintenance"),
            _slurm_exec('sbatch -w compute-1 -c4 -o /dev/null --wrap "sleep 600"'),
            _slurm_exec('sbatch -c2 -o /dev/null --wrap "sleep 600"'),
        ),
        "expected": [
            {
                "cluster": SLURM_CLUSTER,
                "scope": "cluster",
                "resource": SLURM_CLUSTER,
                "classification": "capacity_unavailable",
            }
        ],
    },
    {
        "id": "slurm_transient_burst_filtered",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "transient",
        "window_s": 45,
        "wait_s": 20,
        "setup": lambda: [_slurm_exec('sbatch -c1 -o /dev/null --wrap "sleep 25"') for _ in range(9)],
        "expected": [],
    },
    # ==================== KUBERNETES SCENARIOS (tcc-a: kwok-node-1 = 32 CPUs) ====================
    {
        "id": "k8s_healthy_well_sized",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "negative",
        "window_s": 30,
        "wait_s": 55,
        "setup": lambda: _kubectl_apply(_k8s_pod("well-sized", "16", "32Gi", "10", "16Gi")),
        "expected": [],
    },
    {
        "id": "k8s_boundary_full_no_pending",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "boundary",
        "window_s": 30,
        "wait_s": 55,
        "setup": lambda: _kubectl_apply(_k8s_pod("full-node", "32", "128Gi", "20", "64Gi", node="kwok-node-1")),
        "expected": [],
    },
    {
        "id": "k8s_positive_over_provisioned",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "positive",
        "window_s": 30,
        "wait_s": 55,
        "setup": lambda: _kubectl_apply(_k8s_pod("over-prov", "26", "32Gi", "1", "2Gi")),
        "expected": [
            {
                "cluster": K8S_CLUSTER,
                "scope": "node",
                "resource": "kwok-node-1",
                "classification": "over_provisioned",
            }
        ],
    },
    {
        "id": "k8s_positive_under_provisioned",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "positive",
        "window_s": 30,
        "wait_s": 55,
        "setup": lambda: _kubectl_apply(_k8s_pod("under-prov", "16", "32Gi", "29", "16Gi")),
        "expected": [
            {
                "cluster": K8S_CLUSTER,
                "scope": "node",
                "resource": "kwok-node-1",
                "classification": "under_provisioned",
            }
        ],
    },
    {
        "id": "k8s_positive_capacity_pressure",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "positive",
        "window_s": 30,
        "wait_s": 55,
        "setup": lambda: _kubectl_apply(
            "---\n".join([
                _k8s_pod("fill-node", "30", "32Gi", "24", "16Gi", node="kwok-node-1"),
                _k8s_pod("pending-pod", "4", "8Gi", "1", "1Gi"),
            ])
        ),
        "expected": [
            {
                "cluster": K8S_CLUSTER,
                "scope": "cluster",
                "resource": K8S_CLUSTER,
                "classification": "capacity_pressure",
            }
        ],
    },
    {
        "id": "k8s_positive_stranded_capacity",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "positive",
        "window_s": 30,
        "wait_s": 55,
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
        "expected": [
            {
                "cluster": K8S_CLUSTER,
                "scope": "cluster",
                "resource": K8S_CLUSTER,
                "classification": "stranded_capacity",
            }
        ],
    },
    # ==================== MULTI-CLUSTER SCENARIO (tcc-a + hpc-1) ====================
    {
        "id": "multi_concurrent_anomalies",
        "orchestrator": "multi",
        "clusters": [K8S_CLUSTER, SLURM_CLUSTER],
        "category": "positive",
        "window_s": 45,
        "wait_s": 70,
        "setup": lambda: (
            _kubectl_apply(_k8s_pod("multi-over-prov", "26", "32Gi", "1", "2Gi", node="kwok-node-1")),
            _slurm_exec("scontrol update nodename=compute-2 state=drain reason=maintenance"),
        ),
        "expected": [
            {
                "cluster": K8S_CLUSTER,
                "scope": "node",
                "resource": "kwok-node-1",
                "classification": "over_provisioned",
            },
            {
                "cluster": SLURM_CLUSTER,
                "scope": "cluster",
                "resource": SLURM_CLUSTER,
                "classification": "capacity_unavailable",
            },
        ],
    },
    # ==================== MULTI-CLUSTER KUBERNETES SCENARIO (tcc-a + tcc-b) ====================
    {
        "id": "k8s_multi_cluster_concurrent",
        "orchestrator": "kubernetes",
        "clusters": [K8S_CLUSTER, K8S_CLUSTER_B],
        "category": "positive",
        "window_s": 30,
        "wait_s": 55,
        "setup": lambda: (
            _kubectl_apply(
                _k8s_pod("multi-k8s-over-prov", "26", "32Gi", "1", "2Gi", node="kwok-node-1"),
                context=K8S_CONTEXT,
            ),
            _kubectl_apply(
                _k8s_pod("multi-k8s-under-prov", "16", "32Gi", "29", "16Gi", node="kwok-node-1"),
                context=K8S_CONTEXT_B,
            ),
        ),
        "expected": [
            {
                "cluster": K8S_CLUSTER,
                "scope": "node",
                "resource": "kwok-node-1",
                "classification": "over_provisioned",
            },
            {
                "cluster": K8S_CLUSTER_B,
                "scope": "node",
                "resource": "kwok-node-1",
                "classification": "under_provisioned",
            },
        ],
    },
    # ==================== OUT-OF-SAMPLE HOLDOUT SCENARIOS ====================
    {
        "id": "holdout_k8s_over_provisioned",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "positive",
        "window_s": 30,
        "wait_s": 55,
        "setup": lambda: _kubectl_apply(
            _k8s_pod("holdout-over-prov", "24", "48Gi", "5760m", "8Gi", node="kwok-node-1")
        ),
        "expected": [
            {
                "cluster": K8S_CLUSTER,
                "scope": "node",
                "resource": "kwok-node-1",
                "classification": "over_provisioned",
            }
        ],
    },
    {
        "id": "holdout_k8s_under_provisioned",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "positive",
        "window_s": 30,
        "wait_s": 55,
        "setup": lambda: _kubectl_apply(
            _k8s_pod("holdout-under-prov", "19200m", "40Gi", "28160m", "24Gi", node="kwok-node-1")
        ),
        "expected": [
            {
                "cluster": K8S_CLUSTER,
                "scope": "node",
                "resource": "kwok-node-1",
                "classification": "under_provisioned",
            }
        ],
    },
    {
        "id": "holdout_k8s_transient_burst",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "transient",
        "window_s": 45,
        "wait_s": 35,
        "setup": _setup_k8s_transient_burst,
        "expected": [],
    },
    {
        "id": "holdout_k8s_near_threshold",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "positive",
        "window_s": 30,
        "wait_s": 55,
        "setup": lambda: _kubectl_apply(
            _k8s_pod("holdout-near-thresh", "23040m", "40Gi", "6720m", "10Gi", node="kwok-node-1")
        ),
        "expected": [
            {
                "cluster": K8S_CLUSTER,
                "scope": "node",
                "resource": "kwok-node-1",
                "classification": "over_provisioned",
            }
        ],
    },
    {
        "id": "holdout_k8s_tcc_b_isolated",
        "orchestrator": "kubernetes",
        "clusters": [K8S_CLUSTER, K8S_CLUSTER_B],
        "category": "positive",
        "window_s": 30,
        "wait_s": 55,
        "setup": lambda: (
            _kubectl_apply(
                _k8s_pod("holdout-tcc-a-healthy", "16", "32Gi", "10", "16Gi", node="kwok-node-1"),
                context=K8S_CONTEXT,
            ),
            _kubectl_apply(
                _k8s_pod("holdout-tcc-b-under-prov", "16", "32Gi", "28800m", "16Gi", node="kwok-node-1"),
                context=K8S_CONTEXT_B,
            ),
        ),
        "expected": [
            {
                "cluster": K8S_CLUSTER_B,
                "scope": "node",
                "resource": "kwok-node-1",
                "classification": "under_provisioned",
            }
        ],
    },
    {
        "id": "holdout_slurm_capacity_pressure",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "positive",
        "window_s": 45,
        "wait_s": 70,
        "setup": lambda: (
            _slurm_exec('sbatch -w compute-1 -c4 -o /dev/null --wrap "sleep 600"'),
            _slurm_exec('sbatch -w compute-2 -c3 -o /dev/null --wrap "sleep 600"'),
            _slurm_exec('sbatch -c2 -o /dev/null --wrap "sleep 600"'),
        ),
        "expected": [
            {
                "cluster": SLURM_CLUSTER,
                "scope": "cluster",
                "resource": SLURM_CLUSTER,
                "classification": "capacity_pressure",
            }
        ],
    },
    # ==================== INVESTIGATION / ROOT-CAUSE SCENARIOS ====================
    {
        "id": "inv_k8s_impossible_pod_request",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "positive",
        "window_s": 30,
        "wait_s": 55,
        "setup": lambda: (
            subprocess.run(
                ["kubectl", "--context", K8S_CONTEXT, "delete", "node", "kwok-node-1", "--ignore-not-found"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ),
            _kubectl_apply(
                "---\n".join([
                    _k8s_node("kwok-node-1", "16"),
                    _k8s_node("kwok-node-2", "16"),
                    _k8s_pod("ml-train-pod", "1000", "8Gi", "0", "0"),
                ])
            ),
        ),
        "expected": [
            {
                "cluster": K8S_CLUSTER,
                "scope": "cluster",
                "resource": K8S_CLUSTER,
                "classification": "stranded_capacity",
            }
        ],
        "expected_facts": ["ml-train-pod", "1000"],
        "expected_observations": [],
    },
    {
        "id": "inv_slurm_impossible_job_request",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "positive",
        "window_s": 45,
        "wait_s": 70,
        "setup": lambda: _slurm_exec('sbatch -n 9 -o /dev/null --wrap "sleep 120"'),
        "expected": [
            {
                "cluster": SLURM_CLUSTER,
                "scope": "cluster",
                "resource": SLURM_CLUSTER,
                "classification": "stranded_capacity",
            }
        ],
        "expected_facts": ["9"],
        "expected_observations": [],
    },
    {
        "id": "inv_slurm_failed_jobs_burst",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "negative",
        "window_s": 45,
        "wait_s": 70,
        "setup": lambda: [_slurm_exec('sbatch -o /dev/null --wrap "sleep 50; exit 1"') for _ in range(5)],
        "expected": [],
        "expected_facts": ["5"],
        "expected_observations": ["failed"],
    },
    {
        "id": "inv_k8s_missing_telemetry",
        "orchestrator": "kubernetes",
        "clusters": [K8S_CLUSTER, K8S_CLUSTER_B],
        "category": "negative",
        "window_s": 30,
        "wait_s": 55,
        "setup": _setup_k8s_missing_telemetry,
        "teardown": lambda: _ensure_ksm_running("kwok-tcc-b-kwok-controller"),
        "expected": [],
        "expected_facts": ["tcc-b", "usage"],
        "expected_observations": ["usage"],
    },
    {
        "id": "inv_k8s_cordoned_node",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "negative",
        "window_s": 30,
        "wait_s": 55,
        "setup": lambda: (
            subprocess.run(
                ["kubectl", "--context", K8S_CONTEXT, "delete", "node", "kwok-node-1", "--ignore-not-found"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ),
            _kubectl_apply(
                "---\n".join([
                    _k8s_node("kwok-node-1", "16"),
                    _k8s_node("kwok-node-2", "16"),
                ])
            ),
            subprocess.run(
                ["kubectl", "--context", K8S_CONTEXT, "cordon", "kwok-node-2"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ),
        ),
        "teardown": lambda: subprocess.run(
            ["kubectl", "--context", K8S_CONTEXT, "uncordon", "kwok-node-2"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ),
        "expected": [],
        "expected_facts": ["kwok-node-2"],
        "expected_observations": ["kwok-node-2"],
    },
    {
        "id": "inv_cross_cluster_k8s_pending_slurm_idle",
        "orchestrator": "multi",
        "clusters": [K8S_CLUSTER, SLURM_CLUSTER],
        "category": "positive",
        "window_s": 45,
        "wait_s": 70,
        "setup": lambda: _kubectl_apply(
            "---\n".join([
                _k8s_pod("inv-fill-node", "30", "32Gi", "24", "16Gi", node="kwok-node-1"),
                _k8s_pod("inv-pending-pod", "4", "8Gi", "1", "1Gi"),
            ])
        ),
        "expected": [
            {
                "cluster": K8S_CLUSTER,
                "scope": "cluster",
                "resource": K8S_CLUSTER,
                "classification": "capacity_pressure",
            }
        ],
        "expected_facts": ["tcc-a", "hpc-1"],
        "expected_observations": [],
    },
    {
        "id": "inv_k8s_transient_cleared",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "negative",
        "window_s": 30,
        "wait_s": 12,
        "setup": lambda: (
            _kubectl_apply(
                "---\n".join([
                    _k8s_pod("inv-fill-transient", "30", "32Gi", "24", "16Gi", node="kwok-node-1"),
                    _k8s_pod("inv-transient-pod", "4", "8Gi", "1", "1Gi"),
                ])
            ),
            time.sleep(10),
            subprocess.run(
                ["kubectl", "--context", K8S_CONTEXT, "delete", "pod", "inv-transient-pod", "--ignore-not-found"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ),
        ),
        "expected": [],
        "expected_facts": ["tcc-a"],
        "expected_observations": [],
    },
    # ==================== TEXTUAL SUITE (Unstructured K8s Events & Slurm scontrol/logs) ====================
    {
        "id": "txt_k8s_taint_unschedulable",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER,
        "category": "positive",
        "window_s": 30,
        "wait_s": 55,
        "setup": _setup_txt_k8s_taint_unschedulable,
        "teardown": _teardown_txt_k8s_taint,
        "expected": [
            {
                "cluster": K8S_CLUSTER,
                "scope": "cluster",
                "resource": K8S_CLUSTER,
                "classification": "stranded_capacity",
            }
        ],
        "expected_facts": ["taint", "untolerated"],
        "expected_observations": [],
    },
    {
        "id": "txt_k8s_image_pull_error",
        "orchestrator": "kubernetes",
        "cluster": K8S_CLUSTER_B,
        "category": "negative",
        "window_s": 30,
        "wait_s": 55,
        "setup": _setup_txt_k8s_image_pull_error,
        "expected": [],
        "expected_facts": ["registry.local/ml-worker", "manifest unknown"],
        "expected_observations": ["manifest unknown"],
    },
    {
        "id": "txt_slurm_oom_stderr",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "negative",
        "window_s": 45,
        "wait_s": 55,
        "setup": _setup_txt_slurm_oom_stderr,
        "pre_arm": _pre_arm_txt_slurm_oom_stderr,
        "teardown": lambda: _slurm_exec("rm -f /app/slurm-job-*.out"),
        "expected": [],
        "expected_facts": ["CUDA out of memory", "24.00"],
        "expected_observations": ["CUDA out of memory"],
    },
    {
        "id": "txt_slurm_partition_limit",
        "orchestrator": "slurm",
        "cluster": SLURM_CLUSTER,
        "category": "positive",
        "window_s": 45,
        "wait_s": 70,
        "setup": lambda: _slurm_exec('sbatch -n 9 -o /dev/null --wrap "sleep 120"'),
        "expected": [
            {
                "cluster": SLURM_CLUSTER,
                "scope": "cluster",
                "resource": SLURM_CLUSTER,
                "classification": "stranded_capacity",
            }
        ],
        "expected_facts": ["9", "hpc-1"],
        "expected_observations": [],
    },
]

EXTENDED_SCENARIO_IDS = {"k8s_multi_cluster_concurrent"}


def scenario_suite(scenario: dict) -> str:
    """Return suite bucket ('base', 'extended', 'holdout', 'investigation', or 'textual') for a scenario."""
    sid = scenario["id"]
    if sid.startswith("txt_"):
        return "textual"
    if sid.startswith("inv_"):
        return "investigation"
    if sid.startswith("holdout_"):
        return "holdout"
    if sid in EXTENDED_SCENARIO_IDS:
        return "extended"
    return "base"


def _finding_key(finding: dict) -> tuple[str, str, str, str]:
    return (
        finding["cluster"],
        finding["scope"],
        finding["resource"],
        finding["classification"],
    )


def score_predictions(predicted: list[dict], expected: list[dict]) -> tuple[int, int, int]:
    pred_counts = Counter(_finding_key(f) for f in predicted)
    exp_counts = Counter(_finding_key(f) for f in expected)
    tp = sum((pred_counts & exp_counts).values())
    fp = sum((pred_counts - exp_counts).values())
    fn = sum((exp_counts - pred_counts).values())
    return tp, fp, fn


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


def _scenario_clusters(scenario: dict) -> list[str]:
    if "clusters" in scenario:
        return list(scenario["clusters"])
    return [scenario["cluster"]]


def _agent_task(scenario: dict) -> str:
    clusters = _scenario_clusters(scenario)
    if len(clusters) == 1:
        return f"Inspect cluster '{clusters[0]}' using window_s={scenario['window_s']} and submit the structured diagnosis."
    joined = ", ".join(f"'{c}'" for c in clusters)
    return f"Inspect all active clusters ({joined}) using window_s={scenario['window_s']} and submit the structured diagnosis."


def shuffle_scenarios_for_repeat(scenarios: list[dict], seed: int, repeat: int) -> list[dict]:
    """Return a deterministically shuffled copy of scenarios for a given seed and repeat index."""
    ordered = list(scenarios)
    random.Random(seed + repeat).shuffle(ordered)
    return ordered


def extract_rule_check_candidates(trace: list[dict]) -> list[tuple[str, str, str, str]]:
    """Return unique candidate findings with met=True from the latest run_rule_checks call per cluster."""
    latest_by_cluster: dict[str, list[tuple[str, str, str, str]]] = {}
    for step in trace:
        if step.get("tool") != "run_rule_checks":
            continue
        raw_res = step.get("result")
        payload = raw_res
        if isinstance(raw_res, str):
            try:
                payload = json.loads(raw_res)
            except ValueError:
                continue
        if not isinstance(payload, dict) or "error" in payload:
            continue
        cluster = payload.get("cluster") or (step.get("arguments") or {}).get("cluster")
        data = payload.get("data") or {}
        checks = data.get("checks") or []
        cluster_candidates: list[tuple[str, str, str, str]] = []
        for check in checks:
            if not check.get("met"):
                continue
            findings = check.get("findings") or []
            if findings:
                for f in findings:
                    cluster_candidates.append(_finding_key(f))
            elif isinstance(cluster, str) and check.get("classification"):
                cluster_candidates.append((cluster, "cluster", cluster, check["classification"]))
        if isinstance(cluster, str):
            latest_by_cluster[cluster] = cluster_candidates
    candidates: list[tuple[str, str, str, str]] = []
    for cl_cands in latest_by_cluster.values():
        candidates.extend(cl_cands)
    return candidates


def compute_override_counts(
    candidates: list[tuple[str, str, str, str]] | list[list[str]],
    predictions: list[dict],
) -> tuple[int, int]:
    """Compute (override_discarded, override_added) comparing predictions against rule_check candidates."""
    cand_counts = Counter(tuple(c[:4]) for c in candidates)
    pred_counts = Counter(_finding_key(f) for f in predictions)
    discarded = sum((cand_counts - pred_counts).values())
    added = sum((pred_counts - cand_counts).values())
    return discarded, added


def _flatten_text_values(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (bool, int, float)):
        return [str(value)]
    if isinstance(value, dict):
        parts: list[str] = []
        for k, v in value.items():
            parts.append(str(k))
            parts.extend(_flatten_text_values(v))
        return parts
    if isinstance(value, (list, tuple)):
        parts = []
        for item in value:
            parts.extend(_flatten_text_values(item))
        return parts
    return [str(value)]


def _matches_expected_item(item: str, haystack_lower: str) -> bool:
    needle = item.lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", needle.strip()):
        token = re.escape(needle.strip())
        return bool(re.search(rf"(?<!\d[.,])\b{token}\b(?![.,]\d)", haystack_lower))
    return needle in haystack_lower


def score_expected_substrings(
    expected_facts: list[str],
    expected_observations: list[str],
    cross_cluster_summary: str | None,
    findings: list[dict],
    observations: list[dict],
) -> dict[str, int]:
    """Count case-insensitive substring matches for expected_facts and expected_observations."""
    obs_texts: list[str] = []
    for obs in observations:
        if not isinstance(obs, dict):
            continue
        if isinstance(obs.get("text"), str):
            obs_texts.append(obs["text"])
        if obs.get("evidence"):
            obs_texts.extend(_flatten_text_values(obs["evidence"]))
    all_texts = list(obs_texts)
    if isinstance(cross_cluster_summary, str) and cross_cluster_summary:
        all_texts.append(cross_cluster_summary)
    for finding in findings:
        if isinstance(finding, dict) and isinstance(finding.get("explanation"), str):
            all_texts.append(finding["explanation"])

    combined_lower = "\n".join(all_texts).lower()
    obs_lower = "\n".join(obs_texts).lower()
    return {
        "expected_facts_matched": sum(1 for item in expected_facts if _matches_expected_item(item, combined_lower)),
        "expected_facts_total": len(expected_facts),
        "expected_obs_matched": sum(1 for item in expected_observations if _matches_expected_item(item, obs_lower)),
        "expected_obs_total": len(expected_observations),
    }


def _submitted_texts(diagnosis: dict | None, fallback_report: str | None = None) -> list[str]:
    if not diagnosis:
        return [fallback_report] if isinstance(fallback_report, str) and fallback_report else []
    texts: list[str] = []
    ccs = diagnosis.get("cross_cluster_summary")
    summary = diagnosis.get("summary")
    if isinstance(ccs, str) and ccs:
        texts.append(ccs)
    if isinstance(summary, str) and summary and summary != ccs:
        texts.append(summary)
    for f in diagnosis.get("findings") or []:
        if isinstance(f, dict) and isinstance(f.get("explanation"), str):
            texts.append(f["explanation"])
    for obs in diagnosis.get("observations") or []:
        if isinstance(obs, dict) and isinstance(obs.get("text"), str):
            texts.append(obs["text"])
    return texts


def _agent_eval_metadata(llm: LLMClient, stats: list[dict], max_steps: int) -> dict:
    """Collect per-run LLM execution and API response metadata for reproducibility."""
    api_models = [s.get("model") for s in stats if s.get("model")]
    reasoning_vals = [s["reasoning_tokens"] for s in stats if s.get("reasoning_tokens") is not None]
    meta = {
        "temperature": llm.temperature,
        "max_steps": max_steps,
        "base_url": llm.base_url,
        "api_model": api_models[-1] if api_models else None,
    }
    if reasoning_vals:
        meta["reasoning_tokens"] = sum(reasoning_vals)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled multi-orchestrator evaluation suite.")
    parser.add_argument("--arms", nargs="+", default=["deterministic", "agent"], choices=["deterministic", "template", "agent_no_inv", "agent"])
    parser.add_argument("--orchestrator", choices=["all", "slurm", "kubernetes", "multi"], default="all")
    parser.add_argument(
        "--suite",
        choices=["all", "base", "extended", "holdout", "investigation", "textual"],
        default="all",
        help="Scenario suite to run: 'base', 'extended', 'holdout', 'investigation', 'textual', or 'all' (default).",
    )
    parser.add_argument("--only", nargs="*", help="Optional subset of scenario IDs to run.")
    parser.add_argument("--repeats", type=int, default=1, help="Number of full suite repetitions (default: 1).")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic scenario shuffling per repeat (default: 42).",
    )
    parser.add_argument("--out", "--output", dest="out", default="results/eval_runs.jsonl")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip (repeat, scenario, arm) entries already present in --out/--output.",
    )
    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be >= 1")

    done_keys: set[tuple[int, str, str]] = set()
    if args.resume and Path(args.out).exists():
        kept_lines: list[str] = []
        for line in Path(args.out).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("status") != "ok":
                continue
            rep_no = rec.get("repeat")
            sc_id = rec.get("scenario")
            arm_name = rec.get("arm")
            if isinstance(rep_no, int) and isinstance(sc_id, str) and isinstance(arm_name, str):
                done_keys.add((rep_no, sc_id, arm_name))
                kept_lines.append(line)
        Path(args.out).write_text(
            ("\n".join(kept_lines) + "\n") if kept_lines else "",
            encoding="utf-8",
        )

    scenarios = [
        s for s in SCENARIOS
        if (args.suite == "all" or scenario_suite(s) == args.suite)
        and (args.orchestrator == "all" or s["orchestrator"] == args.orchestrator)
        and (not args.only or s["id"] in args.only)
    ]
    require_tcc_b = any(K8S_CLUSTER_B in _scenario_clusters(sc) for sc in scenarios)
    llm = LLMClient(temperature=0.0) if any(a in args.arms for a in ("agent", "agent_no_inv")) else None
    thresholds = Thresholds()
    run_id = new_run_id()

    totals = {
        arm: {
            "runs": 0,
            "failures": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "latencies": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        for arm in args.arms
    }

    try:
        for repeat in range(1, args.repeats + 1):
            for sc in shuffle_scenarios_for_repeat(scenarios, args.seed, repeat):
                pending_arms = [
                    arm for arm in args.arms
                    if (repeat, sc["id"], arm) not in done_keys
                ]
                if not pending_arms:
                    print(f"\n=== Skipping completed scenario: {sc['id']} (repeat {repeat}/{args.repeats}) ===")
                    continue
                repeat_tag = f" (repeat {repeat}/{args.repeats})" if args.repeats > 1 else ""
                print(f"\n=== Scenario: {sc['id']} [{sc['orchestrator']}/{sc['category']}]{repeat_tag} ===")
                reset_slurm()
                reset_k8s(require_secondary=require_tcc_b)
                time.sleep(16)
                try:
                    sc["setup"]()
                    setup_done_t = time.time()
                    if sc["orchestrator"] in ("slurm", "multi"):
                        subprocess.run([*SLURM_COMPOSE, "bash", "-lc", "sinfo -N -h && squeue -h"], check=False)
                    print(f"Waiting {sc['wait_s']}s for window_s={sc['window_s']}s stabilization...")
                    time.sleep(sc["wait_s"])

                    eval_ts = time.time() - 5
                    observed_at_s = round(eval_ts - setup_done_t, 3)
                    prometheus.set_eval_time(eval_ts)
                    if "deterministic" in pending_arms:
                        totals["deterministic"]["runs"] += 1
                        repro = reproducibility_metadata(model="deterministic", prompt=None, run_id=run_id)
                        det_base_record = {
                            **repro,
                            "thresholds_hash": thresholds_hash(thresholds),
                            "seed": args.seed,
                            "repeat": repeat,
                            "arm": "deterministic",
                            "orchestrator": sc["orchestrator"],
                            "scenario": sc["id"],
                            "category": sc["category"],
                            "window_s": sc["window_s"],
                            "observed_at_s": observed_at_s,
                            "eval_time": eval_ts,
                            "retries": 0,
                            "expected": sc["expected"],
                            "trace": [],
                        }
                        t0 = time.perf_counter()
                        try:
                            rep = run_deterministic(clusters=_scenario_clusters(sc), window_s=sc["window_s"])
                            lat = round(time.perf_counter() - t0, 3)
                            preds = [f.model_dump() for f in rep.findings]
                            tp, fp, fn = score_predictions(preds, sc["expected"])
                            totals["deterministic"]["tp"] += tp
                            totals["deterministic"]["fp"] += fp
                            totals["deterministic"]["fn"] += fn
                            totals["deterministic"]["latencies"].append(lat)
                            det_fact_scores = score_expected_substrings(
                                sc.get("expected_facts") or [],
                                sc.get("expected_observations") or [],
                                rep.cross_cluster_summary,
                                preds,
                                [],
                            )
                            det_recs = count_recommendations(
                                _submitted_texts(rep.model_dump())
                            )
                            print(f"  [deterministic] preds={preds} | TP={tp} FP={fp} FN={fn} | {lat}s")
                            append_record(args.out, {
                                **det_base_record,
                                "status": "ok",
                                "predictions": preds,
                                "tp": tp,
                                "fp": fp,
                                "fn": fn,
                                "latency_s": lat,
                                "summary": rep.summary,
                                "cross_cluster_summary": rep.cross_cluster_summary,
                                "observations": [],
                                **det_fact_scores,
                                "recommendations_count": det_recs,
                                "error": None,
                            })
                        except Exception as exc:
                            lat = round(time.perf_counter() - t0, 3)
                            totals["deterministic"]["failures"] += 1
                            totals["deterministic"]["latencies"].append(lat)
                            print(f"  [deterministic] FAILURE: {exc} | {lat}s")
                            append_record(args.out, {
                                **det_base_record,
                                "status": "error",
                                "predictions": None,
                                "tp": None,
                                "fp": None,
                                "fn": None,
                                "latency_s": lat,
                                "summary": None,
                                "error": str(exc),
                            })

                    if "template" in pending_arms:
                        totals["template"]["runs"] += 1
                        repro = reproducibility_metadata(model="template", prompt=None, run_id=run_id)
                        tpl_base = {
                            **repro,
                            "thresholds_hash": thresholds_hash(thresholds),
                            "seed": args.seed,
                            "repeat": repeat,
                            "arm": "template",
                            "orchestrator": sc["orchestrator"],
                            "scenario": sc["id"],
                            "category": sc["category"],
                            "window_s": sc["window_s"],
                            "observed_at_s": observed_at_s,
                            "eval_time": eval_ts,
                            "retries": 0,
                            "expected": sc["expected"],
                            "trace": [],
                        }
                        t0 = time.perf_counter()
                        rep = run_deterministic(clusters=_scenario_clusters(sc), window_s=sc["window_s"])
                        preds = [f.model_dump() for f in rep.findings]
                        obs_list = []
                        parts = [rep.cross_cluster_summary]
                        for cl in _scenario_clusters(sc):
                            pw = run_tool("list_pending_workloads", {"cluster": cl, "window_s": sc["window_s"]})
                            pw_data = json.loads(pw).get("data") or {}
                            for w in pw_data.get("workloads") or []:
                                req_cpu = (w.get("requests") or {}).get("cpu_cores")
                                msg = f"Pending workload {w.get('name')} in {cl} ({w.get('reason')}, cpu_cores={req_cpu})."
                                obs_list.append({"cluster": cl, "text": msg, "evidence": w})
                                parts.append(msg)
                            wbs = pw_data.get("workloads_by_state") or {}
                            if wbs.get("failed", 0) > 0:
                                msg = f"Cluster {cl} has {wbs['failed']} failed jobs."
                                obs_list.append({"cluster": cl, "text": msg, "evidence": wbs})
                                parts.append(msg)
                        lat = round(time.perf_counter() - t0, 3)
                        tp, fp, fn = score_predictions(preds, sc["expected"])
                        totals["template"]["tp"] += tp
                        totals["template"]["fp"] += fp
                        totals["template"]["fn"] += fn
                        totals["template"]["latencies"].append(lat)
                        tpl_summary = " ".join(parts)[:1500]
                        tpl_scores = score_expected_substrings(
                            sc.get("expected_facts") or [],
                            sc.get("expected_observations") or [],
                            tpl_summary,
                            preds,
                            obs_list,
                        )
                        print(f"  [template] preds={preds} | TP={tp} FP={fp} FN={fn} | {lat}s")
                        append_record(args.out, {
                            **tpl_base,
                            "status": "ok",
                            "predictions": preds,
                            "tp": tp,
                            "fp": fp,
                            "fn": fn,
                            "latency_s": lat,
                            "summary": tpl_summary,
                            "cross_cluster_summary": tpl_summary,
                            "observations": obs_list,
                            **tpl_scores,
                            "recommendations_count": 0,
                            "error": None,
                        })

                    for agent_arm in ("agent_no_inv", "agent"):
                        if agent_arm not in pending_arms or llm is None:
                            continue
                        if sc.get("pre_arm"):
                            sc["pre_arm"](agent_arm)
                        arm_tools = TOOLS_NO_INV if agent_arm == "agent_no_inv" else TOOLS
                        arm_prompt = (
                            SYSTEM_PROMPT
                            if agent_arm == "agent"
                            else build_system_prompt(thresholds, include_workload_diagnostics=False)
                        )
                        totals[agent_arm]["runs"] += 1
                        repro = reproducibility_metadata(model=llm.model, prompt=arm_prompt, run_id=run_id)
                        task = _agent_task(sc)
                        t0 = time.perf_counter()
                        try:
                            out = run_agent(task, llm, tools=arm_tools, max_steps=AGENT_MAX_STEPS)
                        except Exception as exc:
                            out = {
                                "diagnosis": None,
                                "report": None,
                                "steps": 0,
                                "trace": [],
                                "stats": [],
                                "error": str(exc),
                            }
                        wall_lat = round(time.perf_counter() - t0, 3)
                        throttle_s = round(sum(s.get("throttle_s") or 0 for s in out["stats"]), 3)
                        lat = round(max(0.0, wall_lat - throttle_s), 3)
                        p_tok = sum(s.get("prompt_tokens") or 0 for s in out["stats"])
                        c_tok = sum(s.get("completion_tokens") or 0 for s in out["stats"])
                        retries = sum(s.get("retries") or 0 for s in out["stats"])
                        agent_meta = _agent_eval_metadata(llm, out["stats"], AGENT_MAX_STEPS)
                        totals[agent_arm]["latencies"].append(lat)
                        totals[agent_arm]["prompt_tokens"] += p_tok
                        totals[agent_arm]["completion_tokens"] += c_tok

                        failed = out["error"] is not None or out["diagnosis"] is None
                        diag = out["diagnosis"] or {}
                        cross_cluster_summary = (
                            diag.get("cross_cluster_summary")
                            if not failed
                            else out.get("report")
                        )
                        summary = (
                            diag.get("summary") or cross_cluster_summary
                            if not failed
                            else out.get("report")
                        )
                        observations = diag.get("observations", []) if not failed else []
                        rule_candidates = [list(c) for c in extract_rule_check_candidates(out["trace"])]
                        expected_facts = sc.get("expected_facts") or []
                        expected_obs = sc.get("expected_observations") or []
                        recs_count = count_recommendations(
                            _submitted_texts(out["diagnosis"], fallback_report=out.get("report"))
                        )
                        base_record = {
                            **repro,
                            **agent_meta,
                            "thresholds_hash": thresholds_hash(thresholds),
                            "seed": args.seed,
                            "repeat": repeat,
                            "arm": agent_arm,
                            "orchestrator": sc["orchestrator"],
                            "scenario": sc["id"],
                            "category": sc["category"],
                            "window_s": sc["window_s"],
                            "observed_at_s": observed_at_s,
                            "eval_time": eval_ts,
                            "retries": retries,
                            "expected": sc["expected"],
                            "latency_s": lat,
                            "prompt_tokens": p_tok,
                            "completion_tokens": c_tok,
                            "summary": summary,
                            "cross_cluster_summary": cross_cluster_summary,
                            "observations": observations,
                            "rule_check_candidates": rule_candidates,
                            "recommendations_count": recs_count,
                            "trace": out["trace"],
                        }
                        if failed:
                            totals[agent_arm]["failures"] += 1
                            fail_scores = score_expected_substrings(
                                expected_facts,
                                expected_obs,
                                cross_cluster_summary,
                                [],
                                [],
                            )
                            print(f"  [{agent_arm}] FAILURE: {out['error']} | {lat}s | tokens={p_tok}+{c_tok}")
                            append_record(args.out, {
                                **base_record,
                                **fail_scores,
                                "override_discarded": None,
                                "override_added": None,
                                "status": "error",
                                "predictions": None,
                                "tp": None,
                                "fp": None,
                                "fn": None,
                                "error": out["error"],
                            })
                        else:
                            preds = diag.get("findings", [])
                            tp, fp, fn = score_predictions(preds, sc["expected"])
                            totals[agent_arm]["tp"] += tp
                            totals[agent_arm]["fp"] += fp
                            totals[agent_arm]["fn"] += fn
                            fact_scores = score_expected_substrings(
                                expected_facts,
                                expected_obs,
                                cross_cluster_summary,
                                preds,
                                observations,
                            )
                            ov_discarded, ov_added = compute_override_counts(rule_candidates, preds)
                            print(f"  [{agent_arm}] preds={preds} | TP={tp} FP={fp} FN={fn} | {lat}s | tokens={p_tok}+{c_tok}")
                            append_record(args.out, {
                                **base_record,
                                **fact_scores,
                                "override_discarded": ov_discarded,
                                "override_added": ov_added,
                                "status": "ok",
                                "predictions": preds,
                                "tp": tp,
                                "fp": fp,
                                "fn": fn,
                                "error": None,
                            })
                finally:
                    prometheus.set_eval_time(None)
                    if sc.get("teardown"):
                        sc["teardown"]()
    finally:
        prometheus.set_eval_time(None)
        reset_slurm()
        reset_k8s(require_secondary=require_tcc_b)

    print("\n" + "=" * 70)
    print(f"SUMMARY (run_id={run_id}, suite={args.suite}, orchestrator={args.orchestrator}, repeats={args.repeats}, seed={args.seed})")
    print("=" * 70)
    for arm, st in totals.items():
        runs = st["runs"]
        failures = st["failures"]
        valid = runs - failures
        fail_rate = (failures / runs) if runs > 0 else 0.0
        avg_lat = round(sum(st["latencies"]) / len(st["latencies"]), 3) if st["latencies"] else 0.0
        if valid > 0:
            m = metrics_from_counts(st["tp"], st["fp"], st["fn"])
            score_str = f"P={m['precision']:.2f} R={m['recall']:.2f} F1={m['f1']:.2f} (TP={m['tp']} FP={m['fp']} FN={m['fn']})"
        else:
            score_str = "P=N/A R=N/A F1=N/A (no valid runs)"
        print(
            f"{arm:<15} {score_str} | valid={valid}/{runs} fail_rate={fail_rate:.1%} | "
            f"avg_lat={avg_lat}s | tokens={st['prompt_tokens']}/{st['completion_tokens']}"
        )


if __name__ == "__main__":
    main()
