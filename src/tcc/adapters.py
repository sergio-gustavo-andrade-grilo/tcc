"""Translates native Prometheus metrics into the common schema.

The LLM never sees PromQL or native metric names, only what comes out of here.
"""
from abc import ABC, abstractmethod
import time

from tcc import prometheus
from tcc.schema import ORCHESTRATOR_DIAGNOSES, NodeState, WorkloadState, envelope

SORT_KEYS = ("cpu_utilization", "mem_utilization", "cpu_allocated_ratio", "mem_allocated_ratio")
K8S_HISTORY_METRICS = (
    "cpu_allocated_ratio",
    "cpu_utilization",
    "mem_allocated_ratio",
    "mem_utilization",
    "pending_pods",
    "unschedulable_pods",
)
SLURM_HISTORY_METRICS = (
    "cpu_allocated_ratio",
    "pending_jobs",
    "held_jobs",
    "unavailable_nodes",
    "draining_nodes",
    "failed_jobs",
)
_HISTORY_STEP_S = 15
_MB_TO_BYTES = 1024 * 1024


def _label_filter(key: str, value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'{key}="{escaped}"'


def _selector(cluster: str) -> str:
    return _label_filter("cluster", cluster)


def _ratio(part: float | None, whole: float | None) -> float | None:
    if part is None or not whole:
        return None
    return round(part / whole, 4)


def _scalar(promql: str) -> float | None:
    res = prometheus.query(promql)
    return res[0]["value"] if res else None


def discover_clusters() -> list[dict]:
    """Clusters come from Prometheus itself (label 'cluster'), not from a config file."""
    clusters: list[dict] = []
    seen: set[str] = set()

    for s in prometheus.query("count by (cluster) (kube_node_info)"):
        cid = s["labels"].get("cluster")
        if cid and cid not in seen:
            seen.add(cid)
            clusters.append({
                "id": cid,
                "orchestrator": "kubernetes",
                "node_count": int(s["value"]),
                "supported_diagnoses": ORCHESTRATOR_DIAGNOSES["kubernetes"],
            })

    for s in prometheus.query("count by (cluster) (slurm_node_cpus)"):
        cid = s["labels"].get("cluster")
        if cid and cid not in seen:
            seen.add(cid)
            clusters.append({
                "id": cid,
                "orchestrator": "slurm",
                "node_count": int(s["value"]),
                "supported_diagnoses": ORCHESTRATOR_DIAGNOSES["slurm"],
            })

    return clusters


class ClusterAdapter(ABC):
    orchestrator: str

    def __init__(self, cluster: str, eval_time: float | None = None) -> None:
        self.cluster = cluster
        self.eval_time = eval_time

    def _envelope(self, window_s: int, data: dict, missing: list[str]) -> dict:
        eval_time = self.eval_time if self.eval_time is not None else prometheus.get_eval_time()
        return envelope(self.cluster, window_s, data, missing, eval_time=eval_time)

    def _query_metric_history(
        self,
        metric: str,
        promql: str,
        window_s: int,
        node: str | None = None,
    ) -> dict:
        end = self.eval_time if self.eval_time is not None else prometheus.get_eval_time()
        if end is None:
            end = time.time()
        start = end - window_s
        series = prometheus.query_range(promql, start=start, end=end, step=_HISTORY_STEP_S)
        points = series[0]["values"] if series else []
        vals = [v for _, v in points]
        data = {
            "metric": metric,
            "node": node,
            "step_s": _HISTORY_STEP_S,
            "min": round(min(vals), 4) if vals else None,
            "max": round(max(vals), 4) if vals else None,
            "mean": round(sum(vals) / len(vals), 4) if vals else None,
            "last": round(vals[-1], 4) if vals else None,
            "samples": [{"timestamp": ts, "value": round(val, 4)} for ts, val in points],
        }
        return self._envelope(window_s, data, [])

    @abstractmethod
    def overview(self, window_s: int = 300) -> dict: ...

    @abstractmethod
    def list_nodes(self, state: str | None = None, sort_by: str = "cpu_utilization",
                   limit: int = 20, window_s: int = 300) -> dict: ...

    @abstractmethod
    def list_pending_workloads(self, limit: int = 20, window_s: int = 300) -> dict: ...

    @abstractmethod
    def get_metric_history(self, metric: str, window_s: int = 300, node: str | None = None) -> dict: ...


class KubernetesAdapter(ClusterAdapter):
    orchestrator = "kubernetes"

    def _by_node(self, promql: str) -> dict[str, float]:
        return {s["labels"]["node"]: s["value"]
                for s in prometheus.query(promql) if "node" in s["labels"]}

    def _nodes(self, window_s: int) -> tuple[list[dict], list[str], int]:
        c, w = _selector(self.cluster), f"{window_s}s"
        names = sorted(s["labels"]["node"] for s in prometheus.query(f"kube_node_info{{{c}}}")
                       if "node" in s["labels"])
        ready = self._by_node(f'kube_node_status_condition{{{c},condition="Ready",status="true"}}')
        unsched = self._by_node(f"kube_node_spec_unschedulable{{{c}}}")
        cpu_cap = self._by_node(f'kube_node_status_allocatable{{{c},resource="cpu"}}')
        mem_cap = self._by_node(f'kube_node_status_allocatable{{{c},resource="memory"}}')
        cpu_req = self._by_node(f'sum by (node) (kube_pod_container_resource_requests{{{c},resource="cpu"}})')
        mem_req = self._by_node(f'sum by (node) (kube_pod_container_resource_requests{{{c},resource="memory"}})')
        cpu_use = self._by_node(f"sum by (node) (rate(container_cpu_usage_seconds_total{{{c}}}[{w}]))")
        mem_use = self._by_node(f"sum by (node) (container_memory_working_set_bytes{{{c}}})")

        # Window-sustained minimum pending pods (avoids transient scheduling bursts)
        pending_min = _scalar(
            f'min_over_time((sum(kube_pod_status_phase{{{c},phase="Pending"}}) or vector(0))[{w}:15s])'
        )

        missing: list[str] = []
        if names and not cpu_cap:
            missing.append("node_capacity")

        nodes = []
        for n in names:
            r = ready.get(n)
            if r is None:
                state = NodeState.UNKNOWN
            elif r < 1:
                state = NodeState.UNAVAILABLE
            elif unsched.get(n, 0) >= 1:
                state = NodeState.DRAINING
            else:
                state = NodeState.READY

            cu = cpu_use.get(n)
            mu = mem_use.get(n)
            has_requests = cpu_req.get(n, 0.0) > 0.0 or mem_req.get(n, 0.0) > 0.0
            if has_requests and (cu is None or mu is None) and "usage" not in missing:
                missing.append("usage")

            nodes.append({
                "id": n,
                "state": state.value,
                "cpu_capacity": cpu_cap.get(n),
                "cpu_used": round(cu, 4) if cu is not None else None,
                "cpu_utilization": _ratio(cu, cpu_cap.get(n)),
                "cpu_allocated_ratio": _ratio(cpu_req.get(n, 0.0), cpu_cap.get(n)),
                "mem_capacity": mem_cap.get(n),
                "mem_used": mu if mu is not None else None,
                "mem_utilization": _ratio(mu, mem_cap.get(n)),
                "mem_allocated_ratio": _ratio(mem_req.get(n, 0.0), mem_cap.get(n)),
            })

        if (cpu_req or mem_req) and not cpu_use and "usage" not in missing:
            missing.append("usage")

        return nodes, missing, int(pending_min or 0)

    def overview(self, window_s: int = 300) -> dict:
        nodes, missing, pending_sustained = self._nodes(window_s)
        by_state = {s.value: 0 for s in NodeState}
        for n in nodes:
            by_state[n["state"]] += 1

        def total(key: str) -> float | None:
            values = [n[key] for n in nodes if n[key] is not None]
            return sum(values) if values else None

        cpu_cap, mem_cap = total("cpu_capacity"), total("mem_capacity")
        cpu_use, mem_use = total("cpu_used"), total("mem_used")
        cpu_req = sum((n["cpu_allocated_ratio"] or 0) * (n["cpu_capacity"] or 0) for n in nodes)
        mem_req = sum((n["mem_allocated_ratio"] or 0) * (n["mem_capacity"] or 0) for n in nodes)

        ready_node_idle = [
            round(n["cpu_capacity"] * (1.0 - (n["cpu_allocated_ratio"] or 0.0)), 4)
            for n in nodes
            if n["state"] == NodeState.READY.value and n["cpu_capacity"] is not None
        ]
        if ready_node_idle:
            cpu_idle: float | None = round(sum(ready_node_idle), 4)
            max_node_idle: float | None = max(ready_node_idle)
            max_node_free_cpu_cores: float | None = max(0.0, max_node_idle)
        elif nodes:
            cpu_idle = 0.0
            max_node_idle = 0.0
            max_node_free_cpu_cores = 0.0
        else:
            cpu_idle = None
            max_node_idle = None
            max_node_free_cpu_cores = None

        ready_node_free_mem = [
            max(0.0, round(n["mem_capacity"] * (1.0 - (n["mem_allocated_ratio"] or 0.0)), 4))
            for n in nodes
            if n["state"] == NodeState.READY.value and n["mem_capacity"] is not None
        ]
        if ready_node_free_mem:
            max_node_free_mem_bytes: float | None = max(ready_node_free_mem)
        elif mem_cap is not None:
            max_node_free_mem_bytes = 0.0
        else:
            max_node_free_mem_bytes = None

        ready_allocs = [
            n["cpu_allocated_ratio"]
            for n in nodes
            if n["state"] == NodeState.READY.value and n["cpu_allocated_ratio"] is not None
        ]
        min_node_cpu_allocated = min(ready_allocs) if ready_allocs else None
        max_node_cpu_allocated = max(ready_allocs) if ready_allocs else None

        c = _selector(self.cluster)
        phases = {s.value: 0 for s in WorkloadState}
        for s in prometheus.query(f"sum by (phase) (kube_pod_status_phase{{{c}}})"):
            phase = s["labels"].get("phase", "").lower()
            if phase in phases:
                phases[phase] = int(s["value"])
        unschedulable_pods = int(_scalar(f"sum(kube_pod_status_unschedulable{{{c}}})") or 0)

        cpu_util = _ratio(cpu_use, cpu_cap)
        cpu_alloc_ratio = _ratio(cpu_req, cpu_cap)

        data = {
            "orchestrator": self.orchestrator,
            "supported_diagnoses": ORCHESTRATOR_DIAGNOSES[self.orchestrator],
            "nodes_by_state": by_state,
            "cpu": {
                "capacity": cpu_cap,
                "used": cpu_use,
                "idle": cpu_idle,
                "utilization": cpu_util,
                "allocated_ratio": cpu_alloc_ratio,
                "utilization_vs_allocation_ratio": _ratio(cpu_util, cpu_alloc_ratio),
                "max_node_idle": max_node_idle,
                "max_node_free_cpu_cores": max_node_free_cpu_cores,
                "min_node_cpu_allocated": min_node_cpu_allocated,
                "max_node_cpu_allocated": max_node_cpu_allocated,
            },
            "memory": {
                "capacity": mem_cap,
                "used": mem_use,
                "utilization": _ratio(mem_use, mem_cap),
                "allocated_ratio": _ratio(mem_req, mem_cap),
                "max_node_free_mem_bytes": max_node_free_mem_bytes,
            },
            "workloads_by_state": phases,
            "unschedulable_pods": unschedulable_pods,
            "window_sustained": {
                "pending_min": pending_sustained,
            },
        }
        return self._envelope(window_s, data, missing)

    def list_nodes(self, state: str | None = None, sort_by: str = "cpu_utilization",
                   limit: int = 20, window_s: int = 300) -> dict:
        if sort_by not in SORT_KEYS:
            raise ValueError(f"sort_by must be one of {SORT_KEYS}")
        nodes, missing, _ = self._nodes(window_s)
        if state:
            nodes = [n for n in nodes if n["state"] == state]
        nodes.sort(key=lambda n: n[sort_by] if n[sort_by] is not None else -1, reverse=True)
        return self._envelope(window_s, {"nodes": nodes[:limit], "total": len(nodes)}, missing)

    def list_pending_workloads(self, limit: int = 20, window_s: int = 300) -> dict:
        c = _selector(self.cluster)
        pods: dict[tuple[str, str], dict] = {}

        def _ensure(ns: str, name: str, phase: str) -> dict:
            key = (ns, name)
            if key not in pods:
                pods[key] = {
                    "name": name,
                    "namespace": ns,
                    "phase": phase,
                    "reason": None,
                    "requests": {"cpu_cores": None, "mem_bytes": None},
                }
            return pods[key]

        for s in prometheus.query(f'kube_pod_status_phase{{{c},phase="Pending"}}'):
            if s["value"] < 1:
                continue
            labels = s["labels"]
            name = labels.get("pod")
            if not name:
                continue
            _ensure(labels.get("namespace", "default"), name, "Pending")

        unsched_keys: set[tuple[str, str]] = set()
        for s in prometheus.query(f"kube_pod_status_unschedulable{{{c}}}"):
            if s["value"] < 1:
                continue
            labels = s["labels"]
            name = labels.get("pod")
            if name:
                unsched_keys.add((labels.get("namespace", "default"), name))

        status_reasons: dict[tuple[str, str], str] = {}
        for s in prometheus.query(f"kube_pod_status_reason{{{c}}}"):
            if s["value"] < 1:
                continue
            labels = s["labels"]
            name = labels.get("pod")
            reason = labels.get("reason")
            if name and reason:
                status_reasons[(labels.get("namespace", "default"), name)] = reason

        waiting_reasons: dict[tuple[str, str], str] = {}
        for s in prometheus.query(f"kube_pod_container_status_waiting_reason{{{c}}}"):
            if s["value"] < 1:
                continue
            labels = s["labels"]
            name = labels.get("pod")
            reason = labels.get("reason")
            if not name or not reason:
                continue
            key = (labels.get("namespace", "default"), name)
            waiting_reasons[key] = reason
            if key not in pods and reason not in ("ContainerCreating", "PodInitializing"):
                _ensure(key[0], name, "Waiting")

        cpu_reqs: dict[tuple[str, str], float] = {}
        for s in prometheus.query(f'kube_pod_container_resource_requests{{{c},resource="cpu"}}'):
            labels = s["labels"]
            name = labels.get("pod")
            if name:
                key = (labels.get("namespace", "default"), name)
                cpu_reqs[key] = cpu_reqs.get(key, 0.0) + s["value"]

        mem_reqs: dict[tuple[str, str], float] = {}
        for s in prometheus.query(f'kube_pod_container_resource_requests{{{c},resource="memory"}}'):
            labels = s["labels"]
            name = labels.get("pod")
            if name:
                key = (labels.get("namespace", "default"), name)
                mem_reqs[key] = mem_reqs.get(key, 0.0) + s["value"]

        for key, entry in pods.items():
            if key in waiting_reasons:
                entry["reason"] = waiting_reasons[key]
            elif key in unsched_keys:
                entry["reason"] = "Unschedulable"
            elif key in status_reasons:
                entry["reason"] = status_reasons[key]
            entry["requests"] = {
                "cpu_cores": round(cpu_reqs[key], 4) if key in cpu_reqs else None,
                "mem_bytes": mem_reqs[key] if key in mem_reqs else None,
            }

        ordered = [pods[k] for k in sorted(pods.keys())]
        total_pending = sum(1 for item in ordered if item["phase"] == "Pending")
        return self._envelope(
            window_s,
            {"workloads": ordered[:limit], "total_pending": total_pending, "total": len(ordered)},
            [],
        )

    def get_metric_history(self, metric: str, window_s: int = 300, node: str | None = None) -> dict:
        if metric not in K8S_HISTORY_METRICS:
            raise ValueError(
                f"unsupported metric '{metric}' for kubernetes; valid metrics: {list(K8S_HISTORY_METRICS)}"
            )
        c, w = _selector(self.cluster), f"{window_s}s"
        sel = f"{c},{_label_filter('node', node)}" if node else c
        queries = {
            "cpu_allocated_ratio": (
                f'sum(kube_pod_container_resource_requests{{{sel},resource="cpu"}}) '
                f'/ sum(kube_node_status_allocatable{{{sel},resource="cpu"}})'
            ),
            "cpu_utilization": (
                f'sum(rate(container_cpu_usage_seconds_total{{{sel}}}[{w}])) '
                f'/ sum(kube_node_status_allocatable{{{sel},resource="cpu"}})'
            ),
            "mem_allocated_ratio": (
                f'sum(kube_pod_container_resource_requests{{{sel},resource="memory"}}) '
                f'/ sum(kube_node_status_allocatable{{{sel},resource="memory"}})'
            ),
            "mem_utilization": (
                f'sum(container_memory_working_set_bytes{{{sel}}}) '
                f'/ sum(kube_node_status_allocatable{{{sel},resource="memory"}})'
            ),
            "pending_pods": f'sum(kube_pod_status_phase{{{sel},phase="Pending"}}) or vector(0)',
            "unschedulable_pods": f'sum(kube_pod_status_unschedulable{{{sel}}}) or vector(0)',
        }
        return self._query_metric_history(metric, queries[metric], window_s=window_s, node=node)


class SlurmAdapter(ClusterAdapter):
    orchestrator = "slurm"

    def _by_node(self, promql: str) -> dict[str, float]:
        return {s["labels"]["node"]: s["value"]
                for s in prometheus.query(promql) if "node" in s["labels"]}

    def _cluster_node_counts(self, node_count_fallback: int) -> tuple[int, int, int, int, int]:
        c = _selector(self.cluster)
        n_total = int(_scalar(f"slurm_nodes{{{c}}}") or node_count_fallback)
        n_down = int(_scalar(f"slurm_nodes_down{{{c}}}") or 0)
        n_drain = int(_scalar(f"slurm_nodes_drain{{{c}}}") or 0)
        n_drained = int(_scalar(f"slurm_nodes_drained{{{c}}}") or 0)
        n_draining = int(_scalar(f"slurm_nodes_draining{{{c}}}") or 0)

        # In Slurm 25.11 OpenMetrics, an idle drained node sets drain=1, drained=1, draining=0;
        # a draining node with active jobs sets drain=0, drained=0, draining=1.
        unavailable_now = n_down + n_drained
        draining_now = n_draining if n_draining > 0 else max(0, n_drain - n_drained)
        ready_now = max(0, n_total - unavailable_now - draining_now)
        return n_total, unavailable_now, draining_now, ready_now, n_drain

    def _nodes(
        self,
        window_s: int,
        unavail_or_draining_now: int | None = None,
    ) -> tuple[list[dict], list[str]]:
        c, w = _selector(self.cluster), f"{window_s}s"
        cpu_cap = self._by_node(f"slurm_node_cpus{{{c}}}")
        cpu_eff = self._by_node(f"slurm_node_cpus_effective{{{c}}}")
        cpu_alloc = self._by_node(f"slurm_node_cpus_alloc{{{c}}}")
        cpu_idle = self._by_node(f"slurm_node_cpus_idle{{{c}}}")
        mem_cap_mb = self._by_node(f"slurm_node_memory_bytes{{{c}}}")
        mem_alloc_mb = self._by_node(f"slurm_node_memory_alloc_bytes{{{c}}}")

        eff_max = self._by_node(f"max_over_time(slurm_node_cpus_effective{{{c}}}[{w}:15s])")
        alloc_min = self._by_node(f"min_over_time(slurm_node_cpus_alloc{{{c}}}[{w}:15s])")

        if unavail_or_draining_now is None:
            _, unavailable_now, draining_now, _, _ = self._cluster_node_counts(len(cpu_cap))
            unavail_or_draining_now = unavailable_now + draining_now

        # Slurm native OpenMetrics exposes allocation/utilization but not per-job RSS usage
        # and exposes drain/down states only at the cluster aggregate level (not per node).
        missing = ["usage"]
        if not cpu_cap:
            missing.append("node_capacity")
        if unavail_or_draining_now > 0:
            missing.append("node_state")

        nodes = []
        for n in sorted(cpu_cap.keys()):
            cap = cpu_cap.get(n)
            eff = cpu_eff.get(n, cap)
            alloc = cpu_alloc.get(n, 0.0)
            idle = cpu_idle.get(n, 0.0)
            m_cap = (mem_cap_mb[n] * _MB_TO_BYTES) if n in mem_cap_mb else None
            m_alloc = (mem_alloc_mb.get(n, 0.0) * _MB_TO_BYTES) if m_cap is not None else None

            if cap and (eff is not None and eff == 0):
                state = NodeState.UNAVAILABLE
            elif unavail_or_draining_now > 0:
                state = NodeState.UNKNOWN
            else:
                state = NodeState.READY

            nodes.append({
                "id": n,
                "state": state.value,
                "cpu_capacity": cap,
                "cpu_effective": eff,
                "cpu_allocated": alloc,
                "cpu_idle": idle if state == NodeState.READY else None,
                "cpu_used": None,
                "cpu_utilization": None,
                "cpu_allocated_ratio": _ratio(alloc, cap),
                "cpu_allocated_ratio_window_min": _ratio(alloc_min.get(n, alloc), cap),
                "sustained_unavailable": bool(cap and eff_max.get(n, eff) == 0),
                "mem_capacity": m_cap,
                "mem_used": None,
                "mem_utilization": None,
                "mem_allocated_ratio": _ratio(m_alloc, m_cap),
            })
        return nodes, missing

    def overview(self, window_s: int = 300) -> dict:
        c, w = _selector(self.cluster), f"{window_s}s"
        n_total, unavailable_now, draining_now, ready_now, _ = self._cluster_node_counts(0)
        unavail_or_draining_now = unavailable_now + draining_now

        nodes, missing = self._nodes(window_s, unavail_or_draining_now=unavail_or_draining_now)
        if n_total == 0:
            n_total = len(nodes)
            ready_now = max(0, n_total - unavail_or_draining_now)

        by_state = {
            NodeState.READY.value: ready_now,
            NodeState.UNAVAILABLE.value: unavailable_now,
            NodeState.DRAINING.value: draining_now,
            NodeState.UNKNOWN.value: 0,
        }

        cpu_cap = sum(n["cpu_capacity"] for n in nodes if n["cpu_capacity"] is not None) or None
        cpu_alloc = sum(n["cpu_allocated"] for n in nodes)

        # Do not count idle CPUs on DRAIN/DOWN nodes as schedulable capacity.
        # Because Slurm OpenMetrics lacks per-node state labels, per-node idle attribution
        # is only exact when all nodes are ready or when zero nodes are ready.
        if unavail_or_draining_now == 0:
            ready_idles = [n["cpu_idle"] for n in nodes if n["cpu_idle"] is not None]
            cpu_idle: float | None = sum(ready_idles) if nodes else None
            max_node_idle: float | None = max(ready_idles, default=0.0) if nodes else None
        elif ready_now == 0:
            cpu_idle = 0.0
            max_node_idle = 0.0
        else:
            cpu_idle = None
            max_node_idle = None

        mem_cap = sum(n["mem_capacity"] for n in nodes if n["mem_capacity"] is not None) or None
        mem_alloc = sum(
            (n["mem_allocated_ratio"] or 0.0) * (n["mem_capacity"] or 0.0) for n in nodes
        )

        # Jobs metrics (cluster-wide)
        jobs_running = int(_scalar(f"slurm_jobs_running{{{c}}}") or 0)
        jobs_pending = int(_scalar(f"slurm_jobs_pending{{{c}}}") or 0)
        jobs_hold = int(_scalar(f"slurm_jobs_hold{{{c}}}") or 0)
        jobs_failed = int(_scalar(f"slurm_jobs_failed{{{c}}}") or 0)
        jobs_completed = int(_scalar(f"slurm_jobs_completed{{{c}}}") or 0)
        effective_pending = max(0, jobs_pending - jobs_hold)

        wait_part_node_limit = int(_scalar(f"sum(slurm_partition_jobs_wait_part_node_limit{{{c}}})") or 0)
        pending_reasons: dict[str, int] = {}
        if jobs_hold > 0:
            pending_reasons["hold"] = jobs_hold
        if wait_part_node_limit > 0:
            pending_reasons["wait_part_node_limit"] = wait_part_node_limit
        other_pending = max(0, effective_pending - wait_part_node_limit)
        if other_pending > 0:
            pending_reasons["other"] = other_pending

        # Window-sustained aggregates (minimum over window_s)
        pending_min = _scalar(
            f"min_over_time((slurm_jobs_pending{{{c}}} - slurm_jobs_hold{{{c}}})[{w}:15s])"
        )
        unavail_min = _scalar(
            f"min_over_time((slurm_nodes_down{{{c}}} + slurm_nodes_drained{{{c}}} + slurm_nodes_draining{{{c}}})[{w}:15s])"
        )
        alloc_ratio_min = _scalar(
            f"min_over_time((sum(slurm_node_cpus_alloc{{{c}}}) / sum(slurm_node_cpus{{{c}}}))[{w}:15s])"
        )
        cpu_alloc_ratio = _ratio(cpu_alloc, cpu_cap)

        data = {
            "orchestrator": self.orchestrator,
            "supported_diagnoses": ORCHESTRATOR_DIAGNOSES[self.orchestrator],
            "nodes_by_state": by_state,
            "cpu": {
                "capacity": cpu_cap,
                "allocated": cpu_alloc,
                "idle": cpu_idle,
                "used": None,
                "utilization": None,
                "allocated_ratio": cpu_alloc_ratio,
                "utilization_vs_allocation_ratio": None,
                "max_node_idle": max_node_idle,
                "max_node_free_cpu_cores": max_node_idle,
            },
            "memory": {
                "capacity": mem_cap,
                "used": None,
                "utilization": None,
                "allocated_ratio": _ratio(mem_alloc, mem_cap),
            },
            "workloads_by_state": {
                WorkloadState.PENDING.value: effective_pending,
                WorkloadState.RUNNING.value: jobs_running,
                WorkloadState.SUCCEEDED.value: jobs_completed,
                WorkloadState.FAILED.value: jobs_failed,
                "held": jobs_hold,
                WorkloadState.UNKNOWN.value: 0,
            },
            "pending_reasons": pending_reasons,
            "window_sustained": {
                "pending_min": int(pending_min) if pending_min is not None else effective_pending,
                "unavailable_or_draining_nodes_min": int(unavail_min) if unavail_min is not None else unavail_or_draining_now,
                "cpu_allocated_ratio_min": round(alloc_ratio_min, 4) if alloc_ratio_min is not None else cpu_alloc_ratio,
            },
        }
        return self._envelope(window_s, data, missing)

    def list_nodes(self, state: str | None = None, sort_by: str = "cpu_allocated_ratio",
                   limit: int = 20, window_s: int = 300) -> dict:
        if sort_by not in SORT_KEYS:
            raise ValueError(f"sort_by must be one of {SORT_KEYS}")
        nodes, missing = self._nodes(window_s)
        if state:
            nodes = [n for n in nodes if n["state"] == state]
        nodes.sort(key=lambda n: n[sort_by] if n[sort_by] is not None else -1, reverse=True)
        return self._envelope(window_s, {"nodes": nodes[:limit], "total": len(nodes)}, missing)

    def list_pending_workloads(self, limit: int = 20, window_s: int = 300) -> dict:
        c = _selector(self.cluster)
        jobs_running = int(_scalar(f"slurm_jobs_running{{{c}}}") or 0)
        jobs_pending = int(_scalar(f"slurm_jobs_pending{{{c}}}") or 0)
        jobs_hold = int(_scalar(f"slurm_jobs_hold{{{c}}}") or 0)
        jobs_failed = int(_scalar(f"slurm_jobs_failed{{{c}}}") or 0)
        effective_pending = max(0, jobs_pending - jobs_hold)

        pending_reasons: dict[str, int] = {}
        for s in prometheus.query(f"slurm_jobs_pending_reason{{{c}}}"):
            reason = s["labels"].get("reason")
            count = int(s["value"])
            if reason and count > 0:
                pending_reasons[reason] = count

        if jobs_hold > 0 and "hold" not in pending_reasons:
            pending_reasons["hold"] = jobs_hold
        wait_part_node_limit = int(_scalar(f"sum(slurm_partition_jobs_wait_part_node_limit{{{c}}})") or 0)
        if wait_part_node_limit > 0 and "wait_part_node_limit" not in pending_reasons:
            pending_reasons["wait_part_node_limit"] = wait_part_node_limit

        explained_effective = sum(v for k, v in pending_reasons.items() if k != "hold")
        other_pending = max(0, effective_pending - explained_effective)
        if other_pending > 0:
            pending_reasons["other"] = other_pending

        min_cpu = _scalar(f"slurm_jobs_min_cpus_per_job{{{c}}}")
        max_cpu = _scalar(f"slurm_jobs_max_cpus_per_job{{{c}}}")
        data = {
            "orchestrator": self.orchestrator,
            "workloads_by_state": {
                "pending": effective_pending,
                "held": jobs_hold,
                "running": jobs_running,
                "failed": jobs_failed,
            },
            "pending_reasons": pending_reasons,
            "total_pending": effective_pending,
            "min_cpu_per_job": min_cpu,
            "max_cpu_per_job": max_cpu,
            "limit": limit,
        }
        return self._envelope(window_s, data, [])

    def get_metric_history(self, metric: str, window_s: int = 300, node: str | None = None) -> dict:
        if metric not in SLURM_HISTORY_METRICS:
            raise ValueError(
                f"unsupported metric '{metric}' for slurm; valid metrics: {list(SLURM_HISTORY_METRICS)}"
            )
        c = _selector(self.cluster)
        sel = f"{c},{_label_filter('node', node)}" if node else c
        queries = {
            "cpu_allocated_ratio": f"sum(slurm_node_cpus_alloc{{{sel}}}) / sum(slurm_node_cpus{{{sel}}})",
            "pending_jobs": f"(slurm_jobs_pending{{{c}}} - slurm_jobs_hold{{{c}}})",
            "held_jobs": f"slurm_jobs_hold{{{c}}}",
            "unavailable_nodes": f"(slurm_nodes_down{{{c}}} + slurm_nodes_drained{{{c}}})",
            "draining_nodes": f"slurm_nodes_draining{{{c}}}",
            "failed_jobs": f"slurm_jobs_failed{{{c}}}",
        }
        return self._query_metric_history(metric, queries[metric], window_s=window_s, node=node)


def get_adapter(cluster: str, eval_time: float | None = None) -> ClusterAdapter:
    for c in discover_clusters():
        if c["id"] == cluster:
            if c["orchestrator"] == "slurm":
                return SlurmAdapter(cluster, eval_time=eval_time)
            return KubernetesAdapter(cluster, eval_time=eval_time)
    raise ValueError(f"unknown cluster: {cluster}")
