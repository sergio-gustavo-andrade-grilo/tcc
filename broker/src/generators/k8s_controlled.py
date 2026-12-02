import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

# Ratio ranges (usage / request) per profile. DESIGN CHOICE (source tag C): chosen for
# coverage, well inside each class, and NOT to be realistic.
PROFILES: dict[str, tuple[float, float]] = {
    "over": (0.03, 0.20),
    "well": (0.55, 0.95),
    "under": (1.30, 3.00),
}

# Request sizes. DESIGN CHOICE (source tag C): typical round values.
CPU_REQUESTS_M = (100, 250, 500, 1000, 2000)
MEMORY_REQUESTS_MI = (128, 256, 512, 1024, 2048)


@dataclass(frozen=True)
class Params:
    seed: int
    clusters: tuple[str, ...]
    pods: int
    mix: dict[str, float]
    arrival_window_s: float = 120.0
    lifetime_s: tuple[float, float] = (600.0, 900.0)
    unschedulable: int = 0
    over_below: float = 0.3  # keep equal to the analyzer's Thresholds
    under_above: float = 1.0
    node_cpu_m: int = 32_000  # from infra/kwok/config/nodes.yaml
    node_memory_mi: int = 256 * 1024
    max_fill: float = 0.8


def classify(ratio: float, over_below: float, under_above: float) -> str:
    if ratio < over_below:
        return "over_provisioned"
    if ratio > under_above:
        return "under_provisioned"
    return "well_sized"


def _validate(p: Params) -> None:
    over_hi, well_lo = PROFILES["over"][1], PROFILES["well"][0]
    well_hi, under_lo = PROFILES["well"][1], PROFILES["under"][0]
    if not (over_hi < p.over_below < well_lo and well_hi < p.under_above < under_lo):
        raise ValueError("thresholds must fall in the gaps between the profile ranges")
    if p.pods < 0 or p.unschedulable < 0 or not p.clusters:
        raise ValueError("pods and unschedulable must be >= 0 and at least one cluster is needed")
    if not p.mix or any(w < 0 for w in p.mix.values()) or sum(p.mix.values()) <= 0:
        raise ValueError("mix needs non-negative weights with a positive sum")
    unknown = set(p.mix) - set(PROFILES)
    if unknown:
        raise ValueError(f"unknown profiles in mix: {sorted(unknown)}")
    low, high = p.lifetime_s
    if not 0 < low <= high:
        raise ValueError("lifetime range must satisfy 0 < min <= max")


def generate(p: Params) -> list[dict]:
    _validate(p)
    rng = random.Random(p.seed)
    names = list(p.mix)
    weights = [p.mix[n] for n in names]
    events: list[dict] = []
    requested = {c: [0, 0] for c in p.clusters}  # cpu_m, memory_mi (pessimistic: all overlap)

    for i in range(p.pods):
        cluster = p.clusters[i % len(p.clusters)]
        cpu_profile = rng.choices(names, weights)[0]
        memory_profile = rng.choices(names, weights)[0]
        cpu_request = rng.choice(CPU_REQUESTS_M)
        memory_request = rng.choice(MEMORY_REQUESTS_MI)
        cpu_usage = max(1, round(cpu_request * rng.uniform(*PROFILES[cpu_profile])))
        memory_usage = max(1, round(memory_request * rng.uniform(*PROFILES[memory_profile])))
        arrival = round(rng.uniform(0, p.arrival_window_s))
        lifetime = round(rng.uniform(*p.lifetime_s))
        name = f"{cpu_profile}-{memory_profile}-{i:03d}"

        requested[cluster][0] += cpu_request
        requested[cluster][1] += memory_request
        events.append({
            "at": arrival, "cluster": cluster, "action": "create", "pod": name,
            "cpu_request_m": cpu_request, "memory_request_mi": memory_request,
            "cpu_usage_m": cpu_usage, "memory_usage_mi": memory_usage,
            # truth comes from the realized (rounded) ratio, not from the intended profile
            "expected_cpu": classify(cpu_usage / cpu_request, p.over_below, p.under_above),
            "expected_memory": classify(memory_usage / memory_request, p.over_below, p.under_above),
        })
        events.append({"at": arrival + lifetime, "cluster": cluster, "action": "delete", "pod": name})

    for cluster, (cpu_m, memory_mi) in requested.items():
        if cpu_m > p.max_fill * p.node_cpu_m or memory_mi > p.max_fill * p.node_memory_mi:
            raise ValueError(
                f"cluster {cluster} would be more than {p.max_fill:.0%} full; "
                "use fewer pods or more clusters"
            )

    for j in range(p.unschedulable):
        cluster = p.clusters[j % len(p.clusters)]
        arrival = round(rng.uniform(0, p.arrival_window_s))
        lifetime = round(rng.uniform(*p.lifetime_s))
        name = f"too-big-{j:03d}"
        events.append({
            "at": arrival, "cluster": cluster, "action": "create", "pod": name,
            "cpu_request_m": p.node_cpu_m * 4, "memory_request_mi": 1024,
            "expected_pending": True,
        })
        events.append({"at": arrival + lifetime, "cluster": cluster, "action": "delete", "pod": name})

    return sorted(events, key=lambda e: e["at"])


def parse_mix(text: str) -> dict[str, float]:
    mix = {}
    for part in text.split(","):
        name, _, weight = part.partition("=")
        mix[name.strip()] = float(weight)
    return mix


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a controlled Kubernetes scenario")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--clusters", nargs="+", default=["tcc-a", "tcc-b"])
    parser.add_argument("--pods", type=int, default=20)
    parser.add_argument("--mix", default="over=0.3,well=0.5,under=0.2")
    parser.add_argument("--arrival-window", type=float, default=120.0)
    parser.add_argument("--lifetime-min", type=float, default=600.0)
    parser.add_argument("--lifetime-max", type=float, default=900.0)
    parser.add_argument("--unschedulable", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    try:
        params = Params(
            seed=args.seed,
            clusters=tuple(args.clusters),
            pods=args.pods,
            mix=parse_mix(args.mix),
            arrival_window_s=args.arrival_window,
            lifetime_s=(args.lifetime_min, args.lifetime_max),
            unschedulable=args.unschedulable,
        )
        events = generate(params)
    except ValueError as error:
        parser.error(str(error))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(events, indent=1), encoding="utf-8")

    creates = [e for e in events if e["action"] == "create"]
    counts: dict[str, int] = {}
    for e in creates:
        for key in ("expected_cpu", "expected_memory"):
            if key in e:
                label = f"{key}:{e[key]}"
                counts[label] = counts.get(label, 0) + 1
        if e.get("expected_pending"):
            counts["expected_pending"] = counts.get("expected_pending", 0) + 1
    meta = {"params": asdict(params), "counts": counts}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(creates)} pods written to {out}")
    for label, n in sorted(counts.items()):
        print(f"  {label}: {n}")


if __name__ == "__main__":
    main()
