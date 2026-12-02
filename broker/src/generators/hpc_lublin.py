"""Synthetic rigid-job workload after Lublin and Feitelson, "The workload on parallel
supercomputers: modeling the characteristics of rigid jobs" (JPDC 63(11), 2003).
Values come from the technical-report version (Tables 1, 2, 5, 6, 7); see the parameter
register for what is interpretation. The logs behind the model are from 1995 to 1997.
"""
import argparse
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from broker.src.generators.hpc_estimates import assign_estimates, sample_estimates

P_SERIAL, P_POW2 = 0.24, 0.75          # Table 1
U_PROB, U_LOW, U_MED_OFFSET = 0.86, 0.8, 2.5   # Table 1 (U_LOW: interpretation of "min - 0.2")
RUNTIME_GAMMA = (4.20, 0.94, 312.0, 0.03)       # Table 2, "Average model": alpha1, beta1, alpha2, beta2
RUNTIME_P_SLOPE, RUNTIME_P_INTERCEPT = -0.0054, 0.78   # Table 5, "Model"
PEAK_ARRIVAL = (10.23, 0.49)           # Table 6: ln(interarrival seconds) ~ Gamma(shape, scale)
DAILY_CYCLE = (8.17, 3.96)             # Table 7
SLOT_SECONDS, SLOTS = 1800, 48


@dataclass(frozen=True)
class Params:
    seed: int
    nodes: int
    duration_s: float
    max_runtime_s: int = 86400   # source tag C
    arar: float = 1.0            # multiplies interarrival times; > 1 lowers the load
    start_hour: float = 0.0


@dataclass(frozen=True)
class Job:
    id: str
    submit_s: float
    nodes: int
    runtime_s: int
    estimate_s: int


def _validate(p: Params) -> None:
    if p.nodes < 16:
        raise ValueError("nodes must be >= 16")
    if p.duration_s <= 0 or p.arar <= 0 or not 0 <= p.start_hour < 24:
        raise ValueError("duration and arar must be positive and start_hour in [0, 24)")
    if p.max_runtime_s < 7200 or p.max_runtime_s % 60:
        raise ValueError("max_runtime_s must be a multiple of 60 and >= 7200")


def sample_size(rng: random.Random, nodes: int) -> int:
    """Figure 2: serial w.p. p1; else log2(size) from a two-stage uniform; w.p. p2 round the log."""
    if rng.random() < P_SERIAL:
        return 1
    high = math.log2(nodes)
    medium = high - U_MED_OFFSET
    log_size = rng.uniform(U_LOW, medium) if rng.random() < U_PROB else rng.uniform(medium, high)
    if rng.random() < P_POW2:
        log_size = round(log_size)
    return max(2, min(nodes, round(2 ** log_size)))


def sample_runtime(rng: random.Random, size: int) -> float:
    """Figure 6: hyper-gamma in ln space; p, the weight of the first gamma, depends linearly on size."""
    a1, b1, a2, b2 = RUNTIME_GAMMA
    p = min(1.0, max(0.0, RUNTIME_P_SLOPE * size + RUNTIME_P_INTERCEPT))
    shape, scale = (a1, b1) if rng.random() < p else (a2, b2)
    return math.exp(rng.gammavariate(shape, scale))


def _gamma_pdf(x: float, shape: float, scale: float) -> float:
    if x <= 0:
        return 0.0
    return math.exp((shape - 1) * math.log(x) - x / scale - math.lgamma(shape) - shape * math.log(scale))


def slot_weights() -> list[float]:
    """w(t) per half-hour slot (section 7.2): 5 h cyclic shift, then the Gamma mass around each slot."""
    shape, scale = DAILY_CYCLE
    weights = []
    for k in range(SLOTS):
        center = k if k >= 10 else k + 48
        n, step = 20, 1.0 / 20  # Simpson's rule on [center - 1/2, center + 1/2]
        xs = [center - 0.5 + i * step for i in range(n + 1)]
        ys = [_gamma_pdf(x, shape, scale) for x in xs]
        weights.append(step / 3 * (ys[0] + ys[-1] + 4 * sum(ys[1:-1:2]) + 2 * sum(ys[2:-1:2])))
    return weights


class ArrivalProcess:
    """Section 7.3, "slot weight" method: peak interarrivals are virtual seconds, and a slot
    with a larger weight has more virtual seconds per real half hour."""

    def __init__(self, rng: random.Random, arar: float = 1.0) -> None:
        self.rng = rng
        self.arar = arar
        self.weights = slot_weights()
        self.mean_weight = sum(self.weights) / SLOTS

    def next(self, t: float) -> float:
        virtual = math.exp(self.rng.gammavariate(*PEAK_ARRIVAL)) * self.arar
        while True:
            into_day = t % 86400.0
            slot = int(into_day // SLOT_SECONDS)
            used = (into_day % SLOT_SECONDS) / SLOT_SECONDS
            length = SLOT_SECONDS * self.weights[slot] / self.mean_weight  # virtual seconds in this slot
            left = length * (1.0 - used)
            if virtual <= left:
                return t + virtual / length * SLOT_SECONDS
            virtual -= left
            t += SLOT_SECONDS * (1.0 - used)


def generate(p: Params) -> list[Job]:
    _validate(p)
    rng = random.Random(p.seed)
    arrivals = ArrivalProcess(rng, p.arar)
    start = p.start_hour * 3600.0
    t, submits = start, []
    while True:
        t = arrivals.next(t)
        if t - start >= p.duration_s:
            break
        submits.append(t - start)
    sizes = [sample_size(rng, p.nodes) for _ in submits]
    runtimes = [max(1, round(min(sample_runtime(rng, s), p.max_runtime_s))) for s in sizes]
    estimates = assign_estimates(runtimes, sample_estimates(len(submits), p.max_runtime_s, rng), rng, p.max_runtime_s)
    return [Job(f"job-{i:05d}", round(s, 1), n, r, e)
            for i, (s, n, r, e) in enumerate(zip(submits, sizes, runtimes, estimates))]


def summarize(jobs: list[Job], p: Params) -> dict:
    if not jobs:
        return {"jobs": 0}
    ratio = [j.runtime_s / j.estimate_s for j in jobs]
    return {
        "jobs": len(jobs),
        "jobs_per_day": round(len(jobs) / (p.duration_s / 86400), 1),
        "serial_share": round(sum(j.nodes == 1 for j in jobs) / len(jobs), 3),
        "median_nodes": statistics.median(j.nodes for j in jobs),
        "median_runtime_s": statistics.median(j.runtime_s for j in jobs),
        "median_runtime_over_estimate": round(statistics.median(ratio), 3),
        "share_at_max_estimate": round(sum(j.estimate_s == p.max_runtime_s for j in jobs) / len(jobs), 3),
        "offered_load": round(sum(j.nodes * j.runtime_s for j in jobs) / (p.nodes * p.duration_s), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic HPC job workload")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--nodes", type=int, default=64)
    parser.add_argument("--days", type=float, default=7)
    parser.add_argument("--max-runtime-hours", type=int, default=24)
    parser.add_argument("--arar", type=float, default=1.0)
    parser.add_argument("--start-hour", type=float, default=0.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    params = Params(args.seed, args.nodes, args.days * 86400.0, args.max_runtime_hours * 3600, args.arar, args.start_hour)
    try:
        jobs = generate(params)
    except ValueError as error:
        parser.error(str(error))
    summary = summarize(jobs, params)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"params": asdict(params), "summary": summary, "jobs": [asdict(j) for j in jobs]}, indent=1), encoding="utf-8")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
