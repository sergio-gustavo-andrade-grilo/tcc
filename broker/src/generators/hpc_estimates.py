"""Modal user runtime estimates, after Tsafrir, Etsion and Feitelson (JSSPP 2005),
"Modeling User Runtime Estimates" (default configuration, sections 6 to 10).

Transcribed from the paper; NOT checked against the authors' C++ code (available at the
Parallel Workloads Archive). Tables 5 and 6 were read from a text extraction of the PDF.
"""
import bisect
import math
import random
from collections import Counter

# Section 9.2 + Table 5: the 15 head times shared by all logs (5 min ... 18 h).
JOINT_HEAD_TIMES_S = (300, 600, 900, 1200, 1800, 3600, 7200, 10800, 14400,
                      18000, 21600, 28800, 36000, 43200, 64800)
# Section 9.2, step 3: units used to complete the head to 20 values (200h, 100h, 50h, 10h, 5h, 2h, 1h, 20m, 10m, 5m).
T_ROUND_S = tuple(h * 3600 for h in (200, 100, 50, 10, 5, 2, 1)) + (1200, 600, 300)

HEAD_SIZE = 20
HEAD_MASS = 89.0                                         # % of jobs covered by the head (section 8)
HEAD_ALPHA, HEAD_BETA, HEAD_GAMMA = 14.05, -0.18, 0.46   # Figure 10, exponential head model
TAIL_OMEGA, TAIL_RHO = 795.6, -2.27                      # Figure 10, power-law tail model

# Table 3: linear model of K (distinct estimates) as a function of N (jobs).
K_POINTS = ((0, 0), (20, 10), (200, 20), (1_000, 35), (10_000, 90), (70_000, 340), (250_000, 565))

# Table 6: ttr -> popularity ranks in SDSC-106, CTC, KTH4H, BLUE.
F_LOG = {
    0: (3, 1, 1, 1), 1: (1, 3, 4, 6), 2: (4, 4, 10, 5), 3: (17, 2, 14, 3),
    4: (13, 12, 20, 7), 5: (7, 9, 2, 2), 6: (8, 8, 3, 18), 7: (18, 18, 7, 19),
    8: (2, 6, 12, 4), 9: (6, 7, 6, 11), 10: (16, 11, 19, 20), 11: (10, 20, 5, 9),
    12: (5, 16, 18, 10), 13: (15, 5, 16, 14), 14: (14, 14, 9, 13), 15: (19, 13, 17, 16),
    16: (11, 10, 15, 15), 17: (12, 15, 13, 17), 18: (9, 17, 8, 8), 19: (20, 19, 11, 12),
}


def num_estimates(n_jobs: int) -> int:
    """K as a function of N (Table 3). Floor of 21 is an adaptation (source tag C)."""
    if n_jobs >= K_POINTS[-1][0]:
        return max(HEAD_SIZE + 1, round(1.1 * n_jobs ** 0.5))  # power model, Figure 7
    for (n0, k0), (n1, k1) in zip(K_POINTS, K_POINTS[1:]):
        if n_jobs <= n1:
            return max(HEAD_SIZE + 1, round(k0 + (k1 - k0) * (n_jobs - n0) / (n1 - n0)))
    raise AssertionError("unreachable")


def head_times(t_max: int) -> list[int]:
    chosen = [t_max] + [t for t in JOINT_HEAD_TIMES_S if t < t_max]
    for unit in T_ROUND_S:
        if len(chosen) >= HEAD_SIZE:
            break
        for t in range((t_max - 1) // unit * unit, 0, -unit):  # multiples of unit below t_max, largest first
            if t not in chosen:
                chosen.append(t)
                if len(chosen) == HEAD_SIZE:
                    break
    if len(chosen) < HEAD_SIZE:
        raise ValueError("max runtime too small: the model needs 20 round values up to it")
    return sorted(chosen)


def head_percentages() -> list[float]:
    rest = [HEAD_ALPHA * math.exp(HEAD_BETA * j) + HEAD_GAMMA for j in range(2, HEAD_SIZE + 1)]
    return [HEAD_MASS - sum(rest)] + rest


def tail_percentages(k: int) -> list[float]:
    raw = [TAIL_OMEGA * i ** TAIL_RHO for i in range(HEAD_SIZE + 1, k + 1)]
    scale = (100.0 - HEAD_MASS) / sum(raw)
    return [r * scale for r in raw]


def time_values(k: int, t_max: int) -> list[int]:
    """F_tim(i) = T_max * (a-1)(i/K) / (a - i/K), a = 1 + 12.1 K^-0.6, in multiples of 60 s (section 7)."""
    a = 1 + 12.1 * k ** -0.6
    used = {t_max}
    values = []
    for i in range(1, k):
        x = i / k
        t = t_max * (a - 1) * x / (a - x)
        v = max(60, int(round(t / 60)) * 60)
        if v in used:
            v = max(1, int(round(t)))
            while v in used:
                v += 1
        used.add(v)
        values.append(v)
    values.append(t_max)
    return values


def merge_head(times: list[int], head: list[int]) -> list[tuple[int, bool]]:
    """Head times replace the closest generated values (section 9.2)."""
    out = list(times)
    is_head = [False] * len(times)
    free = list(range(len(times)))
    for h in sorted(head):
        j = min(free, key=lambda idx: abs(out[idx] - h))
        out[j] = h
        is_head[j] = True
        free.remove(j)
    return sorted(zip(out, is_head))


def head_rank_map(rng: random.Random) -> dict[int, int]:
    """The pool algorithm (section 9.3): top-twenty time rank -> popularity rank."""
    mapping = {0: 1}
    mapped = {1}
    pool: list[int] = []
    for ttr in range(1, HEAD_SIZE):
        pool += [rank for rank in F_LOG[ttr] if rank not in mapped]
        full = sorted(rank for rank, n in Counter(pool).items() if n >= 4)
        if full:
            rank = full[0]
        elif pool:
            rank = min(rng.choice(pool), rng.choice(pool))
        else:
            rank = min(set(range(2, HEAD_SIZE + 1)) - mapped)
        mapping[ttr] = rank
        mapped.add(rank)
        pool = [r for r in pool if r != rank]
    return mapping


def estimate_modes(n_jobs: int, t_max: int, rng: random.Random) -> list[tuple[int, float]]:
    """(estimate in seconds, percent of jobs) pairs."""
    k = num_estimates(n_jobs)
    merged = merge_head(time_values(k, t_max), head_times(t_max))
    head_pct = head_percentages()
    tail_pct = tail_percentages(k)
    rng.shuffle(tail_pct)  # tail: uniform random mapping (section 9.1)
    ranks = head_rank_map(rng)
    ttr_of = {t: i + 1 for i, t in enumerate(sorted(t for t, h in merged if h and t != t_max))}
    tail_iter = iter(tail_pct)
    modes = []
    for t, is_head in merged:
        if is_head:
            rank = 1 if t == t_max else ranks[ttr_of[t]]
            modes.append((t, head_pct[rank - 1]))
        else:
            modes.append((t, next(tail_iter)))
    return modes


def sample_estimates(n_jobs: int, t_max: int, rng: random.Random) -> list[int]:
    modes = estimate_modes(n_jobs, t_max, rng)
    total = sum(p for _, p in modes)
    raw = [n_jobs * p / total for _, p in modes]
    counts = [int(r) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - counts[i], reverse=True)[: n_jobs - sum(counts)]:
        counts[i] += 1
    estimates: list[int] = []
    for (t, _), c in zip(modes, counts):
        estimates.extend([t] * c)
    return estimates


def assign_estimates(runtimes: list[int], estimates: list[int], rng: random.Random, t_max: int) -> list[int]:
    """Random shuffle under the constraint estimate >= runtime (section 11.2).
    Runtimes are processed longest first, which keeps the pairing feasible."""
    remaining = sorted(estimates)
    out = [0] * len(runtimes)
    for i in sorted(range(len(runtimes)), key=lambda i: -runtimes[i]):
        lo = bisect.bisect_left(remaining, runtimes[i])
        if lo >= len(remaining):
            out[i] = t_max  # not expected: no long enough estimate left
            continue
        out[i] = remaining.pop(rng.randrange(lo, len(remaining)))
    return out
