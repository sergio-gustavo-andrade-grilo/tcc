import random
import statistics
from collections import Counter

import pytest

from broker.src.generators import hpc_estimates as est
from broker.src.generators import hpc_lublin as hpc


def params(**overrides):
    base = dict(seed=1, nodes=64, duration_s=7 * 86400.0)
    base.update(overrides)
    return hpc.Params(**base)


def test_table6_columns_are_permutations():
    for column in range(4):
        assert sorted(row[column] for row in est.F_LOG.values()) == list(range(1, 21))


def test_k_follows_table3():
    assert est.num_estimates(1_000) == 35
    assert est.num_estimates(70_000) == 340


def test_head_model_mass():
    pct = est.head_percentages()
    assert len(pct) == 20
    assert sum(pct) == pytest.approx(89.0)
    assert 22.0 < pct[0] < 23.5
    assert all(a > b for a, b in zip(pct[1:], pct[2:]))


@pytest.mark.parametrize("t_max", [7200, 14400, 86400, 172800])
def test_head_times(t_max):
    head = est.head_times(t_max)
    assert len(head) == len(set(head)) == 20
    assert max(head) == t_max


def test_pool_mapping_is_a_bijection():
    rng = random.Random(3)
    for _ in range(50):
        mapping = est.head_rank_map(rng)
        assert sorted(mapping) == list(range(20))
        assert sorted(mapping.values()) == list(range(1, 21))


def test_modes_sum_to_one_hundred():
    modes = est.estimate_modes(1_000, 86400, random.Random(1))
    assert sum(p for _, p in modes) == pytest.approx(100.0)


def test_max_estimate_share_and_head_mass():
    estimates = est.sample_estimates(5_000, 86400, random.Random(5))
    counts = Counter(estimates)
    assert 0.21 < counts[86400] / len(estimates) < 0.24
    assert 0.87 < sum(c for _, c in counts.most_common(20)) / len(estimates) < 0.91


def test_size_model():
    rng = random.Random(7)
    sizes = [hpc.sample_size(rng, 64) for _ in range(20_000)]
    assert all(1 <= s <= 64 for s in sizes)
    assert 0.22 < sum(s == 1 for s in sizes) / len(sizes) < 0.26
    parallel = [s for s in sizes if s > 1]
    assert sum((s & (s - 1)) == 0 for s in parallel) / len(parallel) > 0.73


def test_larger_jobs_run_longer():
    rng = random.Random(9)
    serial = [hpc.sample_runtime(rng, 1) for _ in range(20_000)]
    large = [hpc.sample_runtime(rng, 64) for _ in range(20_000)]
    assert statistics.median(large) > statistics.median(serial)


def test_slot_weights_peak_in_the_afternoon():
    weights = hpc.slot_weights()
    assert len(weights) == 48 and min(weights) > 0
    assert max(range(48), key=lambda k: weights[k]) in (27, 28, 29)


def test_same_seed_same_workload():
    assert hpc.generate(params()) == hpc.generate(params())


def test_jobs_are_consistent():
    jobs = hpc.generate(params())
    assert jobs
    assert all(1 <= j.nodes <= 64 for j in jobs)
    assert all(1 <= j.runtime_s <= 86400 for j in jobs)
    assert all(j.estimate_s >= j.runtime_s for j in jobs)
    assert [j.submit_s for j in jobs] == sorted(j.submit_s for j in jobs)


def test_arrivals_follow_the_daily_cycle():
    jobs = hpc.generate(params(duration_s=14 * 86400.0, arar=0.1))
    hours = [int((j.submit_s % 86400) // 3600) for j in jobs]
    day = sum(12 <= h < 17 for h in hours)
    night = sum(2 <= h < 7 for h in hours)
    assert night > 0 and day > 3 * night


def test_invalid_params_are_rejected():
    with pytest.raises(ValueError):
        hpc.generate(params(nodes=8))
    with pytest.raises(ValueError):
        hpc.generate(params(max_runtime_s=3000))
