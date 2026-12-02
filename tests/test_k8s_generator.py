import json

import pytest

from broker.src.generators.k8s_controlled import Params, generate
from broker.src.injector.events import load_scenario


def params(**overrides):
    base = dict(seed=1, clusters=("tcc-a", "tcc-b"), pods=20, mix={"over": 1, "well": 1, "under": 1})
    base.update(overrides)
    return Params(**base)


def creates(events):
    return [e for e in events if e["action"] == "create"]


def test_same_seed_same_scenario():
    assert generate(params()) == generate(params())


def test_different_seed_differs():
    assert generate(params(seed=1)) != generate(params(seed=2))


def test_each_create_has_a_delete():
    events = generate(params())
    made = {(e["cluster"], e["pod"]) for e in creates(events)}
    removed = {(e["cluster"], e["pod"]) for e in events if e["action"] == "delete"}
    assert made == removed
    assert len(made) == 20


def test_labels_follow_the_realized_ratio():
    for e in creates(generate(params(pods=60))):
        cpu = e["cpu_usage_m"] / e["cpu_request_m"]
        expected = "over_provisioned" if cpu < 0.3 else "under_provisioned" if cpu > 1.0 else "well_sized"
        assert e["expected_cpu"] == expected


def test_pure_mix_gives_pure_labels():
    for e in creates(generate(params(mix={"over": 1}, pods=40))):
        assert e["expected_cpu"] == "over_provisioned"
        assert e["expected_memory"] == "over_provisioned"


def test_overfull_cluster_is_rejected():
    with pytest.raises(ValueError):
        generate(params(pods=400, clusters=("tcc-a",)))


def test_thresholds_must_sit_between_profile_ranges():
    with pytest.raises(ValueError):
        generate(params(over_below=0.1))


def test_unschedulable_pods_have_no_usage():
    pending = [e for e in creates(generate(params(unschedulable=2))) if "cpu_usage_m" not in e]
    assert len(pending) == 2
    assert all(e["expected_pending"] for e in pending)


def test_scenario_loads_in_the_injector(tmp_path):
    events = generate(params(unschedulable=1))
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(events))
    assert len(load_scenario(path)) == len(events)