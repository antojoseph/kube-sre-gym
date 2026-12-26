"""Checks of the generated incidents that need no cluster. incidents/run.py tests them on a real one."""

import json
import random
import re

import pytest

from incidents.fault import HISTORIES, build, load_kinds, releases
from incidents.run import names
from incidents.world import DOMAINS, container, make_world

TRAIN, TEST = names("train", 6), names("test", 6)


@pytest.mark.parametrize("name", TRAIN + TEST)
def test_incident_is_repeatable_and_complete(name):
    first, second = build(name), build(name)
    assert first.world.objects == second.world.objects
    assert (first.fault.alert, first.fault.actions, first.fault.known_fix) == (
        second.fault.alert, second.fault.actions, second.fault.known_fix)
    fault = first.fault
    assert fault.alert and fault.root_cause and fault.fix and fault.actions
    assert bool(fault.known_fix) != first.healthy
    re.compile(fault.evidence)
    assert not fault.undo_works or fault.target
    broken = json.dumps(fault.actions).lower()
    assert not re.search(r"broken|\bfault|inject|sabotage|chaos", broken), "the cluster would give the answer away"


def test_training_never_sees_the_held_out_kinds_or_businesses():
    kinds = load_kinds()
    held_out = {k.name for k in kinds.values() if k.held_out}
    assert held_out and not held_out & {n.split(":")[1] for n in TRAIN}
    assert held_out <= {n.split(":")[1] for n in TEST}
    with pytest.raises(ValueError):
        build(f"train:{min(held_out)}:0")
    assert not set(DOMAINS["train"]) & set(DOMAINS["test"])
    for name in TRAIN:
        assert set(build(name).world.namespaces) <= set(DOMAINS["train"])


@pytest.mark.parametrize("name", sorted({n.rpartition(":")[0] for n in TRAIN + TEST}))
def test_every_kind_varies(name):
    incidents = [build(f"{name}:{seed}") for seed in range(30)]
    assert len({i.fault.alert for i in incidents}) > 10
    # Without the names of the apps, there must still be several alerts
    plain = {re.sub(r"[\w.-]*(%s)[\w.-]*" % "|".join(i.world.namespaces), "X", i.fault.alert) for i in incidents}
    assert len(plain) >= 2


def test_undo_does_not_repair_most_releases():
    incidents = [build(f"train:{kind}:{seed}") for kind in {n.split(":")[1] for n in TRAIN} for seed in range(20)]
    released = [i for i in incidents if i.fault.target]
    share = sum(i.fault.undo_works for i in released) / len(released)
    assert released and share < 0.5, f"rollout undo repairs {share:.0%}"


@pytest.mark.parametrize("history", HISTORIES)
def test_release_histories(history):
    world = make_world(random.Random(1), "train")
    app = world.app("api")

    def set_image(tag):
        return lambda manifest: container(manifest).update(image=tag)

    actions, undo_works = releases(world, app, random.Random(2), [set_image("a"), set_image("b")], history)
    images = [container(manifest)["image"] for (manifest,) in actions]
    assert undo_works == (history == "clean")
    assert len(images) == (1 if history == "clean" else 2)
    assert set(images) <= {"a", "b"} and (len(set(images)) == 2) == (history == "both_bad")
    versions = [m["spec"]["template"]["metadata"]["labels"]["version"] for (m,) in actions]
    assert len(set(versions)) == len(versions), "each release must become its own revision"
