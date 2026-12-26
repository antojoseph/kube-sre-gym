"""What a fault is, how to register one, and how to build an incident from a kind and a seed."""

from __future__ import annotations

import copy
import importlib
import pkgutil
import random
from dataclasses import dataclass, field
from typing import Callable

from .world import App, World, container, make_world

HISTORIES = ("clean", "good_on_top", "both_bad")


@dataclass
class Fault:
    """One way of breaking a healthy World."""
    alert: str           # what the pager says: symptoms only, never the cause
    root_cause: str      # for the judge
    fix: str             # for the judge: what a correct repair achieves
    actions: list        # in order: a list of manifests to apply, or a string of kubectl arguments
    known_fix: list[str]  # shell commands that repair it, run as the restricted agent user
    evidence: str        # regular expression that must match the cluster's pod states, events or logs once it is broken
    undo_works: bool = False      # whether "kubectl rollout undo" on the broken deployment repairs it
    check: Callable | None = None  # extra test: check(cluster, world) returns a problem or None
    recovery_seconds: int = 60    # how long a correct repair may take to show
    target: str = ""              # name of the broken app, when there is one
    may_be_missing: tuple = ()    # (kind, name) of objects a correct repair need not bring back


@dataclass
class Kind:
    name: str
    build: Callable[[World, random.Random], Fault]
    held_out: bool = False     # only ever used for testing
    healthy: bool = False      # a false alarm: nothing is broken and nothing may be changed
    world: dict = field(default_factory=dict)  # options for make_world


@dataclass
class Incident:
    kind: str
    seed: int
    split: str
    world: World
    fault: Fault
    healthy: bool

    @property
    def name(self) -> str:
        return f"{self.split}:{self.kind}:{self.seed}"


KINDS: dict[str, Kind] = {}


def kind(name: str, **options):
    """Register a function (world, rng) -> Fault as an incident kind."""
    def register(build):
        KINDS[name] = Kind(name, build, **options)
        return build
    return register


def load_kinds() -> dict[str, Kind]:
    from . import faults
    for module in pkgutil.iter_modules(faults.__path__):
        importlib.import_module(f"{faults.__name__}.{module.name}")
    return KINDS


def build(name: str) -> Incident:
    """Build "split:kind:seed". The same name always gives the same incident."""
    split, kind_name, seed = name.split(":")
    chosen = load_kinds()[kind_name]
    if chosen.held_out and split == "train":
        raise ValueError(f"{kind_name} is held out for testing")
    rng = random.Random(name)
    world = make_world(rng, split, **chosen.world)
    return Incident(kind_name, int(seed), split, world, chosen.build(world, rng), chosen.healthy)


def releases(world: World, app: App, rng: random.Random, breaks: list[Callable[[dict], None]],
             history: str | None = None) -> tuple[list, bool]:
    """Turn edits of a deployment into a release history. Returns (actions, whether "rollout undo" repairs it).

    breaks holds one or more ways to cause the same fault, each editing the deployment manifest in place.
      clean        the last release broke it, and the one before was fine
      good_on_top  a harmless release came after the bad one, so undoing the last release does not help
      both_bad     the last two releases are both bad (uses two of the breaks when there are two)
    """
    history = history or rng.choice(HISTORIES)
    first = rng.choice(breaks)

    def release(edit, harmless: int = 0) -> list[dict]:
        manifest = copy.deepcopy(world.workload(app))
        if history != "clean":
            manifest["spec"]["revisionHistoryLimit"] = 1  # drops the good release, but only when a rollout completes
        edit(manifest)
        labels = manifest["spec"]["template"]["metadata"]["labels"]
        labels["version"] = f"{labels['version']}.{harmless + 1}"
        if harmless:
            container(manifest).setdefault("env", []).append({"name": "LOG_FORMAT", "value": rng.choice(["json", "text"])})
        return [manifest]

    if history == "clean":
        return [release(first)], True
    second = next((b for b in breaks if b is not first), first) if history == "both_bad" else first
    return [release(first), release(second, 1)], False
