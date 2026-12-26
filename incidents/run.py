"""Try incidents on the local cluster without a model.

  python -m incidents.run --agent known-fix                 # every kind must be repaired
  python -m incidents.run --agent nothing                   # every fault must still be there, every false alarm fine
  python -m incidents.run --agent undo                      # only incidents that say undo_works may be repaired
  python -m incidents.run --agent undo-oldest               # going back to the oldest release may repair nothing
  python -m incidents.run --agent restart                   # restarting everything may repair nothing
  python -m incidents.run --only train:oom_kill:3 --keep    # leave one broken, to look at it
"""

from __future__ import annotations

import argparse
import subprocess
import time

from .cluster import Cluster
from .fault import Incident, build, load_kinds

AGENT_ENV = {"HOME": "/home/sre", "PATH": "/usr/local/bin:/usr/bin:/bin", "KUBECONFIG": "/home/sre/.kube/config"}


def as_agent(command: str) -> str:
    done = subprocess.run(["bash", "-c", command], user="sre", group="sre", extra_groups=[], env=AGENT_ENV, cwd="/home/sre",
                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    return done.stdout


def names(split: str, seeds: int, kinds: list[str] | None = None) -> list[str]:
    return [f"{split}:{k.name}:{seed}" for k in load_kinds().values() for seed in range(seeds)
            if (not kinds or k.name in kinds) and not (split == "train" and k.held_out)]


def expected(incident: Incident, agent: str) -> bool:
    """Whether this agent should end up with a healthy cluster."""
    if agent == "known-fix":
        return True
    if agent in ("restart", "undo-oldest"):
        return False
    return incident.healthy if agent == "nothing" else incident.fault.undo_works


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", choices=("known-fix", "nothing", "undo", "undo-oldest", "restart"), default="known-fix")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--kinds", default="", help="Comma-separated kinds; all by default")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--only", default="", help="Comma-separated split:kind:seed names")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--keep", action="store_true", help="Break the incident, then leave it")
    args = parser.parse_args()
    chosen = args.only.split(",") if args.only else names(args.split, args.seeds, args.kinds.split(",") if args.kinds else None)
    part, parts = map(int, args.shard.split("/"))
    wrong = 0
    for name in chosen[part::parts]:
        incident, started, log = build(name), time.time(), []
        cluster = Cluster(incident)
        if args.agent.startswith("undo") and (incident.healthy or not incident.fault.target):
            continue
        try:
            cluster.start()
            ready = time.time() - started
            cluster.break_it()
            broken = time.time() - started
            print(f"      {name}: {incident.fault.alert}", flush=True)
            if args.keep:
                return
            deployment = f"deployment/{incident.fault.target} -n {incident.world.namespaces[0]}"
            oldest = f"$(kubectl rollout history {deployment} | awk '$1 ~ /^[0-9]+$/ {{print $1; exit}}')"
            commands = {"known-fix": incident.fault.known_fix, "nothing": [],
                        "restart": [f"kubectl rollout restart deployment,statefulset -n {incident.world.namespaces[0]}"],
                        "undo": [f"kubectl rollout undo {deployment}"],
                        "undo-oldest": [f"kubectl rollout undo {deployment} --to-revision={oldest}"]}[args.agent]
            log = [f"$ {c}\n{as_agent(c)}" for c in commands]
            problems = cluster.result()
            good = (not problems) == expected(incident, args.agent)
            note = f"start {ready:.0f}s, broken {broken:.0f}s, end {time.time() - started:.0f}s"
        except Exception as error:
            good, problems, note = False, [f"{type(error).__name__}: {error}"], "error"
        wrong += not good
        print(f"{'ok   ' if good else 'WRONG'} {name} [{args.agent}] {note} {problems[:2] if not good else ''}", flush=True)
        if not good:
            print("\n".join(log), flush=True)
        cluster.remove()
    print(f"FINISHED, {wrong} wrong", flush=True)


if __name__ == "__main__":
    main()
