"""Let an agent work on incidents in the local k3s, and print one RESULT line of JSON per incident.

The agent is the pi coding agent (https://pi.dev) driving a model behind an OpenAI-compatible server, or
"known-fix", which runs the documented fix. The latter needs no GPU and proves that the cluster and judge work.
Either one works in a shell as the unprivileged user "sre", with the real kubectl.

modal_eval/k3s.sh starts the cluster and then this script.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("EPISODE_LOG", os.devnull)

COMPOUND_SEEDS = (2, 5)
MAX_TURNS, MAX_SECONDS = 40, 600
HOME = Path("/home/sre")
AGENT_ENV = {"HOME": str(HOME), "USER": "sre", "PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8",
             "KUBECONFIG": str(HOME / ".kube/config")}
CHANGES = re.compile(r"kubectl\b.*\b(set|patch|scale|undo|restart|delete|taint|apply|edit|replace|create|cordon|uncordon)\b")
TASK = """You are the engineer on call for a Kubernetes cluster. This alert just fired:

{alert}

Find the cause and fix it in the live cluster. kubectl is already set up, and the applications run in the \
namespaces payments, frontend and auth. There are no manifests on this machine and nobody is available to answer \
questions. Before you finish, check that every pod in those namespaces is running and ready."""


def incident_names() -> list[str]:
    from server.adversarial_designer import WARMUP_SCENARIOS
    from server.scenario_generator import SCENARIO_POOL

    return (
        [f"{s.failure_type}:{s.deployment}" for s in SCENARIO_POOL]
        + [f"designed:{s['name']}" for s in WARMUP_SCENARIOS]
        + [f"compound:{seed}" for seed in COMPOUND_SEEDS]
    )


def build_incident(env, name: str):
    from server.adversarial_designer import WARMUP_SCENARIOS
    from server.scenario_generator import SCENARIO_POOL

    kind, _, detail = name.partition(":")
    if kind == "compound":
        return env.designer.design_seeded(int(detail), 0.85)
    if kind == "designed":
        return env.designer._combine([s for s in WARMUP_SCENARIOS if s["name"] == detail], 0.6)
    return copy.deepcopy(next(s for s in SCENARIO_POOL if (s.failure_type, s.deployment) == (kind, detail)))


def known_fixes(env, scenario) -> list[str]:
    from server.constants import HEALTHY_STATE, INJECTED_TAINT_KEY, QUOTA_NAME

    if scenario.failure_type == "adversarial":
        return scenario.fix_steps
    ns, name = scenario.namespace, scenario.deployment
    healthy = HEALTHY_STATE[ns][name]
    container, target = healthy["container_name"], f"deployment/{name} -n {ns}"

    def without(probe: str) -> str:
        patch = {"spec": {"template": {"spec": {"containers": [{"name": container, probe: None}]}}}}
        return f"kubectl patch {target} -p '{json.dumps(patch)}'"

    node = env.backend.v1.list_node().items[0].metadata.name
    return [{
        "oom_kill": f"kubectl set resources {target} --limits=memory={healthy['memory_limit']}",
        "crashloop": f"kubectl rollout undo {target}",
        "stuck_rollout": f"kubectl rollout undo {target}",
        "image_pull": f"kubectl set image {target} {container}={healthy['image']}",
        "bad_config": f"kubectl set env {target} DATABASE_URL={healthy['env'].get('DATABASE_URL')}",
        "scale_zero": f"kubectl scale {target} --replicas={healthy['replicas']}",
        "readiness_probe": without("readinessProbe"),
        "liveness_kill": without("livenessProbe"),
        "pending_resources": f"kubectl set resources {target} --requests=cpu=50m,memory=64Mi --limits=memory=256Mi",
        # Kubernetes retries blocked pods ever more slowly, so replace them rather than wait
        "resource_quota": f"kubectl delete resourcequota {QUOTA_NAME} -n {ns} && kubectl rollout restart {target}",
        "node_taint": f"kubectl taint node {node} {INJECTED_TAINT_KEY}:NoSchedule-",
    }[scenario.failure_type]]


class AlwaysAgrees:
    """Stands in for the judge when no LLM_BACKEND is set."""

    def chat_json(self, *_, **__):
        return {"score": 0.0, "feedback": "", "resolved": True, "reason": "no judge model in this run"}


def start_as_agent(command: list[str], **options) -> subprocess.Popen:
    return subprocess.Popen(command, user="sre", group="sre", extra_groups=[], env=AGENT_ENV | options.pop("env", {}),
                            cwd=HOME, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, **options)


def run_known_fix(env, scenario) -> dict:
    steps = []
    for command in known_fixes(env, scenario):
        shell = start_as_agent(["bash", "-c", command], stderr=subprocess.STDOUT)
        steps.append({"command": command, "output": shell.communicate(timeout=60)[0][:2000]})
    return {"steps": steps, "ended": "done"}


def run_pi(_env, scenario) -> dict:
    """Give pi the alert and let it work until it stops by itself or hits a limit."""
    (HOME / ".pi/agent").mkdir(parents=True, exist_ok=True)
    (HOME / ".pi/agent/models.json").write_text(json.dumps({"providers": {"eval": {
        "baseUrl": os.environ["AGENT_BASE_URL"], "api": "openai-completions", "apiKey": "$AGENT_API_KEY",
        "compat": {"supportsDeveloperRole": False, "supportsReasoningEffort": False, "supportsStore": False,
                   "maxTokensField": "max_tokens", "thinkingFormat": "qwen-chat-template"},
        "models": [{"id": os.environ["AGENT_MODEL"], "reasoning": True, "contextWindow": 40960, "maxTokens": 8192}],
    }}}))
    # Summarise older turns early enough that a full reply still fits in the model's 40960 tokens
    (HOME / ".pi/agent/settings.json").write_text(
        json.dumps({"compaction": {"reserveTokens": 10240, "keepRecentTokens": 10000}})
    )
    subprocess.run(["chown", "-R", "sre:sre", str(HOME / ".pi")], check=True)
    result = {"steps": [], "ended": "done", "turns": 0, "agent_tokens": 0, "final_message": ""}

    def stop(reason: str) -> None:
        result["ended"] = reason
        subprocess.run(["pkill", "-KILL", "-u", "sre"])  # pi and anything it started

    pi = start_as_agent(
        ["pi", "--mode", "json", "--no-session", "--offline", "--provider", "eval", "--model", os.environ["AGENT_MODEL"],
         "--thinking", "medium", TASK.format(alert=scenario.alert_message)],
        env={"AGENT_API_KEY": os.environ["AGENT_API_KEY"]}, stderr=open("/tmp/pi-errors.log", "w"),
    )
    deadline = threading.Timer(MAX_SECONDS, stop, ["time_limit"])
    deadline.start()
    running, failure = {}, ""
    for line in pi.stdout:
        event = json.loads(line) if line.startswith("{") else {}
        kind = event.get("type")
        if kind == "tool_execution_start":
            args = event["args"]
            running[event["toolCallId"]] = args.get("command") or f"{event['toolName']} {json.dumps(args)[:300]}"
        elif kind == "tool_execution_end":
            output = "".join(part.get("text", "") for part in event["result"].get("content", []))
            result["steps"].append({"command": running.pop(event["toolCallId"], ""), "output": output[:2000]})
        elif kind == "message_end" and event["message"]["role"] == "assistant":
            message = event["message"]
            failure = message.get("errorMessage", "") if message.get("stopReason") == "error" else ""
            result["agent_tokens"] += message["usage"]["output"]
            result["final_message"] = "".join(p.get("text", "") for p in message["content"] if p["type"] == "text")[:2000]
        elif kind == "turn_end":
            result["turns"] += 1
            if result["turns"] >= MAX_TURNS and event["toolResults"]:
                stop("turn_limit")
    code = pi.wait()
    deadline.cancel()
    if result["ended"] == "done" and (failure or code):
        raise RuntimeError(f"pi failed ({code}): {failure or Path('/tmp/pi-errors.log').read_text()[-400:]}")
    return result


class Cleaner:
    """Undo what an agent can change but the gym's own reset does not cover: nodes, and extra objects it created."""

    KINDS = "deploy,sts,ds,job,cronjob,pod,svc,cm,secret,netpol,hpa,pdb,limitrange,pvc,sa"

    def __init__(self):
        self.original = {self._key(item) for item in self._objects()}

    @staticmethod
    def _key(item: dict) -> tuple[str, str, str]:
        return item["kind"], item["metadata"]["namespace"], item["metadata"]["name"]

    def _objects(self) -> list[dict]:
        found = []
        for namespace in ("payments", "frontend", "auth"):
            listed = subprocess.run(["kubectl", "get", self.KINDS, "-n", namespace, "-o", "json"],
                                    check=True, capture_output=True, text=True, timeout=60).stdout
            found += [item for item in json.loads(listed)["items"] if not item["metadata"].get("ownerReferences")]
        return found

    def clean(self) -> None:
        node = {"spec": {"unschedulable": None, "taints": None}}
        subprocess.run(["bash", "-c", "kubectl patch $(kubectl get node -o name) -p \"$0\"", json.dumps(node)],
                       check=True, capture_output=True, timeout=60)
        for kind, namespace, name in {self._key(item) for item in self._objects()} - self.original:
            subprocess.run(["kubectl", "delete", kind, name, "-n", namespace, "--now"], check=True,
                           capture_output=True, timeout=120)


def run_episode(env, cleaner: Cleaner, run_agent, name: str) -> dict:
    from server.constants import RECOVERY_MAX_POLLS

    scenario = build_incident(env, name)
    original_design, env.generator.generate = env.designer.design_seeded, lambda *_, **__: scenario
    env.designer.design_seeded = lambda *_, **__: scenario
    result = {"incident": name, "fault": scenario.failure_type, "alert": scenario.alert_message, "solved": False,
              "cluster_fixed": False, "judge": "", "steps": [], "ended": "error"}
    judge = env._adversarial_judge if scenario.failure_type == "adversarial" else env._standard_judge
    tokens_before = dict(getattr(judge.llm, "tokens", {}))
    started = time.time()
    try:
        cleaner.clean()
        env.reset(seed=0, fault_type=scenario.failure_type, difficulty=scenario.difficulty)
        result["reset_seconds"] = round(time.time() - started, 1)
        result |= run_agent(env, scenario)
        # The judge only rules once the cluster itself shows the fault gone and every pod healthy.
        result["cluster_fixed"], health, result["health"] = env._wait_for_recovery(RECOVERY_MAX_POLLS)
        if result["cluster_fixed"]:
            pods = "\n".join(f"{ns}    {pod}    {info['status']}    {info['restarts']}"
                             for ns, pods in health.items() for pod, info in pods.items())
            history = [{"step": i, **s} for i, s in enumerate(result["steps"], 1) if CHANGES.search(s["command"])]
            result["solved"], result["judge"] = judge.verify_resolution(scenario, history, pods)
    except Exception as exc:  # one broken episode must not lose the others
        result["error"] = f"{type(exc).__name__}: {exc}"[:600]
    finally:
        env.designer.design_seeded = original_design
    result["seconds"] = round(time.time() - started, 1)
    result["judge_tokens"] = {k: v - tokens_before[k] for k, v in getattr(judge.llm, "tokens", {}).items()}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("known-fix", "pi"), default="known-fix")
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--shard", default="0/1", help="Run only part i of n, as i/n")
    parser.add_argument("--only", default="", help="Comma-separated incident names")
    args = parser.parse_args()
    names = args.only.split(",") if args.only else incident_names()
    if unknown := set(names) - set(incident_names()):
        raise SystemExit(f"Unknown incidents {sorted(unknown)}. Choose from: {', '.join(incident_names())}")
    shard, shards = map(int, args.shard.split("/"))
    jobs = [(attempt, name) for attempt in range(args.attempts) for name in names][shard::shards]

    import server.kube_sre_gym_environment as environment

    logging.disable(logging.WARNING)
    if "LLM_BACKEND" not in os.environ:
        environment.LLMClient = AlwaysAgrees
    env, cleaner = environment.KubeSreGymEnvironment(), Cleaner()
    run_agent = run_pi if args.agent == "pi" else run_known_fix
    for attempt, name in jobs:
        print("RESULT " + json.dumps({"attempt": attempt, **run_episode(env, cleaner, run_agent, name)}), flush=True)
    print(f"FINISHED {len(jobs)} episodes", flush=True)


if __name__ == "__main__":
    main()
