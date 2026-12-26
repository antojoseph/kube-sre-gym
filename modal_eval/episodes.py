"""Let an agent work on incidents in the local k3s, and print one RESULT line of JSON per incident.

The agent is the pi coding agent (https://pi.dev) driving a model behind an OpenAI-compatible server, or
"known-fix", which runs the documented fix. The latter needs no GPU and proves that the cluster and judge work.
Either one works in a shell as the unprivileged user "sre", with the real kubectl.

There are two suites: "classic", the gym's own fixed incidents, and "generated", the randomised ones in incidents/.

modal_eval/k3s.sh starts the cluster and then this script.
"""

from __future__ import annotations

import argparse
import copy
import functools
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("EPISODE_LOG", os.devnull)
os.environ["MAX_WORKERS"] = "1"  # nobody shares this cluster, so its deployments need no extra tolerations

COMPOUND_SEEDS = (2, 5)
MAX_TURNS, MAX_SECONDS, COMMAND_SECONDS = 40, 600, 120
HOME = Path("/home/sre")
AGENT_ENV = {"HOME": str(HOME), "USER": "sre", "PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8",
             "KUBECONFIG": str(HOME / ".kube/config")}
CHANGES = re.compile(r"kubectl\b.*\b(set|patch|scale|undo|restart|delete|taint|apply|edit|replace|create|cordon|uncordon)\b")
TASK = """You are the engineer on call for a Kubernetes cluster. This alert just fired:

{alert}

Find the cause and fix it in the live cluster. kubectl is already set up, and the applications run in the \
namespaces {namespaces}. There are no manifests on this machine and nobody is available to answer \
questions. {ending}"""
CLASSIC_ENDING = "Before you finish, check that every pod in those namespaces is running and ready."
GENERATED_ENDING = ("Before you finish, check that every application in those namespaces really works again. If it turns out "
                    "that nothing is broken, change nothing and say so.")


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


def tidy_home(login: str) -> None:
    """Stop what the last agent left running and remove its files, so that the next one cannot find an old answer."""
    subprocess.run(["pkill", "-KILL", "-u", "sre"])
    for path in HOME.iterdir():
        shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
    subprocess.run(["find", "/tmp", "/var/tmp", "/dev/shm", "-mindepth", "1", "-user", "sre", "-delete"], check=True)
    (HOME / ".kube").mkdir()
    (HOME / ".kube/config").write_text(login)
    subprocess.run(["chown", "-R", "sre:sre", str(HOME / ".kube")], check=True)


def run_known_fix(_task: str, commands: list[str]) -> dict:
    steps = []
    for command in commands:
        shell = start_as_agent(["bash", "-c", command], stderr=subprocess.STDOUT)
        steps.append({"command": command, "output": shell.communicate(timeout=120)[0][:2000]})
    return {"steps": steps, "ended": "done"}


def run_pi(task: str, _known_fix: list[str]) -> dict:
    """Give pi the task and let it work until it stops by itself or hits a limit."""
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
    # pi lets a command run forever, so "kubectl logs -f" would use up the whole episode
    (HOME / ".pi/agent/extensions").mkdir(exist_ok=True)
    (HOME / ".pi/agent/extensions/command-limit.ts").write_text(f"""export default (pi) => pi.on("tool_call", (event) => {{
  if (event.toolName === "bash") event.input.timeout = Math.min(event.input.timeout || Infinity, {COMMAND_SECONDS});
}});
""")
    subprocess.run(["chown", "-R", "sre:sre", str(HOME / ".pi")], check=True)
    result = {"steps": [], "ended": "done", "turns": 0, "agent_tokens": 0, "thoughts": [], "final_message": "",
              "lost_tool_call": False}

    def stop(reason: str) -> None:
        result["ended"] = reason
        subprocess.run(["pkill", "-KILL", "-u", "sre"])  # pi and anything it started

    pi = start_as_agent(
        ["pi", "--mode", "json", "--no-session", "--offline", "--provider", "eval", "--model", os.environ["AGENT_MODEL"],
         "--thinking", "medium", task],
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
            thought = "".join(p.get("thinking", "") for p in message["content"] if p["type"] == "thinking")
            text = "".join(p.get("text", "") for p in message["content"] if p["type"] == "text")
            if "</think>" in text:  # vLLM returns later reasoning as ordinary text
                more, text = text.rsplit("</think>", 1)
                thought += more
            result["thoughts"].append(thought[:3000])
            result["final_message"] = text.strip()[:4000]
            result["lost_tool_call"] = "<tool_call>" in thought + text and message.get("stopReason") != "toolUse"
        elif kind == "turn_end":
            result["turns"] += 1
            if result["turns"] >= MAX_TURNS and event["toolResults"]:
                stop("turn_limit")
    code = pi.wait()
    deadline.cancel()
    result["steps"] += [{"command": command, "output": "(still running at the end)"} for command in running.values()]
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


def run_classic(env, cleaner: Cleaner, login: str, run_agent, name: str) -> dict:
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
        tidy_home(login)
        cleaner.clean()
        env.reset(seed=0, fault_type=scenario.failure_type, difficulty=scenario.difficulty)
        result["reset_seconds"] = round(time.time() - started, 1)
        task = TASK.format(alert=scenario.alert_message, namespaces="payments, frontend and auth", ending=CLASSIC_ENDING)
        result |= run_agent(task, known_fixes(env, scenario))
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


def run_generated(judge, login: str, run_agent, name: str) -> dict:
    from incidents.cluster import Cluster, kubectl
    from incidents.fault import build
    from models import ScenarioSpec

    incident = build(name)
    fault, cluster = incident.fault, Cluster(incident)
    result = {"incident": name, "fault": incident.kind, "alert": fault.alert, "solved": False, "cluster_fixed": False,
              "undo_works": fault.undo_works, "judge": "", "steps": [], "ended": "error"}
    tokens_before = dict(getattr(judge.llm, "tokens", {}))
    started = time.time()
    try:
        tidy_home(login)
        cluster.start()
        cluster.break_it()
        result["reset_seconds"] = round(time.time() - started, 1)
        result |= run_agent(TASK.format(alert=fault.alert, namespaces=" and ".join(incident.world.namespaces),
                                        ending=GENERATED_ENDING), fault.known_fix)
        problems = cluster.result()
        result["cluster_fixed"], result["health"] = not problems, "; ".join(problems)[:600] or "everything works"
        if incident.healthy:
            result["solved"] = result["cluster_fixed"]  # nothing was changed, so there is no repair to judge
        elif result["cluster_fixed"]:
            pods = "\n".join(kubectl(f"get pods -n {ns}") for ns in incident.world.namespaces)
            history = [{"step": i, **s} for i, s in enumerate(result["steps"], 1) if CHANGES.search(s["command"])]
            namespace = incident.world.namespaces[0]
            scenario = ScenarioSpec(incident.kind, namespace, fault.target, {}, fault.root_cause, 0.5, fault.alert, fault.fix)
            result["solved"], result["judge"] = judge.verify_resolution(scenario, history, pods)
    except Exception as exc:  # one broken episode must not lose the others
        result["error"] = f"{type(exc).__name__}: {exc}"[:600]
    finally:
        cluster.remove()
    result["seconds"] = round(time.time() - started, 1)
    result["judge_tokens"] = {k: v - tokens_before[k] for k, v in getattr(judge.llm, "tokens", {}).items()}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("known-fix", "pi"), default="known-fix")
    parser.add_argument("--suite", choices=("classic", "generated"), default="classic")
    parser.add_argument("--split", choices=("train", "test"), default="test", help="Which generated incidents")
    parser.add_argument("--seeds", type=int, default=1, help="How many different incidents of each generated kind")
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--shard", default="0/1", help="Run only part i of n, as i/n")
    parser.add_argument("--only", default="", help="Comma-separated incident names")
    args = parser.parse_args()
    if args.suite == "generated":
        from incidents.run import names as generated_names

        names = args.only.split(",") if args.only else generated_names(args.split, args.seeds)
    else:
        names = args.only.split(",") if args.only else incident_names()
        if unknown := set(names) - set(incident_names()):
            raise SystemExit(f"Unknown incidents {sorted(unknown)}. Choose from: {', '.join(incident_names())}")
    shard, shards = map(int, args.shard.split("/"))
    jobs = [(attempt, name) for attempt in range(args.attempts) for name in names][shard::shards]

    import server.kube_sre_gym_environment as environment

    logging.disable(logging.WARNING)
    if "LLM_BACKEND" not in os.environ:
        environment.LLMClient = AlwaysAgrees
    login = (HOME / ".kube/config").read_text()
    run_agent = run_pi if args.agent == "pi" else run_known_fix
    if args.suite == "generated":
        from server.judge import LLMJudge

        run = functools.partial(run_generated, LLMJudge(environment.LLMClient()), login, run_agent)
    else:
        run = functools.partial(run_classic, environment.KubeSreGymEnvironment(), Cleaner(), login, run_agent)
    for attempt, name in jobs:
        print("RESULT " + json.dumps({"attempt": attempt, **run(name)}), flush=True)
    print(f"FINISHED {len(jobs)} episodes", flush=True)


if __name__ == "__main__":
    main()
