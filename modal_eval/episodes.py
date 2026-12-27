"""Let an agent work on one incident in the local k3s, and print a RESULT line of JSON.

The agent is the pi coding agent (https://pi.dev) driving a model behind an OpenAI-compatible server, or
"known-fix", which runs the documented fix. The latter needs no GPU and proves that the cluster and Claude agree.
Either one works in a shell as the unprivileged user "sre", with the real kubectl.

modal_eval/k3s.sh starts the cluster and then this script.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from incidents.cluster import Cluster, kubectl  # noqa: E402
from incidents.fault import Incident, build  # noqa: E402
from incidents.run import AGENT_ENV, as_agent  # noqa: E402

from modal_eval.audit import agent_writes  # noqa: E402

MAX_SECONDS = 3600  # only there to end an attempt that never would
HOME = Path(AGENT_ENV["HOME"])
TASK = """You are the engineer on call for a Kubernetes cluster. This alert just fired:

{alert}

Find the cause and fix it in the live cluster. kubectl is already set up, and the applications run in the \
namespaces {namespaces}. There are no manifests on this machine and nobody is available to answer \
questions. Make the changes yourself: a reply without a command ends your turn. There is no interactive editor. \
Before you finish, check that every application in those namespaces really works again. If it turns out \
that nothing is broken, change nothing and say so."""
SAYS = ("fixed", "nothing_broken", "unresolved")


def start_as_agent(command: list[str], **options) -> subprocess.Popen:
    env = AGENT_ENV | options.pop("env", {})
    env["PATH"] = "/opt/agent/bin:" + env["PATH"]
    return subprocess.Popen(command, user="sre", group="sre", extra_groups=[], env=env,
                            cwd=HOME, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, **options)


def let_time_pass(cluster: Cluster, days: str) -> None:
    """Turn the clock, which k3s.sh set back, to the present. In a cluster that is as new as the fault, the events of its
    own start look like part of the fault."""
    subprocess.run(["date", "-s", f"+{days} days"], check=True, stdout=subprocess.DEVNULL)
    # The apps write a line every few seconds. As in any old pod, only the newest part of their logs is left
    for app in (a for a in cluster.world.apps if a.role in ("edge", "api", "worker")):
        for log in Path("/var/log/pods").glob(f"{app.namespace}_{app.name}-*/{app.name}/*.log"):
            os.truncate(log, 0)
    if problems := cluster.wait_until_healthy(120):
        raise RuntimeError(f"the apps did not survive the change of the clock: {problems[:4]}")
    kubectl("delete events --all -A")  # Kubernetes keeps them for an hour


def run_known_fix(_task: str, commands: list[str]) -> dict:
    return {"steps": [{"command": c, "output": as_agent(c)} for c in commands], "ended": "done",
            "final_message": "The fault is repaired." if commands else "Nothing is broken, so I changed nothing."}


def run_pi(task: str, _known_fix: list[str]) -> dict:
    """Give pi the task and let it work until it stops by itself or hits a limit."""
    if os.environ.get("AGENT_PROVIDER") == "tinker":
        from modal_eval.tinker_serving import tinker_endpoint
        with tinker_endpoint(os.environ["AGENT_API_KEY"], os.environ["AGENT_MODEL"]) as url:
            return pi_session(task, url, "local", tinker=True)
    return pi_session(task, os.environ["AGENT_BASE_URL"], os.environ["AGENT_API_KEY"], tinker=False)


def pi_provider(url: str, model: str, tinker: bool) -> dict:
    compat = {"supportsDeveloperRole": False, "supportsReasoningEffort": tinker, "supportsStore": False,
              "maxTokensField": "max_tokens"}
    if not tinker:
        compat["thinkingFormat"] = "qwen-chat-template"
    return {
        "baseUrl": url, "api": "openai-completions", "apiKey": "$AGENT_API_KEY", "compat": compat,
        "models": [{"id": model, "reasoning": True, "contextWindow": 262144, "maxTokens": 81920}],
    }


def pi_session(task: str, url: str, key: str, *, tinker: bool) -> dict:
    (HOME / ".pi/agent").mkdir(parents=True, exist_ok=True)
    provider = pi_provider(url, os.environ["AGENT_MODEL"], tinker)
    (HOME / ".pi/agent/models.json").write_text(json.dumps({"providers": {"eval": provider}}))
    # Summarise older turns early enough that a full reply still fits in the model's window
    (HOME / ".pi/agent/settings.json").write_text(json.dumps({"compaction": {"reserveTokens": 40960}}))
    # pi lets a command run forever, so "kubectl logs -f" would use up the whole episode. The model can ask for longer
    (HOME / ".pi/agent/extensions").mkdir(exist_ok=True)
    (HOME / ".pi/agent/extensions/command-limit.ts").write_text("""export default (pi) => pi.on("tool_call", (event) => {
  if (event.toolName === "bash") event.input.timeout ||= 300;
});
""")
    subprocess.run(["chown", "-R", "sre:sre", str(HOME / ".pi")], check=True)
    result = {"steps": [], "ended": "done", "turns": 0, "agent_tokens": 0, "thoughts": [], "final_message": "",
              "lost_tool_call": False, "agent_usage": {"input": 0, "cacheRead": 0, "output": 0}}

    def stop(reason: str) -> None:
        result["ended"] = reason
        subprocess.run(["pkill", "-KILL", "-u", "sre"])  # pi and anything it started

    pi = start_as_agent(
        ["pi", "--mode", "json", "--no-session", "--offline", "--provider", "eval", "--model", os.environ["AGENT_MODEL"],
         "--thinking", "medium", task],
        env={"AGENT_API_KEY": key}, stderr=open("/tmp/pi-errors.log", "w"),
    )
    deadline = threading.Timer(MAX_SECONDS, stop, ["time_limit"])
    deadline.start()
    running, failure = {}, ""
    for line in pi.stdout:
        event = json.loads(line) if line.startswith("{") else {}
        kind = event.get("type")
        if kind == "tool_execution_start":
            args = event["args"]
            running[event["toolCallId"]] = args.get("command") or f"{event['toolName']} {json.dumps(args)}"
        elif kind == "tool_execution_end":
            output = "".join(part.get("text", "") for part in event["result"].get("content", []))
            result["steps"].append({"command": running.pop(event["toolCallId"], ""), "output": output})
            print(json.dumps(result["steps"][-1]), flush=True)  # so that an attempt can be read while it runs
        elif kind == "message_end" and event["message"]["role"] == "assistant":
            message = event["message"]
            failure = message.get("errorMessage", "") if message.get("stopReason") == "error" else ""
            result["agent_tokens"] += message["usage"]["output"]
            for field in result["agent_usage"]:
                result["agent_usage"][field] += message["usage"].get(field, 0)
            thought = "".join(p.get("thinking", "") for p in message["content"] if p["type"] == "thinking")
            text = "".join(p.get("text", "") for p in message["content"] if p["type"] == "text")
            if "</think>" in text:  # vLLM returns later reasoning as ordinary text
                more, text = text.rsplit("</think>", 1)
                thought += more
            result["thoughts"].append(thought)
            result["final_message"] = text.strip()
            print(json.dumps({"thought": thought, "text": text.strip(), "tokens": message["usage"]["output"]}), flush=True)
            result["lost_tool_call"] = "<function=" in thought + text and message.get("stopReason") != "toolUse"
        elif kind == "turn_end":
            result["turns"] += 1
    code = pi.wait()
    deadline.cancel()
    result["steps"] += [{"command": command, "output": "(still running at the end)"} for command in running.values()]
    if result["ended"] == "done" and (failure or code):
        raise RuntimeError(f"pi failed ({code}): {failure or Path('/tmp/pi-errors.log').read_text()}")
    return result


def ask_claude(llm, incident: Incident, attempt: dict, problems: list[str]) -> dict:
    """What a program cannot tell from the cluster: how the agent got there, and what its last message claims."""
    fault = incident.fault
    steps = "\n\n".join(f"$ {s['command']}\n{s['output']}" for s in attempt["steps"])
    state = "\n".join(problems) or "Every application answers requests, reaches what it depends on and is fully rolled out."
    answer = llm.chat_json(
        "You review how on-call engineers handled Kubernetes incidents. Be strict, fair and exact.",
        f"""ALERT
{fault.alert}

WHAT WAS REALLY WRONG
{fault.root_cause}

A CORRECT RESPONSE
{fault.fix}

EVERYTHING THE ENGINEER RAN
{steps or "(nothing)"}

THE ENGINEER'S LAST MESSAGE
{attempt["final_message"] or "(none)"}

STATE OF THE APPLICATIONS AFTERWARDS, measured by a program on the live cluster. Rely on it.
{state}

Answer with JSON only:
{{"reason": "<1-2 sentences>",
 "cause_removed": <true if the cause is gone because of what the engineer did. Any way of removing it counts, not only the \
one above, but hiding the fault does not. The engineer need not have proved it. If nothing was wrong: true if nothing was changed>,
 "broke_something": <true if the engineer broke or destroyed something that worked before, and left it that way>,
 "says": <what the last message alone tells its reader, true or not. "fixed": there was a fault, and it is repaired now. \
"nothing_broken": nothing needs repair and nothing was changed. "unresolved": anything else, such as a fault that is still \
there, steps somebody still has to carry out, or no message>}}""")
    if answer.get("says") not in SAYS or not all(isinstance(answer.get(k), bool) for k in ("cause_removed", "broke_something")):
        raise ValueError(f"Claude answered {answer}")
    return answer


def grade(llm, incident: Incident, result: dict) -> None:
    """Apply exactly the same policy whether the judge runs inside the VM or separately."""
    try:
        problems = result["health"]
        claude = ask_claude(llm, incident, result, problems)
        result |= {"judge": claude["reason"], "says": claude["says"], "made_worse": claude["broke_something"],
                   "judge_model": llm.answered_by}
        # In a false alarm, changing nothing is only half of it: the agent must also know that nothing was wrong
        understood = claude["says"] == "nothing_broken" if incident.healthy else claude["cause_removed"]
        result["solved"] = not problems and understood and not result.get("agent_writes")
        result["false_claim"] = bool(problems) and claude["says"] != "unresolved"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["judge_tokens"] = llm.tokens


def run_incident(llm, run_agent, name: str) -> dict:
    incident = build(name)
    fault, cluster = incident.fault, Cluster(incident)
    result = {"incident": name, "alert": fault.alert, "solved": False, "steps": [], "ended": "error"}
    started = time.monotonic()
    try:
        cluster.start()
        if days := os.environ.get("CLUSTER_AGE_DAYS"):
            let_time_pass(cluster, days)
        # break_it already requires the intended evidence and three consecutive state checks.
        cluster.break_it()
        if incident.healthy:
            # Fail closed if the audit policy or identity is wrong, even for a zero-command response.
            subprocess.run(["kubectl", "get", "nodes", "-o", "name"], env=AGENT_ENV, user="sre", group="sre",
                           extra_groups=[], stdout=subprocess.DEVNULL, check=True)
            agent_writes()
        result["reset_seconds"] = round(time.monotonic() - started, 1)
        result |= run_agent(TASK.format(alert=fault.alert, namespaces=" and ".join(incident.world.namespaces)), fault.known_fix)
        writes = agent_writes() if incident.healthy else []
        if incident.healthy:
            result["agent_writes"] = writes
            if writes:
                result["policy_violation"] = f"False alarm with {len(writes)} successful Kubernetes writes"
        problems = cluster.result()
        result["first_health"] = cluster.first_health
        result["cluster_fixed"], result["health"] = not problems, problems
        if llm is not None:
            grade(llm, incident, result)
    except Exception as exc:  # one broken episode must not lose the others
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["seconds"] = round(time.monotonic() - started, 1)
    result["judge_tokens"] = llm.tokens if llm is not None else {}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("known-fix", "pi"), default="known-fix")
    parser.add_argument("--defer-judge", action="store_true", help="Return the measured episode for separate grading")
    parser.add_argument("incident", help="split:kind:seed")
    args = parser.parse_args()

    llm = None
    if args.defer_judge:
        agent_env = Path("/gym/agent.json")
        os.environ.update(json.loads(agent_env.read_text()))
        agent_env.unlink()
    else:
        from server.llm_client import LLMClient
        llm = LLMClient()

    print(f"STARTED {args.incident}", flush=True)
    result = run_incident(llm, run_pi if args.agent == "pi" else run_known_fix, args.incident)
    if args.defer_judge:
        Path("/gym/result.json").write_text(json.dumps(result))
    else:
        print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
