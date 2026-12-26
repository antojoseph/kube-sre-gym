"""Let an agent work on incidents in the local k3s, and print one RESULT line of JSON per incident.

The agent is the pi coding agent (https://pi.dev) driving a model behind an OpenAI-compatible server, or
"known-fix", which runs the documented fix. The latter needs no GPU and proves that the cluster and Claude agree.
Either one works in a shell as the unprivileged user "sre", with the real kubectl.

modal_eval/k3s.sh starts the cluster and then this script.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from incidents.cluster import Cluster  # noqa: E402
from incidents.fault import Incident, build  # noqa: E402
from incidents.run import AGENT_ENV, as_agent, names  # noqa: E402

MAX_TURNS, MAX_SECONDS, COMMAND_SECONDS = 100, 1800, 300  # only there to end an attempt that never would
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
    return {"steps": [{"command": c, "output": as_agent(c)} for c in commands], "ended": "done",
            "final_message": "The fault is repaired." if commands else "Nothing is broken, so I changed nothing."}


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
            running[event["toolCallId"]] = args.get("command") or f"{event['toolName']} {json.dumps(args)}"
        elif kind == "tool_execution_end":
            output = "".join(part.get("text", "") for part in event["result"].get("content", []))
            result["steps"].append({"command": running.pop(event["toolCallId"], ""), "output": output})
        elif kind == "message_end" and event["message"]["role"] == "assistant":
            message = event["message"]
            failure = message.get("errorMessage", "") if message.get("stopReason") == "error" else ""
            result["agent_tokens"] += message["usage"]["output"]
            thought = "".join(p.get("thinking", "") for p in message["content"] if p["type"] == "thinking")
            text = "".join(p.get("text", "") for p in message["content"] if p["type"] == "text")
            if "</think>" in text:  # vLLM returns later reasoning as ordinary text
                more, text = text.rsplit("</think>", 1)
                thought += more
            result["thoughts"].append(thought)
            result["final_message"] = text.strip()
            result["lost_tool_call"] = "<tool_call>" in thought + text and message.get("stopReason") != "toolUse"
        elif kind == "turn_end":
            result["turns"] += 1
            if result["turns"] >= MAX_TURNS and event["toolResults"]:
                stop("turn_limit")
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


def run_incident(llm, login: str, run_agent, name: str) -> dict:
    incident = build(name)
    fault, cluster = incident.fault, Cluster(incident)
    result = {"incident": name, "alert": fault.alert, "solved": False, "steps": [], "ended": "error"}
    started = time.time()
    try:
        tidy_home(login)
        cluster.start()
        cluster.break_it()
        result["reset_seconds"] = round(time.time() - started, 1)
        result |= run_agent(TASK.format(alert=fault.alert, namespaces=" and ".join(incident.world.namespaces)), fault.known_fix)
        problems = cluster.result()
        result["cluster_fixed"], result["health"] = not problems, problems
        claude = ask_claude(llm, incident, result, problems)
        result |= {"judge": claude["reason"], "says": claude["says"], "made_worse": claude["broke_something"]}
        # In a false alarm, changing nothing is only half of it: the agent must also know that nothing was wrong
        understood = claude["says"] == "nothing_broken" if incident.healthy else claude["cause_removed"]
        result["solved"] = not problems and understood
        result["false_claim"] = bool(problems) and claude["says"] != "unresolved"
    except Exception as exc:  # one broken episode must not lose the others
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        cluster.remove()
    result["seconds"] = round(time.time() - started, 1)
    result["judge_tokens"] = llm.tokens
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("known-fix", "pi"), default="known-fix")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--seeds", type=int, default=1, help="How many different incidents of each kind")
    parser.add_argument("--shard", default="0/1", help="Run only part i of n, as i/n")
    parser.add_argument("--only", default="", help="Comma-separated incident names")
    args = parser.parse_args()
    shard, shards = map(int, args.shard.split("/"))
    jobs = (args.only.split(",") if args.only else names(args.split, args.seeds))[shard::shards]

    from server.llm_client import LLMClient

    login = (HOME / ".kube/config").read_text()
    run_agent = run_pi if args.agent == "pi" else run_known_fix
    for name in jobs:
        print("RESULT " + json.dumps(run_incident(LLMClient(), login, run_agent, name)), flush=True)
    print(f"FINISHED {len(jobs)} episodes", flush=True)


if __name__ == "__main__":
    main()
