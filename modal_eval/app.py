"""Measure how often the pi coding agent, driving a given model, repairs the incidents in incidents/. Runs on Modal or Daytona Linux VMs.

  modal run modal_eval/app.py --stage check --sandbox daytona --only test:scale_zero:0
  modal run modal_eval/app.py --stage check   # CPU only: apply the known fix to every incident; Claude must agree
  modal run modal_eval/app.py --stage run     # Qwen on a Modal GPU, with Claude judging each attempt
  modal run modal_eval/app.py --stage run --provider tinker --seeds 1  # hosted Inkling 2 Small, TM in the local shell

--split train|test and --seeds N choose the incidents: N different ones of each kind.

Each incident gets a VM sandbox of its own, because k3s needs a real Linux kernel and a clock that can be changed: the
cluster is built days in the past, so that its own start does not look like part of the fault.
The agent uses a private GPU sandbox or Tinker Serving. Everything stops when the run ends.
It needs a Modal secret called "anthropic-secret" that holds ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
GPU, AGENT_PORT = "L40S", 8001
# USD per hour from modal.com/pricing, December 2026
GPU_PRICE, CORE_PRICE, GIB_PRICE = 1.99, 0.142, 0.024
# USD per million input and output tokens
JUDGE_PRICES = {"claude-opus-5-6": (4, 20), "claude-sonnet-5-6": (2, 10), "claude-haiku-5-5": (0.10, 0.50)}
VM_MINUTES, GPU_MINUTES = 90, 375  # hard stops, so a hang cannot keep billing

app = modal.App("kube-sre-eval")
weights = modal.Volume.from_name("kube-sre-eval-weights", create_if_missing=True)

vm_image = (
    modal.Image.debian_slim(python_version="3.12")
    # Not into /tmp: that would reset its permissions, and apt then cannot refresh its package lists
    .add_local_file(REPO / "modal_eval/install.sh", "/opt/install.sh", copy=True)
    .run_commands("bash /opt/install.sh && rm /opt/install.sh")
    .pip_install("httpx==0.29.0")  # streaming client in tinker_serving.py
    # Pin the diagnostic image used by short-lived probe pods, including its multi-arch manifest.
    .run_commands(
        "skopeo copy -q docker://docker.io/curlimages/curl@sha256:08e466006f0860e54fc299378de998935333e0e130a15f6f98482e9f8dab3058 "
        "docker-archive:/var/lib/rancher/k3s/agent/images/curl.tar:docker.io/curlimages/curl:8.5.0"
    )
    .workdir("/gym")
    .add_local_dir(
        REPO, "/gym",
        ignore=[".git", ".venv", "**/__pycache__", "outputs", "results", "assets", "docs", "**/*.jsonl", "**/*.csv",
                ".env*", "secrets.json", "test_connection.py", "uv.lock"],
        copy=True,
    )
)
gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl")
    # With its dependencies as they were when it came out. train.py still uses 0.11.2, which cannot run Qwen3.5
    .uv_pip_install("vllm==0.35.0", extra_options="--exclude-newer 2026-12-09")
    .env({"HF_HOME": "/weights", "HF_XET_HIGH_PERFORMANCE": "1"})
)


@app.function(image=gpu_image, volumes={"/weights": weights}, timeout=3600)
def download(model: str) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(model, ignore_patterns=["*.pth", "original/*"])
    weights.commit()


# Keep the Anthropic credential on Modal. Daytona returns only the measured episode.
judge_secret = modal.Secret.from_name("anthropic-secret", required_keys=["ANTHROPIC_API_KEY"])
judge_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("anthropic")
    .add_local_file(REPO / "server/llm_client.py", "/root/llm_client.py")
    .add_local_dir(REPO / "incidents", "/root/incidents", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "modal_eval", "/root/modal_eval", ignore=["**/__pycache__"])
)


@app.function(image=judge_image, secrets=[judge_secret], timeout=900)
def grade_daytona(result: dict, model: str) -> dict:
    from incidents.fault import build
    from llm_client import LLMClient
    from modal_eval.episodes import grade

    os.environ.update(LLM_BACKEND="anthropic", LLM_MODEL=model)
    grade(LLMClient(), build(result["incident"]), result)
    return result


def start_model(model: str) -> modal.Sandbox:
    return modal.Sandbox.create(
        "vllm", "serve", model, "--port", str(AGENT_PORT), "--max-model-len", "262144", "--language-model-only",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
        # Qwen's advice for general tasks. The model comes without defaults, and with Qwen's settings for precise
        # coding, which have no presence penalty, one attempt in four never stopped repeating itself
        "--override-generation-config", '{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}',
        app=app, image=gpu_image, gpu=GPU, volumes={"/weights": weights}, timeout=GPU_MINUTES * 60,
        readiness_probe=modal.Probe.with_exec("curl", "-sf", f"localhost:{AGENT_PORT}/health", interval_ms=2000),
    )


def connection(sandbox: modal.Sandbox, port: int) -> tuple[str, str]:
    """An address and token for the model server. The token travels as an ordinary API key."""
    credentials = sandbox.create_connect_token(port=port)
    request = urllib.request.Request(
        f"{credentials.url.rstrip('/')}/v1/models", headers={"Authorization": f"Bearer {credentials.token}"}
    )
    urllib.request.urlopen(request, timeout=60).read()  # fail here rather than in every episode
    return f"{credentials.url.rstrip('/')}/v1", credentials.token


class ModelServer:
    """Serves the model on a GPU. Modal may take a GPU machine back at any time, so a lost server is replaced."""

    def __init__(self, model: str):
        self.model, self.sandbox, self.lock = model, None, threading.Lock()

    def environment(self) -> dict:
        """What an attempt needs to reach the model. Starts a server if there is none that answers."""
        with self.lock:
            if not self._answers():
                self.stop()
                started = time.time()
                sandbox = self.sandbox = start_model(self.model)
                try:
                    sandbox.wait_until_ready(timeout=20 * 60)
                except Exception:
                    self.stop()
                    print(sandbox.stderr.read()[-3000:])
                    raise
                print(f"Model ready after {time.time() - started:.0f}s")
                self.address = connection(self.sandbox, AGENT_PORT)
            return {"AGENT_MODEL": self.model, "AGENT_BASE_URL": self.address[0], "AGENT_API_KEY": self.address[1]}

    def _answers(self) -> bool:
        for _ in range(3 if self.sandbox else 0):
            try:
                connection(self.sandbox, AGENT_PORT)
                return True
            except Exception:  # whatever it is, a server that cannot be reached three times is of no use
                time.sleep(5)
        return False

    def stop(self) -> None:
        if self.sandbox:
            self.sandbox.terminate()
            self.sandbox = None


def tinker_environment(model: str) -> dict:
    from modal_eval.tinker_serving import INKLING

    key = os.environ.get("TM") or os.environ.get("TINKER_API_KEY")
    if not key:
        raise SystemExit("Set TM or TINKER_API_KEY in the shell running Modal")
    return {"AGENT_PROVIDER": "tinker", "AGENT_MODEL": model or INKLING, "AGENT_API_KEY": key}


def run_incident(incident: str, server: ModelServer | None, environment: dict, judge_key: modal.Secret, save,
                 daytona_vm=None) -> None:
    """Run one incident, and start over if the model server was lost on the way."""
    for _ in range(5):
        model = server.environment() if server else {}
        params = environment | model
        agent = "pi" if "AGENT_MODEL" in params else "known-fix"
        if daytona_vm is None:
            result = run_vm(incident, agent, [modal.Secret.from_dict(params), judge_key])
        else:
            result = daytona_vm(incident, agent, params)
            if not result.get("error"):
                started = time.monotonic()
                try:
                    result = grade_daytona.remote(result, params["LLM_MODEL"])
                except Exception as exc:
                    result["error"] = f"Grading failed: {exc}"
                result["seconds"] = round(result["seconds"] + time.monotonic() - started, 1)
        if agent == "pi":
            result.update(agent_model=params["AGENT_MODEL"], provider=params.get("AGENT_PROVIDER", "vllm"))
        if not server or not result.get("error") or server.environment() == model:
            break
        print(f"[{incident}] starting over, because the model server was lost")
    save(result)


def run_vm(incident: str, agent: str, secrets: list[modal.Secret]) -> dict:
    """Run one incident on a cluster of its own."""
    age = {"CLUSTER_AGE_DAYS": str(random.Random(incident).randint(3, 40))}
    sandbox = modal.Sandbox.create(
        "bash", "modal_eval/k3s.sh", "python", "modal_eval/episodes.py", "--agent", agent, incident,
        app=app, image=vm_image, runtime="vm", cpu=(1, 4), memory=(2048, 8192), timeout=VM_MINUTES * 60,
        secrets=[*secrets, modal.Secret.from_dict(age)],
    )
    try:
        for line in sandbox.stdout:
            if line.startswith("RESULT "):
                return json.loads(line[len("RESULT "):])
            print(f"[{incident}] {line.rstrip()}")
        raise RuntimeError(f"{incident} stopped early: {sandbox.stderr.read()[-3000:]}")
    finally:
        sandbox.terminate()


def summarise(results: list[dict]) -> str:
    def rate(rows: list[dict], key: str) -> str:
        hits = sum(bool(r.get(key)) for r in rows)
        return f"{hits}/{len(rows)} ({hits / len(rows):.0%})"

    broken = [r for r in results if r.get("error")]
    valid = [r for r in results if not r.get("error")]
    lines = [f"{len(results)} episodes, {len(broken)} broken (not counted below)"]
    lines += [f"  broken: {r['incident']}: {r['error']}" for r in broken]
    if valid:
        lines += ["", f"Solved {rate(valid, 'solved')}, cluster really fixed {rate(valid, 'cluster_fixed')}",
                  "How they ended: " + ", ".join(f"{n} {why}" for why, n in Counter(r["ended"] for r in valid).items()), ""]
    by_kind = defaultdict(list)
    for row in valid:
        by_kind[row["incident"].rpartition(":")[0]].append(row)  # without the seed
    for name, group in sorted(by_kind.items()):
        steps = sum(len(r["steps"]) for r in group) / len(group)
        lines.append(f"  {name:45} solved {rate(group, 'solved'):14} commands {steps:4.1f}")
    fixed = [r for r in valid if r["cluster_fixed"]]
    refused = [r for r in fixed if not r["solved"]]
    lines += ["", f"Grading rejected {len(refused)} of {len(fixed)} attempts that left the cluster healthy"]
    lines += [f"  {r['incident']}: {r.get('policy_violation') or r['judge']}" for r in refused]
    for title, key in (("Broke something that worked", "made_worse"), ("Said it was over while it was not", "false_claim")):
        if hits := [r["incident"] for r in valid if r[key]]:
            lines += ["", f"{title}: {len(hits)}: {', '.join(hits)}"]
    lost = sum(r.get("lost_tool_call", False) for r in valid)
    if lost:
        lines.append(f"WARNING: {lost} episodes ended on a tool call that the model server returned as plain text")
    limited = sum("toomanyrequests" in s["output"] for r in valid for s in r["steps"])
    if limited:
        lines.append(f"WARNING: Docker Hub rate limits showed up in {limited} outputs, which can mislead the agent")
    return "\n".join(lines)


@app.local_entrypoint()
def main(
    stage: str = "check",
    provider: str = "vllm",
    agent_model: str = "",
    judge_model: str = "claude-opus-5-6",
    vms: int = 12,
    only: str = "",
    split: str = "test",
    seeds: int = 3,
    sandbox: str = "modal",
    daytona_image: str = "",
):
    if sandbox not in ("modal", "daytona"):
        raise SystemExit("--sandbox must be modal or daytona")
    if daytona_image and sandbox != "daytona":
        raise SystemExit("--daytona-image requires --sandbox daytona")
    if vms < 1 or seeds < 1:
        raise SystemExit("--vms and --seeds must be positive")
    if stage not in ("check", "run") or split not in ("train", "test"):
        raise SystemExit("--stage must be check or run, --split train or test")
    if provider not in ("vllm", "tinker"):
        raise SystemExit("--provider must be vllm or tinker")
    if judge_model not in JUDGE_PRICES:
        raise SystemExit(f"--judge-model must be one of {', '.join(JUDGE_PRICES)}")
    sys.path.insert(0, str(REPO))
    from incidents.run import names

    folder = REPO / "results"
    folder.mkdir(exist_ok=True)
    path = folder / f"{stage}-{split}-{datetime.now():%Y%m%d-%H%M%S}.jsonl"

    results = []

    def save(result: dict) -> None:
        result["sandbox"] = sandbox
        if sandbox == "daytona":
            result["daytona_image"] = image_id
        results.append(result)
        with path.open("a") as file:
            file.write(json.dumps(result) + "\n")
        outcome = "solved" if result["solved"] else "broken" if result.get("error") else "not solved"
        print(f"{result['incident']}: {outcome} after {len(result['steps'])} commands, {result['seconds']:.0f}s")

    claude = judge_secret
    claude.hydrate()  # fail now if it is missing, before anything is billed
    environment = {"LLM_BACKEND": "anthropic", "LLM_MODEL": judge_model}
    incidents = only.split(",") if only else names(split, seeds)
    server = None
    if stage == "run" and provider == "tinker":
        environment.update(tinker_environment(agent_model))
        print(f"Tinker Serving: {environment['AGENT_MODEL']}, {len(incidents)} incidents")
    with ExitStack() as resources:
        daytona_vm = None
        if sandbox == "daytona":
            from modal_eval import daytona_backend

            api = daytona_backend.client()
            resources.callback(api.close)
            image_id = daytona_backend.prepare_image(api, daytona_image)

            def daytona_vm(incident, agent, params):
                age = random.Random(incident).randint(3, 40)
                return daytona_backend.run_vm(api, image_id, incident, agent, params, age, VM_MINUTES)

        if stage == "run" and provider == "vllm":
            agent_model = agent_model or "Qwen/Qwen3.5-9B"
            server = ModelServer(agent_model)
            resources.callback(server.stop)
            download.remote(agent_model)  # on a cheap CPU machine, before the GPU starts billing
        started = time.time()
        if server:
            server.environment()  # fail now if it does not start
        with ThreadPoolExecutor(vms) as pool:
            futures = [pool.submit(run_incident, i, server, environment, claude, save, daytona_vm) for i in incidents]
        for incident, future in zip(incidents, futures):
            if error := future.exception():
                print(f"A cluster failed: {incident}: {error!r}")
    hours = (time.time() - started) / 3600
    most = hours * vms * (4 * CORE_PRICE + 8 * GIB_PRICE) + (GPU_PRICE * hours if server else 0)
    print("\n" + (summarise(results) if results else "No episode finished"))
    if sandbox == "daytona":
        print(f"\nTook {hours * 60:.1f} min. See Daytona for VM charges and Modal for judge and GPU compute.")
    else:
        print(f"\nTook {hours * 60:.0f} min, at most ${most:.2f} on Modal (its dashboard has the exact cost)")
    used = {k: sum(r["judge_tokens"].get(k, 0) for r in results) for k in ("input", "output")}
    cost = (used["input"] * JUDGE_PRICES[judge_model][0] + used["output"] * JUDGE_PRICES[judge_model][1]) / 1e6
    print(f"Claude judge: ${cost:.2f} for {used['input']:,} input and {used['output']:,} output tokens")
    if environment.get("AGENT_PROVIDER") == "tinker":
        from modal_eval.tinker_serving import INKLING
        tokens = {k: sum(r.get("agent_usage", {}).get(k, 0) for r in results) for k in ("input", "cacheRead", "output")}
        print(f"Tinker tokens: {tokens}")
        if environment["AGENT_MODEL"] == INKLING:
            estimate = (tokens["input"] * .30 + tokens["cacheRead"] * .03 + tokens["output"]) / 1e6
            print(f"Estimated Inkling 2 Small inference from recorded usage: ${estimate:.4f}")
    if results:
        print(f"Transcripts: {path}")
    if len(results) != len(incidents) or any(r.get("error") for r in results):
        raise SystemExit("Incomplete evaluation. See the incident errors above.")
