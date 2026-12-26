"""Measure how often the pi coding agent, driving a given model, fixes the gym's incidents. Runs on Modal.

  modal run modal_eval/app.py --stage check   # CPU only: apply the known fix to every incident; Claude must agree
  modal run modal_eval/app.py --stage run     # one GPU serves the model, pi uses it, and Claude judges each repair

Add "--suite generated" for the randomised incidents in incidents/, with --split train|test and --seeds N of each kind.

Each VM sandbox runs one k3s cluster, which needs a real Linux kernel, and one incident at a time. The model runs
in a GPU sandbox reached with a Modal connect token, so nothing is open to the public. Everything stops when the run ends.
It needs a Modal secret called "anthropic-secret" that holds ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import json
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
GPU, AGENT_PORT = "L40S", 8001
# USD per hour from modal.com/pricing, December 2026
GPU_PRICE, CORE_PRICE, GIB_PRICE = 1.99, 0.142, 0.024
# USD per million input and output tokens
JUDGE_PRICES = {"claude-opus-5-6": (4, 20), "claude-sonnet-5-6": (2, 10), "claude-haiku-5-5": (0.10, 0.50)}
VM_MINUTES, GPU_MINUTES = 90, 105  # hard stops, so a hang cannot keep billing

app = modal.App("kube-sre-eval")
weights = modal.Volume.from_name("kube-sre-eval-weights", create_if_missing=True)

vm_image = (
    modal.Image.debian_slim(python_version="3.12")
    # Not into /tmp: that would reset its permissions, and apt then cannot refresh its package lists
    .add_local_file(REPO / "modal_eval/install.sh", "/opt/install.sh", copy=True)
    .run_commands("bash /opt/install.sh")
    .workdir("/gym")
    .add_local_dir(
        REPO, "/gym",
        ignore=[".git", ".venv", "**/__pycache__", "outputs", "results", "assets", "docs", "**/*.jsonl", "**/*.csv",
                ".env*", "secrets.json", "test_connection.py", "uv.lock",
                "sample_app/base/hackathon"],  # healthy apps with the same names, which no incident touches
        copy=True,
    )
)
gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl")
    # The version train.py uses, with its dependencies as they were when it came out
    .uv_pip_install("vllm==0.11.2", extra_options="--exclude-newer 2025-11-27")
    .env({"HF_HOME": "/weights", "HF_XET_HIGH_PERFORMANCE": "1"})
)


@app.function(image=gpu_image, volumes={"/weights": weights}, timeout=3600)
def download(model: str) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(model, ignore_patterns=["*.pth", "original/*"])
    weights.commit()


def start_model(model: str) -> modal.Sandbox:
    return modal.Sandbox.create(
        "vllm", "serve", model, "--port", str(AGENT_PORT), "--max-model-len", "40960",
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--reasoning-parser", "qwen3",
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


def run_vm(arguments: list[str], shard: str, secrets: list[modal.Secret], save) -> None:
    """Run one cluster and pass each finished episode to save() as it arrives."""
    sandbox = modal.Sandbox.create(
        "bash", "modal_eval/k3s.sh", "python", "modal_eval/episodes.py", *arguments, "--shard", shard,
        app=app, image=vm_image, runtime="vm", cpu=(1, 4), memory=(2048, 8192), timeout=VM_MINUTES * 60,
        secrets=secrets,
    )
    finished = False
    try:
        for line in sandbox.stdout:
            if line.startswith("RESULT "):
                save(json.loads(line[len("RESULT "):]))
            else:
                finished = finished or line.startswith("FINISHED")
                print(f"[vm {shard}] {line.rstrip()}")
        if not finished:
            print(f"[vm {shard}] stopped early: {sandbox.stderr.read()[-3000:]}")
    finally:
        sandbox.terminate()


def summarise(results: list[dict]) -> str:
    def rate(rows: list[dict], key: str) -> str:
        hits = sum(bool(r[key]) for r in rows)
        return f"{hits}/{len(rows)} ({hits / len(rows):.0%})"

    broken = [r for r in results if r.get("error")]
    valid = [r for r in results if not r.get("error")]
    lines = [f"{len(results)} episodes, {len(broken)} broken (not counted below)"]
    lines += [f"  broken: {r['incident']}: {r['error'][:200]}" for r in broken[:10]]
    if valid:
        lines += ["", f"Solved {rate(valid, 'solved')}, cluster really fixed {rate(valid, 'cluster_fixed')}",
                  "How they ended: " + ", ".join(f"{n} {why}" for why, n in Counter(r["ended"] for r in valid).items()), ""]
    by_incident = defaultdict(list)
    for row in valid:
        name = row["incident"]
        by_incident[name.rpartition(":")[0] if name.startswith(("train:", "test:")) else name].append(row)  # drop the seed
    for name, group in sorted(by_incident.items()):
        steps = sum(len(r["steps"]) for r in group) / len(group)
        lines.append(f"  {name:45} solved {rate(group, 'solved'):14} commands {steps:4.1f}")
    fixed = [r for r in valid if r["cluster_fixed"]]
    refused = [r for r in fixed if not r["solved"]]
    failures = sum(r["judge"].startswith("Verification error") for r in refused)
    lines += ["", f"Judge: rejected {len(refused)} of {len(fixed)} repairs the cluster shows as fixed, "
              f"{failures} of them because the call to Claude failed"]
    lines += [f"  {r['incident']}: {r['judge'][:200]}" for r in refused[:10]]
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
    agent_model: str = "Qwen/Qwen3-8B",
    judge_model: str = "claude-opus-5-6",
    attempts: int = 3,
    vms: int = 12,
    only: str = "",
    suite: str = "classic",
    split: str = "test",
    seeds: int = 1,
):
    if stage not in ("check", "run") or suite not in ("classic", "generated") or split not in ("train", "test"):
        raise SystemExit("--stage must be check or run, --suite classic or generated, --split train or test")
    if judge_model not in JUDGE_PRICES:
        raise SystemExit(f"--judge-model must be one of {', '.join(JUDGE_PRICES)}")
    folder = REPO / "results"
    folder.mkdir(exist_ok=True)
    path = folder / f"{stage}-{suite}-{datetime.now():%Y%m%d-%H%M%S}.jsonl"

    results = []

    def save(result: dict) -> None:
        results.append(result)
        with path.open("a") as file:
            file.write(json.dumps(result) + "\n")
        outcome = "solved" if result["solved"] else "broken" if result.get("error") else "not solved"
        print(f"{result['incident']}: {outcome} after {len(result['steps'])} commands, {result['seconds']:.0f}s")

    claude = modal.Secret.from_name("anthropic-secret", required_keys=["ANTHROPIC_API_KEY"])
    claude.hydrate()  # fail now if it is missing, before anything is billed
    environment = {"LLM_BACKEND": "anthropic", "LLM_MODEL": judge_model,
                   "SAMPLE_APPS": "yes" if suite == "classic" else "no"}
    arguments, server = ["--suite", suite, "--split", split, "--seeds", str(seeds)], None
    if only:
        arguments += ["--only", only]
    if stage == "check":
        vms = min(vms, 4)
    else:
        arguments += ["--agent", "pi", "--attempts", str(attempts)]
        download.remote(agent_model)  # on a cheap CPU machine, before the GPU starts billing
    started = time.time()
    try:
        if stage == "run":
            server = start_model(agent_model)
            try:
                server.wait_until_ready(timeout=20 * 60)
            except Exception:
                server.terminate()
                print(server.stderr.read()[-3000:])
                raise
            print(f"Model ready after {time.time() - started:.0f}s")
            agent_url, agent_token = connection(server, AGENT_PORT)
            environment |= {"AGENT_MODEL": agent_model, "AGENT_BASE_URL": agent_url, "AGENT_API_KEY": agent_token}
        secrets = [modal.Secret.from_dict(environment), claude]
        with ThreadPoolExecutor(vms) as pool:
            futures = [pool.submit(run_vm, arguments, f"{i}/{vms}", secrets, save) for i in range(vms)]
        for future in futures:
            if error := future.exception():
                print(f"A cluster failed: {error!r}")
    finally:
        if server:
            server.terminate()
    hours = (time.time() - started) / 3600
    most = hours * vms * (4 * CORE_PRICE + 8 * GIB_PRICE) + (GPU_PRICE * hours if server else 0)
    print("\n" + (summarise(results) if results else "No episode finished"))
    print(f"\nTook {hours * 60:.0f} min, at most ${most:.2f} on Modal (its dashboard has the exact cost)")
    used = {k: sum(r["judge_tokens"].get(k, 0) for r in results) for k in ("input", "output")}
    cost = (used["input"] * JUDGE_PRICES[judge_model][0] + used["output"] * JUDGE_PRICES[judge_model][1]) / 1e6
    print(f"Claude judge: ${cost:.2f} for {used['input']:,} input and {used['output']:,} output tokens")
    print(f"Transcripts: {path}")
