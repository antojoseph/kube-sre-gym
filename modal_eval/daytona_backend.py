"""Daytona Linux VM lifecycle for the k3s evaluator. Only the launcher holds the Daytona key."""
from __future__ import annotations

import io
import json
import os
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD_FILES = ("install.sh", "Daytona.Dockerfile")
EVALUATOR_FILES = ("agent_access.yaml", "agent_kubectl.py", "audit.py", "episodes.py", "k3s.sh", "tinker_serving.py")
AGENT_KEYS = ("AGENT_PROVIDER", "AGENT_MODEL", "AGENT_BASE_URL", "AGENT_API_KEY")


def client():
    key = os.getenv("DAYTONA_API_KEY") or os.getenv("DYTONA_API_KEY")
    if not key:
        raise SystemExit("Set DAYTONA_API_KEY or DYTONA_API_KEY in the launcher shell")
    try:
        from daytona import Daytona, DaytonaConfig
        from daytona.v2 import Resources  # noqa: F401
    except ImportError as exc:
        raise SystemExit("Install 'daytona>=2.20,<3' alongside modal") from exc
    return Daytona(DaytonaConfig(api_key=key)).v2


def prepare_image(api, image_id: str = "") -> str:
    """Build a reusable base once per invocation, without uploading the working tree."""
    if not image_id:
        with tempfile.TemporaryDirectory() as tmp:
            for filename in BUILD_FILES:
                (Path(tmp) / filename).write_bytes((ROOT / "modal_eval" / filename).read_bytes())
            image = api.images.build_from_context(tmp, dockerfile="Daytona.Dockerfile", idle_expiry_seconds=86400)
            image_id = image.id
            print(f"Building Daytona image {image_id}", flush=True)
    image = api.images.get(image_id, wait="ready", timeout=1800)
    if image.status != "ready":
        raise RuntimeError(f"Daytona image {image.id} is {image.status}: {image.error}")
    print(f"Daytona image ready. Reuse with --daytona-image {image.id}", flush=True)
    return image.id


def code_archive() -> bytes:
    """Copy only the incident generator and the evaluator, without transcripts or credentials."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        paths = [ROOT / "modal_eval" / f for f in EVALUATOR_FILES]
        paths += list((ROOT / "incidents").glob("*.py")) + list((ROOT / "incidents/faults").glob("*.py"))
        for path in paths:
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a regular evaluator file: {path}")
            tar.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
    return buf.getvalue()


def run_vm(api, image_id: str, incident: str, agent: str, environment: dict, age: int, minutes: int) -> dict:
    from daytona.v2 import Resources

    # Match the Modal envelope of four vCPUs and 8 GiB. Enforce deletion even if the launcher dies.
    box = api.create(image_id, user="root", persistent=False, wait_seconds=180,
                     resources=Resources(cpu=1, cpu_max=2, memory_mib=2048, memory_max_mib=8192, disk_mib=10240),
                     lifecycle_policy={"timeout_seconds": minutes * 60, "on_timeout": "delete"})
    try:
        print(f"[{incident}] Daytona VM {box.id}", flush=True)
        box.fs.write_bytes("/gym/episode.tar.gz", code_archive())
        credentials = {k: environment[k] for k in AGENT_KEYS if k in environment}
        box.fs.write_bytes("/gym/agent.json", json.dumps(credentials).encode())
        # Start k3s before reading the inference key. Neither the key nor the incident is shell syntax.
        # The directory is private. k3s itself needs 022 so non-root pods can traverse their rootfs.
        command = ('umask 022 && tar xzf episode.tar.gz && exec bash modal_eval/k3s.sh '
                   'python -u modal_eval/episodes.py --defer-judge --agent "$1" "$2"')
        proc = box.process.start(argv=["bash", "-c", command, "episode", agent, incident],
                                 cwd="/gym", env={"CLUSTER_AGE_DAYS": str(age), "SRE_SANDBOX": "daytona"},
                                 execution_timeout=minutes * 60)
        pending = {}
        for event in proc.stream_logs():
            if event.type == "warning":
                print(f"[{incident}] {event.message}", flush=True)
            if event.type != "log":
                continue
            frame = event.frame
            lines = (pending.get(frame.channel, "") + frame.data).split("\n")
            pending[frame.channel] = lines.pop()
            for line in lines:
                print(f"[{incident}] {line}", flush=True)
        for text in pending.values():
            if text:
                print(f"[{incident}] {text}", flush=True)
        status = proc.wait(timeout=30)
        if status.exit_code != 0:
            raise RuntimeError(f"{incident} stopped early ({status.reason}, exit {status.exit_code})")
        result = json.loads(box.fs.read_bytes("/gym/result.json"))
        if result["incident"] != incident:
            raise ValueError("Daytona returned the wrong incident")
        return result
    finally:
        box.delete(timeout=120)
