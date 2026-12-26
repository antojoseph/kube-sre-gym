"""
Shared constants for the Kube SRE Gym environment.

Central place for topology, failure descriptions, namespace lists, and defaults.
Imported by k8s_backend, scenario_generator, adversarial_designer, and environment.

Parallelism: set WORKER_ID=0..N env var before starting each server process.
Each worker operates on its own namespace set (payments-0, frontend-0, auth-0, etc.)
to allow multiple independent episodes in parallel. WORKER_ID=0 (default) uses
unsuffixed namespaces for backwards compatibility.
"""

import os

# ---- Worker-based namespace isolation ----
WORKER_ID = int(os.environ.get("WORKER_ID", "0"))
_NS_SUFFIX = f"-{WORKER_ID}" if WORKER_ID > 0 else ""

def _ns(name: str) -> str:
    """Apply worker suffix to a namespace name."""
    return f"{name}{_NS_SUFFIX}"

# ---- Cluster topology: namespace -> deployments ----
# Must match sample_app/base/ manifests
TOPOLOGY = {
    _ns("payments"): ["payment-gateway", "payment-worker", "payment-api"],
    _ns("frontend"): ["web-app", "frontend-cache"],
    _ns("auth"): ["auth-service"],
}

APP_NAMESPACES = [_ns("payments"), _ns("frontend"), _ns("auth"), _ns("hackathon")]

DEFAULT_NAMESPACE = "default"
MAX_STEPS = 15

# ---- Injectable failure types (descriptions for LLM prompts) ----
INJECTABLE_FAILURES = {
    # Tier 1: obvious symptoms, single step fix
    "oom_kill": "Memory limit far below what the app needs: OOMKilled (exit code 137)",
    "crashloop": "Release with a broken start command: CrashLoopBackOff, the reason is in the logs",
    "image_pull": "Image tag that does not exist: ErrImagePull/ImagePullBackOff",
    # Tier 2: requires reading events/describe output
    "bad_config": "DATABASE_URL points at a host that does not exist: payment-worker CrashLoopBackOff",
    "scale_zero": "Deployment scaled to 0 replicas: no pods running",
    "readiness_probe": "Readiness probe on a path the app does not serve: new pods Running but 0/1 Ready",
    "liveness_kill": "Liveness probe on the wrong port: kubelet keeps killing healthy pods, app logs look clean",
    "pending_resources": "CPU request of 500 cores instead of 500m: pods Pending (Insufficient cpu)",
    # Tier 3: requires understanding K8s mechanics
    "resource_quota": "ResourceQuota below current usage, so a deleted pod cannot be recreated (exceeded quota)",
    "stuck_rollout": "Bad image on a rolling update: old pods keep serving, the new pod never starts",
    "node_taint": "Node tainted for maintenance after its pods were removed: replacements stay Pending",
}

# ---- Injected values ----
# Each one was checked on k3s to really cause its fault. The environment also looks for them in the
# live deployment, so a pod that is briefly up between crashes is not mistaken for a repair.
# nginx starts a worker per CPU, so on a 4-CPU machine it still fits in 5Mi; below 4Mi no container starts at all.
OOM_MEMORY = "4Mi"
BAD_TAG_SUFFIX = "-rc1"
BAD_CPU = "500"
BAD_DATABASE_HOST = "payments-db"
BAD_READINESS_PATH = "/healthz"
BAD_LIVENESS_PORT = 9999
BAD_COMMANDS = {
    "python": ["python", "-m", "payment_api.server"],
    "nginx": ["nginx", "-c", "/etc/nginx/nginx-prod.conf", "-g", "daemon off;"],
}
QUOTA_NAME = "compute-quota"

# ---- Healthy steady-state for each deployment ----
# Used by reset() to restore deployments, by injectors for container name lookup,
# and by adversarial_designer for context.
# Fields:
#   container_name  — first container's name (for set image/resources commands)
#   image           — correct image tag
#   env             — correct env vars
#   memory_limit    — correct memory limit
#   replicas        — correct replica count
#   liveness_probe  — normalized probe config if deployment has one, else None
#   readiness_probe — normalized probe config if deployment has one, else None
#   requests        — {cpu, memory} correct resource requests
HEALTHY_STATE = {
    # NOTE: Must match sample_app/base/ manifests exactly.
    # payment-db and auth-db are StatefulSets: reset() only creates them if missing.
    # readiness_probe: {path, port} if deployment has one, else None
    # strategy: deployment strategy (defaults to RollingUpdate if absent)
    _ns("payments"): {
        "payment-gateway": {
            "container_name": "payment-gateway", "image": "nginx:1.25",
            "env": {}, "memory_limit": "256Mi", "replicas": 2,
            "liveness_probe": {"path": "/", "port": 80},
            "readiness_probe": {"path": "/", "port": 80},
            "requests": {"cpu": "50m", "memory": "64Mi"},
        },
        "payment-worker": {
            "container_name": "payment-worker", "image": "busybox:1.36",
            "env": {
                "DATABASE_URL": (
                    f"postgres://payments_user:payments_pass@payment-db.{_ns('payments')}.svc.cluster.local:5432/payments"
                )
            },
            "memory_limit": "64Mi", "replicas": 1,
            "liveness_probe": None,
            "readiness_probe": None,
            "requests": {"cpu": "50m", "memory": "32Mi"},
            "command": ["/bin/sh", "-c"],
            "args": ['if [ -z "$DATABASE_URL" ]; then\n  echo "FATAL: DATABASE_URL not set"\n  exit 1\nfi\ntrap \'exit 0\' TERM\naddress=${DATABASE_URL#*://}\naddress=${address##*@}\naddress=${address%%/*}\nif ! nc -z -w 5 "${address%%:*}" "${address##*:}"; then\n  echo "FATAL: cannot connect to database at $address"\n  exit 1\nfi\necho "Connected to database at $address, processing payments..."\nwhile true; do sleep 60 & wait $!; echo "heartbeat"; done\n'],
        },
        "payment-api": {
            "container_name": "payment-api", "image": "python:3.11-slim",
            "env": {}, "memory_limit": "256Mi", "replicas": 1,
            "liveness_probe": {"path": "/", "port": 8080},
            "readiness_probe": None,
            "requests": {"cpu": "50m", "memory": "64Mi"},
            "command": ["python", "-c"],
            "args": ['import http.server, signal, sys\nsignal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\nprint("payment-api: Ready, serving on port 8080", flush=True)\nserver = http.server.HTTPServer((\'\', 8080), http.server.SimpleHTTPRequestHandler)\nserver.serve_forever()\n'],
        },
    },
    _ns("frontend"): {
        "web-app": {
            "container_name": "web-app", "image": "nginx:1.25",
            "env": {}, "memory_limit": "256Mi", "replicas": 2,
            "liveness_probe": {"path": "/", "port": 80},
            "readiness_probe": None,
            "requests": {"cpu": "50m", "memory": "64Mi"},
        },
        "frontend-cache": {
            "container_name": "redis", "image": "redis:7",
            "env": {}, "memory_limit": "128Mi", "replicas": 1,
            "liveness_probe": {"type": "exec", "command": ["redis-cli", "ping"]},
            "readiness_probe": None,
            "requests": {"cpu": "50m", "memory": "64Mi"},
        },
    },
    _ns("auth"): {
        "auth-service": {
            "container_name": "auth-service", "image": "nginx:1.25",
            "env": {}, "memory_limit": "256Mi", "replicas": 2,
            "liveness_probe": {"path": "/", "port": 80},
            "readiness_probe": None,
            "requests": {"cpu": "50m", "memory": "64Mi"},
        },
    },
}

# Taints are node-wide, but workers share nodes. Each worker injects its own taint key, and its
# pods tolerate every other worker's key, so a node_taint fault only blocks the worker it is for.
FAULT_TAINT_PREFIX = "ops.example.com/maintenance"
MAX_WORKERS = int(os.environ.get("MAX_WORKERS", "64"))


def fault_taint_key(worker_id: int) -> str:
    return f"{FAULT_TAINT_PREFIX}-{worker_id}" if worker_id > 0 else FAULT_TAINT_PREFIX


def other_workers_tolerations(worker_id: int) -> list[dict]:
    return [
        {"key": fault_taint_key(other), "operator": "Exists", "effect": "NoSchedule"}
        for other in range(MAX_WORKERS)
        if other != worker_id
    ]


if not 0 <= WORKER_ID < MAX_WORKERS:
    raise ValueError(f"WORKER_ID must be between 0 and {MAX_WORKERS - 1}, got {WORKER_ID}")

INJECTED_TAINT_KEY = fault_taint_key(WORKER_ID)

# ---- Timeouts ----
# Balanced for 8 parallel workers on single-node k3s.
# Too aggressive → resets timeout when k3s is busy scheduling 70+ pods.
RESET_POLL_INTERVAL = 1     # seconds between health checks during reset
RESET_MAX_POLLS = 90        # max iterations waiting for healthy pods (90s)
INJECT_VISIBILITY_MAX_POLLS = 45  # max polls waiting for fault to become visible
INJECT_VISIBILITY_INTERVAL = 1    # seconds between visibility checks
STABLE_POLLS = 3            # consecutive polls that must agree before a fault or a recovery counts
RECOVERY_MAX_POLLS = 45     # seconds to wait for a fix to roll out
RECOVERY_IDLE_POLLS = 12    # give up earlier when nothing has changed for this long
ROLLOUT_PENDING = "rollout not finished"
INJECTION_RETRY_AFTER = 20  # fault picks to wait before retrying a fault that failed to appear
