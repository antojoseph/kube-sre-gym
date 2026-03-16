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
    "oom_kill": "Sets memory limit to 4Mi — pod OOMKills (exit code 137)",
    "crashloop": "Changes container command to 'exit 1' — CrashLoopBackOff",
    "image_pull": "Sets image to nonexistent tag — ImagePullBackOff/ErrImagePull",
    # Tier 2: requires reading events/describe output
    "bad_config": "Sets DATABASE_URL to invalid host — payment-worker CrashLoopBackOff",
    "scale_zero": "Scales deployment to 0 replicas — no pods running",
    "readiness_probe": "Adds broken readiness probe on wrong path — pods Running but 0/1 Ready, service has no endpoints",
    "liveness_kill": "Adds aggressive liveness probe on wrong port — kubelet kills healthy pods, looks like CrashLoopBackOff but logs show clean startup",
    "pending_resources": "Sets CPU/memory requests impossibly high — pods stuck Pending (Insufficient cpu)",
    # Tier 3: requires understanding K8s mechanics
    "resource_quota": "Applies tight ResourceQuota — new pods blocked from scheduling",
    "stuck_rollout": "Sets bad image with maxUnavailable=0 — old pods keep serving, new pod stuck in ImagePullBackOff, rollout frozen",
    "node_taint": "Taints node with NoSchedule then deletes pods — new pods stuck Pending, describe shows taint mismatch",
}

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
    # payment-db and auth-db are StatefulSets — not managed by reset().
    # NOTE: Must match sample_app/base/ manifests exactly.
    # payment-db and auth-db are StatefulSets — not managed by reset().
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
            "args": ['if [ -z "$DATABASE_URL" ]; then\n  echo "FATAL: DATABASE_URL not set"\n  exit 1\nfi\necho "Worker connected to $DATABASE_URL, processing payments..."\nwhile true; do sleep 60; echo "heartbeat"; done\n'],
        },
        "payment-api": {
            "container_name": "payment-api", "image": "python:3.11-slim",
            "env": {}, "memory_limit": "256Mi", "replicas": 1,
            "liveness_probe": {"path": "/", "port": 8080},
            "readiness_probe": None,
            "requests": {"cpu": "50m", "memory": "64Mi"},
            "command": ["python", "-c"],
            "args": ['import http.server, time\nprint("payment-api: Ready, serving on port 8080")\nserver = http.server.HTTPServer((\'\', 8080), http.server.SimpleHTTPRequestHandler)\nserver.serve_forever()\n'],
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

# Taint key used by the node_taint injector — reset removes taints with this prefix
INJECTED_TAINT_KEY = "sre-gym/fault"

# ---- Timeouts ----
# Balanced for 8 parallel workers on single-node k3s.
# Too aggressive → resets timeout when k3s is busy scheduling 70+ pods.
RESET_POLL_INTERVAL = 2     # seconds between health checks during reset
RESET_MAX_POLLS = 45        # max iterations waiting for healthy pods (90s)
INJECT_WAIT_DEFAULT = 4     # seconds to wait after fault injection
INJECT_VISIBILITY_MAX_POLLS = 10  # max polls waiting for fault to become visible
INJECT_VISIBILITY_INTERVAL = 2    # seconds between visibility checks
