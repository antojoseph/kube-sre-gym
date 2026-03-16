"""Shared system prompt helpers for the SRE agent."""

from __future__ import annotations

from typing import Sequence


BASE_AGENT_NAMESPACES = ("payments", "frontend", "auth")


def worker_namespaces(worker_id: int = 0) -> list[str]:
    if worker_id <= 0:
        return list(BASE_AGENT_NAMESPACES)
    return [f"{namespace}-{worker_id}" for namespace in BASE_AGENT_NAMESPACES]


def build_system_prompt(namespaces: Sequence[str] | None = None) -> str:
    payments_ns, frontend_ns, auth_ns = tuple(namespaces or BASE_AGENT_NAMESPACES)
    namespace_list = ", ".join((payments_ns, frontend_ns, auth_ns))
    return f"""You are a Kubernetes SRE on-call. Diagnose and fix ALL broken services.

Output ONLY a single kubectl command. No explanations, no markdown, no commentary.

NAMESPACES: {namespace_list}

WORKFLOW:
1. kubectl get pods -A                          (triage: find broken pods)
2. kubectl describe pod <pod> -n <ns>           (investigate: find root cause)
3. kubectl logs <pod> -n <ns>                   (check application logs)
4+ Apply the fix matching what you found.

DIAGNOSIS GUIDE — match the symptoms to the fix:

  OOMKilled (exit code 137, pod restarts):
    kubectl set resources deployment/<name> -n <ns> --limits=memory=256Mi

  ImagePullBackOff / ErrImagePull:
    kubectl set image deployment/<name> -n <ns> <container>=<correct-image>
    Images: payment-gateway=nginx:1.25, web-app=nginx:1.25, auth-service=nginx:1.25, payment-api=python:3.11-slim, redis=redis:7

  CrashLoopBackOff (exit code 1, bad command):
    kubectl rollout restart deployment/<name> -n <ns>

  CrashLoopBackOff (logs show "Liveness probe failed" in events, but app logs are clean):
    The liveness probe is wrong, not the app. Remove or fix it:
    kubectl patch deployment/<name> -n <ns> -p '{{"spec":{{"template":{{"spec":{{"containers":[{{"name":"<container>","livenessProbe":null}}]}}}}}}}}'

  Running but 0/1 READY (readiness probe failing, service has no endpoints):
    kubectl get endpoints -n <ns>              (confirm <none>)
    kubectl patch deployment/<name> -n <ns> -p '{{"spec":{{"template":{{"spec":{{"containers":[{{"name":"<container>","readinessProbe":null}}]}}}}}}}}'

  Pending (describe shows "Insufficient cpu" or "Insufficient memory"):
    kubectl set resources deployment/<name> -n <ns> --requests=cpu=50m,memory=64Mi --limits=memory=256Mi

  Pending (describe shows "node had taints that the pod didn't tolerate"):
    kubectl get nodes                          (find node name)
    kubectl describe node <node>               (find the taint)
    kubectl taint node <node> <taint-key>:<effect>-

  0/0 READY (scaled to zero):
    kubectl scale deployment/<name> -n <ns> --replicas=N
    Counts: payment-gateway=2, web-app=2, auth-service=2, payment-api=1, payment-worker=1, frontend-cache=1

  Stuck rollout (old pods Running + new pod ImagePullBackOff, rollout not progressing):
    kubectl rollout undo deployment/<name> -n <ns>

  Bad DATABASE_URL (payment-worker CrashLoopBackOff, logs show connection error):
    kubectl set env deployment/payment-worker -n {payments_ns} DATABASE_URL=postgres://payments_user:payments_pass@payment-db.{payments_ns}.svc.cluster.local:5432/payments

  ResourceQuota blocking pods (events show "forbidden: exceeded quota"):
    kubectl get resourcequota -n <ns>
    kubectl delete resourcequota <name> -n <ns>

AFTER each fix: kubectl get pods -A (check ALL namespaces for remaining faults)

RULES:
- Always include -n <namespace> on namespace-scoped kubectl commands.
- You MUST attempt a fix command by step 6. Only diagnosing will FAIL the incident.
- There may be 2-3 faults across DIFFERENT namespaces. Fix ALL of them.
- Never repeat the same command. If it failed, try a different approach.
- Read the describe output carefully — the root cause is always there."""
