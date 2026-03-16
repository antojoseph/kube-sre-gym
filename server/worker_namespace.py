from __future__ import annotations

import re

from .constants import _NS_SUFFIX


BASE_NAMESPACES = ("payments", "frontend", "auth", "hackathon")


def worker_namespace_name(base_namespace: str, ns_suffix: str | None = None) -> str:
    """Return the worker-local namespace for a base namespace."""
    suffix = _NS_SUFFIX if ns_suffix is None else ns_suffix
    if not suffix:
        return base_namespace
    return f"{base_namespace}{suffix}"


def rewrite_worker_service_dns(text: str, ns_suffix: str | None = None) -> str:
    """Rewrite service FQDN namespace segments to the worker-local namespace."""
    suffix = _NS_SUFFIX if ns_suffix is None else ns_suffix
    if not text or not suffix:
        return text

    rewritten = text
    for base_namespace in BASE_NAMESPACES:
        worker_namespace = worker_namespace_name(base_namespace, suffix)
        rewritten = re.sub(
            rf"(?P<service>\b[a-z0-9-]+\.){re.escape(base_namespace)}(?P<suffix>\.svc\.cluster\.local\b)",
            rf"\g<service>{worker_namespace}\g<suffix>",
            rewritten,
        )
    return rewritten


def rewrite_worker_text(text: str, ns_suffix: str | None = None) -> str:
    """Rewrite user-facing scenario text to the worker-local namespaces."""
    suffix = _NS_SUFFIX if ns_suffix is None else ns_suffix
    if not text or not suffix:
        return text

    rewritten = rewrite_worker_service_dns(text, suffix)
    for base_namespace in BASE_NAMESPACES:
        worker_namespace = worker_namespace_name(base_namespace, suffix)
        rewritten = re.sub(
            rf"(?<=-n ){re.escape(base_namespace)}(?!-)\b",
            worker_namespace,
            rewritten,
        )
        rewritten = re.sub(
            rf"(?<=--namespace ){re.escape(base_namespace)}(?!-)\b",
            worker_namespace,
            rewritten,
        )
        rewritten = re.sub(
            rf"(?<=--namespace=){re.escape(base_namespace)}(?!-)\b",
            worker_namespace,
            rewritten,
        )
        rewritten = rewritten.replace(f"[{base_namespace}]", f"[{worker_namespace}]")
        rewritten = re.sub(
            rf"(?<=namespace ){re.escape(base_namespace)}(?!-)\b",
            worker_namespace,
            rewritten,
        )
        rewritten = re.sub(
            rf"{re.escape(base_namespace)}(?!-)\b(?= namespace\b)",
            worker_namespace,
            rewritten,
        )
    return rewritten


def rewrite_worker_command(command: str, ns_suffix: str | None = None) -> str:
    """Rewrite base namespaces in kubectl commands to worker-local namespaces."""
    suffix = _NS_SUFFIX if ns_suffix is None else ns_suffix
    if not command or not suffix:
        return command
    return rewrite_worker_text(command, suffix)


def extract_command_namespace(command: str) -> str | None:
    if not command:
        return None
    if re.search(r"(?:^|\s)(?:-A|--all-namespaces)(?:\s|$)", command):
        return "__all__"
    for pattern in (
        r"(?:^|\s)-n\s+([a-z0-9-]+)(?:\s|$)",
        r"(?:^|\s)--namespace\s+([a-z0-9-]+)(?:\s|$)",
        r"(?:^|\s)--namespace=([a-z0-9-]+)(?:\s|$)",
    ):
        match = re.search(pattern, command)
        if match:
            return match.group(1)
    return None


def rewrite_worker_manifest_strings(value, ns_suffix: str | None = None):
    """Rewrite worker-local service DNS references inside rendered manifests."""
    suffix = _NS_SUFFIX if ns_suffix is None else ns_suffix
    if not suffix:
        return value

    if isinstance(value, dict):
        return {key: rewrite_worker_manifest_strings(item, suffix) for key, item in value.items()}
    if isinstance(value, list):
        return [rewrite_worker_manifest_strings(item, suffix) for item in value]
    if isinstance(value, str):
        return rewrite_worker_service_dns(value, suffix)
    return value


def apply_worker_namespace_to_scenario(scenario, ns_suffix: str | None = None):
    """Rewrite scenario namespaces, commands, and user-facing text for a worker."""
    suffix = _NS_SUFFIX if ns_suffix is None else ns_suffix
    if not suffix:
        return scenario

    for base_namespace in BASE_NAMESPACES:
        worker_namespace = worker_namespace_name(base_namespace, suffix)
        if getattr(scenario, "namespace", None) in {base_namespace, worker_namespace}:
            scenario.namespace = worker_namespace

        params = getattr(scenario, "params", None)
        if isinstance(params, dict):
            if params.get("namespace") in {base_namespace, worker_namespace}:
                params["namespace"] = worker_namespace
            for key, value in list(params.items()):
                if isinstance(value, str):
                    params[key] = rewrite_worker_text(value, suffix)

    for field_name in ("alert_message", "root_cause", "correct_fix_description"):
        if hasattr(scenario, field_name):
            setattr(
                scenario,
                field_name,
                rewrite_worker_text(getattr(scenario, field_name), suffix),
            )

    for field_name in (
        "expected_diagnostic_path",
        "diagnosis_steps",
        "fix_steps",
        "verify_steps",
        "red_herrings",
    ):
        values = getattr(scenario, field_name, None)
        if values is not None:
            setattr(
                scenario,
                field_name,
                [rewrite_worker_text(value, suffix) for value in values],
            )

    for step in getattr(scenario, "steps", []):
        step.action = rewrite_worker_text(step.action, suffix)
        step.effect = rewrite_worker_text(step.effect, suffix)

    return scenario
