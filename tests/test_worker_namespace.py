from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.worker_namespace import (
    apply_worker_namespace_to_scenario,
    extract_command_namespace,
    rewrite_worker_command,
    rewrite_worker_text,
)


def test_rewrite_worker_text_updates_namespace_mentions_and_service_dns():
    rewritten = rewrite_worker_text(
        (
            "CRITICAL [auth] auth-service is failing in auth namespace. "
            "Run kubectl get pods -n auth and restore "
            "postgres://payments_user:payments_pass@payment-db.payments.svc.cluster.local:5432/payments"
        ),
        "-11",
    )

    assert "[auth-11]" in rewritten
    assert "auth-11 namespace" in rewritten
    assert "kubectl get pods -n auth-11" in rewritten
    assert "payment-db.payments-11.svc.cluster.local:5432/payments" in rewritten


def test_rewrite_worker_command_updates_namespace_flags_and_dns():
    rewritten = rewrite_worker_command(
        "kubectl set env deployment/payment-worker --namespace=payments DATABASE_URL=postgres://payments_user:payments_pass@payment-db.payments.svc.cluster.local:5432/payments",
        "-3",
    )

    assert "--namespace=payments-3" in rewritten
    assert "payment-db.payments-3.svc.cluster.local:5432/payments" in rewritten


def test_extract_command_namespace_handles_short_and_long_flags():
    assert extract_command_namespace("kubectl get pods -n auth-7") == "auth-7"
    assert extract_command_namespace("kubectl get pods --namespace=payments-3") == "payments-3"
    assert extract_command_namespace("kubectl get pods --namespace frontend-2") == "frontend-2"
    assert extract_command_namespace("kubectl get pods -A") == "__all__"


def test_apply_worker_namespace_to_standard_scenario_rewrites_text_idempotently():
    scenario = SimpleNamespace(
        namespace="auth",
        params={"namespace": "auth", "deployment": "auth-service"},
        alert_message="CRITICAL [auth] auth-service ImagePull errors, all login requests failing",
        root_cause="auth-service pods in auth namespace are using a bad image tag",
        correct_fix_description=(
            "Set auth-service image back to nginx:1.25 and restore "
            "postgres://payments_user:payments_pass@payment-db.payments.svc.cluster.local:5432/payments"
        ),
        expected_diagnostic_path=[
            "kubectl get pods -n auth",
            "kubectl describe pod auth-service -n auth",
        ],
    )

    apply_worker_namespace_to_scenario(scenario, "-11")
    apply_worker_namespace_to_scenario(scenario, "-11")

    assert scenario.namespace == "auth-11"
    assert scenario.params["namespace"] == "auth-11"
    assert scenario.alert_message == (
        "CRITICAL [auth-11] auth-service ImagePull errors, all login requests failing"
    )
    assert "auth-11 namespace" in scenario.root_cause
    assert "payment-db.payments-11.svc.cluster.local:5432/payments" in scenario.correct_fix_description
    assert scenario.expected_diagnostic_path == [
        "kubectl get pods -n auth-11",
        "kubectl describe pod auth-service -n auth-11",
    ]


def test_apply_worker_namespace_to_adversarial_scenario_rewrites_commands_and_paths():
    scenario = SimpleNamespace(
        namespace="payments",
        params={},
        alert_message="CRITICAL [payments] payment-gateway degraded",
        root_cause="payment-gateway pods in payments namespace are failing readiness",
        correct_fix_description="Fix payment-gateway in payments namespace",
        expected_diagnostic_path=["kubectl get pods -n payments"],
        diagnosis_steps=["kubectl describe pod payment-gateway -n payments"],
        fix_steps=["kubectl rollout restart deployment/payment-gateway -n payments"],
        verify_steps=["kubectl get events -n payments"],
        red_herrings=["web-app in frontend namespace also looks unhealthy"],
        steps=[
            SimpleNamespace(
                action="kubectl set image deployment/payment-gateway -n payments payment-gateway=nginx:nonexistent-tag-99999",
                effect="payment-gateway in payments namespace is now ImagePullBackOff",
            )
        ],
    )

    apply_worker_namespace_to_scenario(scenario, "-7")

    assert scenario.namespace == "payments-7"
    assert scenario.alert_message == "CRITICAL [payments-7] payment-gateway degraded"
    assert scenario.root_cause == "payment-gateway pods in payments-7 namespace are failing readiness"
    assert scenario.correct_fix_description == "Fix payment-gateway in payments-7 namespace"
    assert scenario.expected_diagnostic_path == ["kubectl get pods -n payments-7"]
    assert scenario.diagnosis_steps == ["kubectl describe pod payment-gateway -n payments-7"]
    assert scenario.fix_steps == [
        "kubectl rollout restart deployment/payment-gateway -n payments-7"
    ]
    assert scenario.verify_steps == ["kubectl get events -n payments-7"]
    assert scenario.red_herrings == ["web-app in frontend-7 namespace also looks unhealthy"]
    assert scenario.steps[0].action == (
        "kubectl set image deployment/payment-gateway -n payments-7 payment-gateway=nginx:nonexistent-tag-99999"
    )
    assert scenario.steps[0].effect == (
        "payment-gateway in payments-7 namespace is now ImagePullBackOff"
    )
