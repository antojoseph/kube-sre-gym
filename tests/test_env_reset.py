from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import server.k8s_backend as k8s_backend_module
from server.app import configure_logging
from server.k8s_backend import K8sBackend, ResetResult
from server.kube_sre_gym_environment import KubeSreGymEnvironment, ResetFailedError


def test_wait_for_reset_readiness_returns_structured_failure(monkeypatch):
    backend = K8sBackend.__new__(K8sBackend)
    health = {
        "payments": {
            "payment-gateway-0": {"status": "Running", "ready": False},
        }
    }

    monkeypatch.setattr(backend, "_collect_reset_health", lambda namespaces: health)
    monkeypatch.setattr(k8s_backend_module, "RESET_MAX_POLLS", 2)
    monkeypatch.setattr(k8s_backend_module.time, "sleep", lambda _: None)

    result = backend._wait_for_reset_readiness(["payments"])

    assert result == ResetResult(
        success=False,
        unhealthy_pods=[
            "payments/payment-gateway-0=Running/NotReady",
            "payments/<ready-pods>=0/4",
        ],
        poll_count=2,
    )


def test_reset_cluster_retries_once_before_succeeding():
    class StubBackend:
        def __init__(self):
            self.calls = 0

        def reset(self):
            self.calls += 1
            if self.calls == 1:
                return ResetResult(success=False, unhealthy_pods=["payments/pod-0=Pending"], poll_count=45)
            return ResetResult(success=True, unhealthy_pods=[], poll_count=3)

    env = KubeSreGymEnvironment.__new__(KubeSreGymEnvironment)
    env.backend = StubBackend()

    result = env._reset_cluster()

    assert result.success is True
    assert env.backend.calls == 2


def test_reset_cluster_raises_after_second_failed_attempt():
    class StubBackend:
        def __init__(self):
            self.calls = 0

        def reset(self):
            self.calls += 1
            return ResetResult(success=False, unhealthy_pods=["payments/pod-0=Pending"], poll_count=45)

    env = KubeSreGymEnvironment.__new__(KubeSreGymEnvironment)
    env.backend = StubBackend()

    with pytest.raises(ResetFailedError, match="Cluster reset failed after 2 attempts"):
        env._reset_cluster()

    assert env.backend.calls == 2


def test_configure_logging_preserves_existing_handlers():
    root_logger = logging.getLogger()
    original_handlers = list(root_logger.handlers)
    original_level = root_logger.level
    noisy_names = ("httpx", "httpcore", "websockets", "uvicorn.access")
    original_noisy_levels = {name: logging.getLogger(name).level for name in noisy_names}
    handler = logging.StreamHandler()

    try:
        root_logger.handlers[:] = [handler]
        root_logger.setLevel(logging.WARNING)

        configure_logging()

        assert handler in root_logger.handlers
        assert root_logger.level == logging.INFO
        assert logging.getLogger("uvicorn.access").level == logging.WARNING
        assert logging.getLogger("httpx").level == logging.WARNING
    finally:
        root_logger.handlers[:] = original_handlers
        root_logger.setLevel(original_level)
        for name, level in original_noisy_levels.items():
            logging.getLogger(name).setLevel(level)
