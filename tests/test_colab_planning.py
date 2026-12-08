"""Integration tests for planning Google Colab capacity next to other providers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

FINGERPRINT = "c" * 64


class _FakeCli:
    """Allocate fake Colab sessions without a network."""

    def __init__(self) -> None:
        """Start with no sessions."""
        self.created: list[tuple[str, str, bool]] = []

    def create_session(
        self,
        name: str,
        *,
        gpu_type: str,
        high_mem: bool,
        cancellation_check: Any = None,
    ) -> None:
        """Record one allocation."""
        self.created.append((name, gpu_type, high_mem))

    def stop_session(self, name: str) -> bool:
        """Pretend to release one runtime."""
        return True

    def keep_alive(self, name: str) -> None:
        """Ignore keepalives."""


def _component(api_module: Any, node_id: str) -> Any:
    """Return one independent remote component plan."""
    return api_module.RemoteComponentPlan(
        node_ids=[node_id],
        representative_node_id=node_id,
        boundary_inputs=[],
        boundary_outputs=[],
        execute_node_ids=[node_id],
        contains_output_node=False,
    )


@pytest.fixture
def colab_service(
    colab_service_module: Any,
    colab_leases_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Any:
    """Return a real Colab service whose worker bootstrap is stubbed out."""
    monkeypatch.setattr(
        colab_service_module.ColabRuntimeManager,
        "ensure_worker",
        lambda _manager: {"runtime_fingerprint": FINGERPRINT},
    )
    return colab_service_module.ColabService(
        settings=SimpleNamespace(  # type: ignore[arg-type]
            app_name="owner",
            modal_gpu="L4",
            custom_nodes_dir=None,
            comfyui_root=None,
            local_storage_root=tmp_path / "storage",
        ),
        repo_root=tmp_path,
        user_directory=tmp_path,
        cli=_FakeCli(),  # type: ignore[arg-type]
        registry=colab_leases_module.ColabLeaseRegistry.for_user_directory(tmp_path),
        runtime_fingerprint=FINGERPRINT,
    )


def test_cheaper_colab_pool_wins_and_is_acquired_after_planning(
    execution_scheduling_module: Any,
    execution_environments_module: Any,
    remote_configuration_nodes_module: Any,
    settings_module: Any,
    colab_service: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prepaid Colab pool beats Modal on cost and binds to a concrete runtime."""
    scheduling = execution_scheduling_module
    nodes = remote_configuration_nodes_module
    monkeypatch.setattr(
        scheduling,
        "configured_colab_service",
        lambda _configuration_set, _settings: (colab_service, None),
    )
    monkeypatch.setattr(scheduling, "_execution_history", lambda _settings: None)
    plan_events: list[dict[str, Any]] = []
    prompt = {
        "1": {"class_type": "KSampler", "inputs": {}},
        "20": {
            "class_type": nodes.MODAL_REMOTE_CONFIGURATION_NODE_ID,
            "inputs": {"configuration_name": "modal-l4", "gpu_type": "L4"},
        },
        "21": {
            "class_type": nodes.COLAB_REMOTE_CONFIGURATION_NODE_ID,
            "inputs": {
                "configuration_name": "colab-prepaid",
                "gpu_type": "A100",
                "usd_per_compute_unit": 0.0,
            },
        },
        "99": {
            "class_type": nodes.REMOTE_EXECUTION_CONFIGURATOR_NODE_ID,
            "inputs": {
                "configuration_0": ["20", 0],
                "configuration_1": ["21", 0],
            },
        },
    }

    plan = scheduling._plan_component_execution(
        components=[_component(scheduling, "1")],
        prompt=prompt,
        workflow={"extra": {"remote_execution": {"policy": "automatic"}}},
        settings=settings_module.get_settings(),
        plan_callback=lambda assignments, _configurations: plan_events.append(
            assignments
        ),
    )

    assignment = plan.assignments["1"]
    (lease,) = plan.colab_leases_by_environment.values()
    assert assignment.provider is execution_environments_module.ExecutionProvider.COLAB
    assert assignment.environment_id == lease.environment_id
    assert plan_events[0]["1"]["environment_id"] == "colab:21"
    assert plan_events[0]["1"]["hardware"]["machine_type"] == "Colab NVIDIA A100"
    assert plan_events[-1]["1"]["environment_id"] == lease.environment_id
    assert colab_service.cli.created == [(lease.session_name, "A100", False)]

    metadata = scheduling._configured_provider_metadata(
        execution_plan=plan,
        assignment=assignment,
        vast_leases_by_environment={},
    )
    assert metadata["colab_session_name"] == lease.session_name
    assert metadata["colab_runtime_fingerprint"] == FINGERPRINT
    assert metadata["colab_torch_source"] == "colab"
    assert metadata["remote_configuration_name"] == "colab-prepaid"
    assert scheduling._execution_location_for_assignment(
        assignment,
        {},
        {},
        plan.colab_leases_by_environment,
    ) == f"Colab A100 ({lease.session_name})"


def test_colab_only_workflow_without_cli_fails_actionably(
    execution_scheduling_module: Any,
    colab_scheduling_module: Any,
    remote_configuration_nodes_module: Any,
    settings_module: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no fallback provider, a missing CLI is a queue-time validation error."""
    nodes = remote_configuration_nodes_module

    def missing_cli(*_args: Any, **_kwargs: Any) -> Any:
        """Simulate an uninstalled Colab CLI."""
        raise RuntimeError("The Google Colab CLI is not installed.")

    monkeypatch.setattr(
        colab_scheduling_module.ColabService,
        "from_environment",
        missing_cli,
    )
    prompt = {
        "1": {"class_type": "KSampler", "inputs": {}},
        "21": {
            "class_type": nodes.COLAB_REMOTE_CONFIGURATION_NODE_ID,
            "inputs": {"configuration_name": "colab", "gpu_type": "L4"},
        },
        "99": {
            "class_type": nodes.REMOTE_EXECUTION_CONFIGURATOR_NODE_ID,
            "inputs": {"configuration_0": ["21", 0]},
        },
    }

    with pytest.raises(
        execution_scheduling_module.ModalPromptValidationError,
        match="Colab CLI is not installed",
    ):
        execution_scheduling_module._plan_component_execution(
            components=[_component(execution_scheduling_module, "1")],
            prompt=prompt,
            workflow=None,
            settings=settings_module.get_settings(),
        )
