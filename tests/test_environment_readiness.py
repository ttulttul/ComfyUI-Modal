"""Fixture-based tests for deferred per-environment readiness."""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest


@pytest.fixture(autouse=True)
def readiness_registry_cleanup(environment_readiness_module: Any) -> Any:
    """Ensure the global readiness registry is empty before and after each test."""
    environment_readiness_module.clear_prompt_readiness_registry()
    yield
    environment_readiness_module.clear_prompt_readiness_registry()


@dataclass
class _ControlledEnvGates:
    """Deterministic threading gates for simulating fast vs. slow environments."""

    fast_started: threading.Event = field(default_factory=threading.Event)
    slow_started: threading.Event = field(default_factory=threading.Event)
    release_slow: threading.Event = field(default_factory=threading.Event)
    slow_finished: threading.Event = field(default_factory=threading.Event)


@pytest.fixture
def env_gates() -> _ControlledEnvGates:
    """Provide deterministic synchronization gates for fast/slow environment tests."""
    return _ControlledEnvGates()


class _RecordingClient:
    """Fake provider client that records every resolved payload it receives."""

    def __init__(self) -> None:
        """Initialize an empty call log."""
        self.calls: list[dict[str, Any]] = []

    def execute_payload(
        self,
        payload: Mapping[str, Any],
        kwargs: Mapping[str, Any],
    ) -> Sequence[Any]:
        """Record one synchronous payload execution."""
        del kwargs
        self.calls.append(dict(payload))
        return (f"ran:{payload.get('component_id')}",)

    async def execute_payload_async(
        self,
        payload: Mapping[str, Any],
        kwargs: Mapping[str, Any],
    ) -> Sequence[Any]:
        """Record one asynchronous payload execution."""
        del kwargs
        self.calls.append(dict(payload))
        return (f"ran:{payload.get('component_id')}",)


@pytest.fixture
def deferred_router(
    remote_executor_router_module: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, _RecordingClient]:
    """Return a router wired to a recording client with history persistence disabled."""
    client = _RecordingClient()
    router = remote_executor_router_module.RemoteExecutorRouterClient()
    monkeypatch.setattr(router, "_client_for_payload", lambda _payload: client)
    monkeypatch.setattr(router, "_record_success", lambda _payload, _elapsed: None)
    return router, client


def test_wait_for_first_ready_returns_before_slow_environment_finishes(
    environment_readiness_module: Any,
    execution_environments_module: Any,
    env_gates: _ControlledEnvGates,
) -> None:
    """First-ready unblocks as soon as the fast environment succeeds."""
    PreparedEnvironmentState = environment_readiness_module.PreparedEnvironmentState
    PromptEnvironmentReadiness = environment_readiness_module.PromptEnvironmentReadiness
    ExecutionProvider = execution_environments_module.ExecutionProvider

    def prepare_fast() -> Any:
        env_gates.fast_started.set()
        return PreparedEnvironmentState(
            environment_id="modal:A10G",
            provider=ExecutionProvider.MODAL,
            execution_location="Modal A10G",
        )

    def prepare_slow() -> Any:
        env_gates.slow_started.set()
        assert env_gates.release_slow.wait(timeout=5.0)
        env_gates.slow_finished.set()
        return PreparedEnvironmentState(
            environment_id="vast:slot-0",
            provider=ExecutionProvider.VAST,
            execution_location="Vast RTX 4090",
        )

    readiness = PromptEnvironmentReadiness.start(
        {"modal:A10G": prepare_fast, "vast:slot-0": prepare_slow},
        prompt_id="prompt-fast-slow",
    )
    try:
        first = readiness.wait_for_first_ready(timeout=5.0)
        assert first.environment_id == "modal:A10G"
        assert readiness.is_ready("modal:A10G") is True
        assert readiness.is_ready("vast:slot-0") is False
        assert not env_gates.slow_finished.is_set()
        assert readiness.pending_environment_ids() == ["vast:slot-0"]

        env_gates.release_slow.set()
        slow = readiness.wait_for_environment("vast:slot-0", timeout=5.0)
        assert slow.environment_id == "vast:slot-0"
        assert slow.execution_location == "Vast RTX 4090"
        assert readiness.pending_environment_ids() == []
    finally:
        readiness.shutdown(wait=True)


def test_wait_for_first_ready_tolerates_first_failure_if_another_succeeds(
    environment_readiness_module: Any,
    execution_environments_module: Any,
    env_gates: _ControlledEnvGates,
) -> None:
    """A failing fast environment does not abort readiness if another succeeds."""
    PreparedEnvironmentState = environment_readiness_module.PreparedEnvironmentState
    PromptEnvironmentReadiness = environment_readiness_module.PromptEnvironmentReadiness
    ExecutionProvider = execution_environments_module.ExecutionProvider

    def prepare_broken() -> Any:
        raise RuntimeError("broken provider")

    def prepare_healthy() -> Any:
        assert env_gates.release_slow.wait(timeout=5.0)
        return PreparedEnvironmentState(
            environment_id="ssh:gpu-1",
            provider=ExecutionProvider.SSH_DOCKER,
            execution_location="SSH gpu-1",
        )

    readiness = PromptEnvironmentReadiness.start(
        {"vast:broken": prepare_broken, "ssh:gpu-1": prepare_healthy},
        prompt_id="prompt-partial-fail",
    )
    try:
        env_gates.release_slow.set()
        first = readiness.wait_for_first_ready(timeout=5.0)
        assert first.environment_id == "ssh:gpu-1"
        with pytest.raises(RuntimeError, match="broken provider"):
            readiness.wait_for_environment("vast:broken", timeout=5.0)
    finally:
        readiness.shutdown(wait=True)


def test_wait_for_first_ready_raises_when_all_environments_fail(
    environment_readiness_module: Any,
) -> None:
    """If every environment fails, wait_for_first_ready raises the first error."""
    PromptEnvironmentReadiness = environment_readiness_module.PromptEnvironmentReadiness

    def fail_one() -> Any:
        raise ValueError("env one failed")

    def fail_two() -> Any:
        raise ValueError("env two failed")

    readiness = PromptEnvironmentReadiness.start(
        {"env:1": fail_one, "env:2": fail_two},
        prompt_id="prompt-all-fail",
    )
    with pytest.raises(ValueError, match="env (one|two) failed"):
        readiness.wait_for_first_ready(timeout=5.0)


def test_router_executes_ready_component_immediately_while_slow_component_awaits_readiness(
    environment_readiness_module: Any,
    execution_environments_module: Any,
    env_gates: _ControlledEnvGates,
    deferred_router: tuple[Any, _RecordingClient],
) -> None:
    """Ready components run immediately while deferred components wait for their own env."""
    router, client = deferred_router
    PreparedEnvironmentState = environment_readiness_module.PreparedEnvironmentState
    PromptEnvironmentReadiness = environment_readiness_module.PromptEnvironmentReadiness
    DEFERRED_READINESS_TOKEN_KEY = environment_readiness_module.DEFERRED_READINESS_TOKEN_KEY
    ExecutionProvider = execution_environments_module.ExecutionProvider

    def prepare_fast() -> Any:
        return PreparedEnvironmentState(
            environment_id="modal:A10G",
            provider=ExecutionProvider.MODAL,
        )

    def prepare_slow() -> Any:
        assert env_gates.release_slow.wait(timeout=5.0)
        return PreparedEnvironmentState(
            environment_id="ssh:slow-host",
            provider=ExecutionProvider.SSH_DOCKER,
            execution_location="SSH slow-host",
            provider_metadata={"ssh_host_config": {"host": "10.0.0.5"}},
            component_prompts={
                "comp_slow": {"2": {"class_type": "SyncedNode", "inputs": {}}}
            },
        )

    readiness = PromptEnvironmentReadiness.start(
        {"modal:A10G": prepare_fast, "ssh:slow-host": prepare_slow},
        prompt_id="prompt-router-async",
    )
    readiness.wait_for_first_ready(timeout=5.0)
    token = environment_readiness_module.register_prompt_readiness(readiness)

    fast_payload = {
        "component_id": "comp_fast",
        "execution_provider": "modal",
        "execution_environment_id": "modal:A10G",
        "subgraph_prompt": {"1": {"class_type": "FastNode", "inputs": {}}},
    }
    slow_payload = {
        "component_id": "comp_slow",
        "execution_provider": "ssh_docker",
        "execution_environment_id": "ssh:slow-host",
        "subgraph_prompt": {"2": {"class_type": "PlaceholderNode", "inputs": {}}},
        DEFERRED_READINESS_TOKEN_KEY: token,
    }

    async def _run() -> tuple[Sequence[Any], Sequence[Any]]:
        slow_task = asyncio.create_task(router.execute_payload_async(slow_payload, {}))
        fast_result = await router.execute_payload_async(fast_payload, {})
        assert [call["component_id"] for call in client.calls] == ["comp_fast"]
        assert not slow_task.done()

        env_gates.release_slow.set()
        slow_result = await slow_task
        return fast_result, slow_result

    fast_result, slow_result = asyncio.run(_run())
    assert fast_result == ("ran:comp_fast",)
    assert slow_result == ("ran:comp_slow",)
    assert [call["component_id"] for call in client.calls] == ["comp_fast", "comp_slow"]
    slow_call = client.calls[1]
    assert DEFERRED_READINESS_TOKEN_KEY not in slow_call
    assert slow_call["execution_location"] == "SSH slow-host"
    assert slow_call["ssh_host_config"] == {"host": "10.0.0.5"}
    assert slow_call["subgraph_prompt"]["2"]["class_type"] == "SyncedNode"


def test_router_sync_execute_payload_resolves_deferred_environment(
    environment_readiness_module: Any,
    execution_environments_module: Any,
    deferred_router: tuple[Any, _RecordingClient],
) -> None:
    """Synchronous execute_payload resolves deferred payloads before dispatch."""
    router, client = deferred_router
    PreparedEnvironmentState = environment_readiness_module.PreparedEnvironmentState
    PromptEnvironmentReadiness = environment_readiness_module.PromptEnvironmentReadiness
    DEFERRED_READINESS_TOKEN_KEY = environment_readiness_module.DEFERRED_READINESS_TOKEN_KEY
    ExecutionProvider = execution_environments_module.ExecutionProvider

    readiness = PromptEnvironmentReadiness.start(
        {
            "ssh:sync-host": lambda: PreparedEnvironmentState(
                environment_id="ssh:sync-host",
                provider=ExecutionProvider.SSH_DOCKER,
                execution_location="SSH sync-host",
            )
        },
        prompt_id="prompt-router-sync",
    )
    token = environment_readiness_module.register_prompt_readiness(readiness)
    payload = {
        "component_id": "comp_sync",
        "execution_provider": "ssh_docker",
        "execution_environment_id": "ssh:sync-host",
        DEFERRED_READINESS_TOKEN_KEY: token,
    }

    result = router.execute_payload(payload, {})
    assert result == ("ran:comp_sync",)
    assert DEFERRED_READINESS_TOKEN_KEY not in client.calls[0]
    assert client.calls[0]["execution_location"] == "SSH sync-host"


def test_router_raises_when_deferred_token_is_not_active(
    environment_readiness_module: Any,
    deferred_router: tuple[Any, _RecordingClient],
) -> None:
    """Missing or expired readiness tokens fail with a clear RuntimeError."""
    router, _ = deferred_router
    DEFERRED_READINESS_TOKEN_KEY = environment_readiness_module.DEFERRED_READINESS_TOKEN_KEY
    payload = {
        "component_id": "comp_missing",
        "execution_provider": "ssh_docker",
        "execution_environment_id": "ssh:missing",
        DEFERRED_READINESS_TOKEN_KEY: "nonexistent-token",
    }
    with pytest.raises(RuntimeError, match="no longer active"):
        router.execute_payload(payload, {})


def test_abandon_prompt_cancels_registered_readiness(
    environment_readiness_module: Any,
    execution_environments_module: Any,
    modal_executor_module: Any,
    env_gates: _ControlledEnvGates,
) -> None:
    """Abandoning a prompt cancels and unregisters its background readiness tracker."""
    PreparedEnvironmentState = environment_readiness_module.PreparedEnvironmentState
    PromptEnvironmentReadiness = environment_readiness_module.PromptEnvironmentReadiness
    ExecutionProvider = execution_environments_module.ExecutionProvider

    readiness = PromptEnvironmentReadiness.start(
        {
            "ssh:slow": lambda: (
                env_gates.release_slow.wait(timeout=5.0),
                PreparedEnvironmentState(
                    environment_id="ssh:slow",
                    provider=ExecutionProvider.SSH_DOCKER,
                ),
            )[1]
        },
        prompt_id="prompt-cancel-me",
    )
    token = environment_readiness_module.register_prompt_readiness(readiness)
    assert environment_readiness_module.get_prompt_readiness(token) is readiness

    modal_executor_module.abandon_modal_workflow_execution_prompt(
        "prompt-cancel-me", reason="user_cancel"
    )
    assert readiness.is_cancelled is True
    assert environment_readiness_module.get_prompt_readiness(token) is None
    env_gates.release_slow.set()


def test_apply_prepared_environment_to_payload_stamps_modal_volume_reload(
    environment_readiness_module: Any,
    execution_environments_module: Any,
    sync_engine_module: Any,
) -> None:
    """Applying a prepared Modal state stamps per-component reload metadata."""
    PreparedEnvironmentState = environment_readiness_module.PreparedEnvironmentState
    DEFERRED_READINESS_TOKEN_KEY = environment_readiness_module.DEFERRED_READINESS_TOKEN_KEY
    ExecutionProvider = execution_environments_module.ExecutionProvider
    SyncedAsset = sync_engine_module.SyncedAsset

    bundle = SyncedAsset(
        local_path=Path("/tmp/custom_nodes.tar"),
        remote_path="/vol/custom_nodes.tar",
        sha256="abc123",
        uploaded=True,
    )
    prepared = PreparedEnvironmentState(
        environment_id="modal:L40S",
        provider=ExecutionProvider.MODAL,
        custom_nodes_bundle=bundle,
        requires_volume_reload=True,
        volume_reload_marker="marker-42",
        uploaded_volume_paths_by_component_id={"comp_1": ["/vol/model.safetensors"]},
    )
    resolved = environment_readiness_module.apply_prepared_environment_to_payload(
        {
            "component_id": "comp_1",
            "execution_provider": "modal",
            "execution_environment_id": "modal:L40S",
            DEFERRED_READINESS_TOKEN_KEY: "tok-1",
        },
        prepared,
    )
    assert DEFERRED_READINESS_TOKEN_KEY not in resolved
    assert resolved["requires_volume_reload"] is True
    assert resolved["volume_reload_marker"] == "marker-42"
    assert resolved["uploaded_volume_paths"] == ["/vol/model.safetensors"]
    assert resolved["custom_nodes_bundle"]["remote_path"] == "/vol/custom_nodes.tar"


class _DummyRemoteNode:
    """Minimal ComfyUI node definition for prompt rewrite integration tests."""

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Accept a single string input."""
        return {"required": {"text": ("STRING", {"default": ""})}}


class _DummyNodesModule:
    """Minimal nodes module exposing _DummyRemoteNode."""

    def __init__(self) -> None:
        """Initialize fresh node mapping dictionaries per test."""
        self.NODE_CLASS_MAPPINGS: dict[str, Any] = {"DummyRemote": _DummyRemoteNode}
        self.NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {"DummyRemote": "Dummy Remote"}


class _FakeSyncEngine:
    """Sync engine fixture that can optionally block on a threading gate."""

    def __init__(
        self,
        *,
        synced_asset_cls: Any,
        gate: threading.Event | None = None,
        tag: str = "fast",
    ) -> None:
        """Store optional gate and tag for identifying synced prompts."""
        self.synced_asset_cls = synced_asset_cls
        self.gate = gate
        self.tag = tag
        self.remote_activity = None

    def preflight_r2_access(self, status_callback: Any = None) -> None:
        """Block on the gate if configured, simulating slow environment setup."""
        del status_callback
        if self.gate is not None:
            assert self.gate.wait(timeout=5.0)

    def sync_custom_nodes_directory(self, status_callback: Any = None) -> Any:
        """Return a deterministic fake custom_nodes bundle."""
        del status_callback
        return self.synced_asset_cls(
            local_path=Path(f"/tmp/{self.tag}.tar"),
            remote_path=f"/remote/{self.tag}.tar",
            sha256=f"sha-{self.tag}",
            uploaded=False,
        )

    def create_request_asset_cache(self, inputs: Any) -> dict[str, Any]:
        """Consume the input generator (matching real sync_engine) and return empty cache."""
        list(inputs)
        return {}


def test_rewrite_prompt_returns_on_first_ready_environment(
    prompt_interception_module: Any,
    environment_readiness_module: Any,
    execution_environments_module: Any,
    proxy_payloads_module: Any,
    settings_module: Any,
    sync_engine_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    env_gates: _ControlledEnvGates,
    deferred_router: tuple[Any, _RecordingClient],
) -> None:
    """rewrite_prompt_for_modal returns as soon as the first environment is ready."""
    router, client = deferred_router
    DEFERRED_READINESS_TOKEN_KEY = environment_readiness_module.DEFERRED_READINESS_TOKEN_KEY
    ExecutionAssignment = execution_environments_module.ExecutionAssignment
    ExecutionProvider = execution_environments_module.ExecutionProvider
    ComponentExecutionPlan = prompt_interception_module.ComponentExecutionPlan

    fast_engine = _FakeSyncEngine(
        synced_asset_cls=sync_engine_module.SyncedAsset,
        tag="fast",
    )
    slow_engine = _FakeSyncEngine(
        synced_asset_cls=sync_engine_module.SyncedAsset,
        gate=env_gates.release_slow,
        tag="slow",
    )

    prompt = {
        "1": {"class_type": "DummyRemote", "inputs": {"text": "alpha"}},
        "2": {"class_type": "DummyRemote", "inputs": {"text": "beta"}},
        "3": {"class_type": "DummyRemote", "inputs": {"text": ["2", 0]}},
    }
    settings = replace(settings_module.get_settings(), sync_custom_nodes=True)
    workflow = {
        "nodes": [
            {"id": 1, "type": "DummyRemote", "properties": {settings.marker_property: True}},
            {"id": 2, "type": "DummyRemote", "properties": {settings.marker_property: True}},
            {"id": 3, "type": "DummyRemote", "properties": {settings.marker_property: True}},
        ]
    }
    assignments = {
        "1": ExecutionAssignment(
            environment_id="modal:A10G",
            provider=ExecutionProvider.MODAL,
            predicted_cost_usd=0.01,
            predicted_completion_seconds=1.0,
        ),
        "2": ExecutionAssignment(
            environment_id="ssh:slow-box",
            provider=ExecutionProvider.SSH_DOCKER,
            predicted_cost_usd=0.0,
            predicted_completion_seconds=2.0,
        ),
    }

    monkeypatch.setattr(
        prompt_interception_module,
        "_plan_component_execution",
        lambda *, components, **_kwargs: ComponentExecutionPlan(
            assignments={
                component.representative_node_id: (
                    assignments["1"]
                    if component.representative_node_id == "1"
                    else assignments["2"]
                )
                for component in components
            }
        ),
    )
    monkeypatch.setattr(
        prompt_interception_module,
        "_sync_engine_for_assignment",
        lambda _state, assignment, _cancel: (
            fast_engine if assignment.environment_id == "modal:A10G" else slow_engine
        ),
    )
    monkeypatch.setattr(
        prompt_interception_module,
        "_sync_component_prompt_inputs",
        lambda *, component, rewritten_prompt, sync_engine, **_kwargs: (
            {
                node_id: {
                    **rewritten_prompt[node_id],
                    "synced_by": sync_engine.tag,
                }
                for node_id in component.node_ids
            },
            [],
        ),
    )

    rewritten, summary = prompt_interception_module.rewrite_prompt_for_modal(
        prompt=prompt,
        workflow=workflow,
        sync_engine=fast_engine,
        settings=settings,
        nodes_module=_DummyNodesModule(),
        extra_data={"prompt_id": "prompt-integration-1"},
    )

    # rewrite_prompt_for_modal returned while slow_engine is still blocked!
    assert summary.deferred_readiness_token is not None
    readiness = environment_readiness_module.get_prompt_readiness(
        summary.deferred_readiness_token
    )
    assert readiness is not None
    assert readiness.is_ready("modal:A10G") is True
    assert readiness.is_ready("ssh:slow-box") is False

    fast_payload = proxy_payloads_module._rehydrate_proxy_payload(
        rewritten["1"]["inputs"]["original_node_data"],
        unique_id="1",
    )
    slow_payload = proxy_payloads_module._rehydrate_proxy_payload(
        rewritten["2"]["inputs"]["original_node_data"],
        unique_id="2",
    )
    # Cache surface must strip the per-run deferred readiness token.
    assert DEFERRED_READINESS_TOKEN_KEY not in rewritten["2"]["inputs"]["original_node_data"]
    assert DEFERRED_READINESS_TOKEN_KEY not in fast_payload
    assert fast_payload["subgraph_prompt"]["1"]["synced_by"] == "fast"
    assert slow_payload[DEFERRED_READINESS_TOKEN_KEY] == summary.deferred_readiness_token

    # Execute fast component immediately while slow environment is still blocked.
    router.execute_payload(fast_payload, {})
    assert len(client.calls) == 1
    assert client.calls[0]["component_id"] == "1"

    # Release slow environment and execute slow component; router resolves synced state.
    env_gates.release_slow.set()
    router.execute_payload(slow_payload, {})
    assert len(client.calls) == 2
    assert client.calls[1]["component_id"] == "2"
    assert DEFERRED_READINESS_TOKEN_KEY not in client.calls[1]
    assert client.calls[1]["subgraph_prompt"]["2"]["synced_by"] == "slow"
    assert client.calls[1]["custom_nodes_bundle"]["remote_path"] == "/remote/slow.tar"


def test_mapped_lane_dynamic_joining_runs_ready_lane_immediately_and_tolerates_slow_lane_failure(
    environment_readiness_module: Any,
    execution_environments_module: Any,
    mapped_execution_module: Any,
    serialization_module: Any,
    env_gates: _ControlledEnvGates,
) -> None:
    """Ready mapped lane starts items immediately; a failing slow lane does not abort work."""
    PreparedEnvironmentState = environment_readiness_module.PreparedEnvironmentState
    PromptEnvironmentReadiness = environment_readiness_module.PromptEnvironmentReadiness
    DEFERRED_READINESS_TOKEN_KEY = environment_readiness_module.DEFERRED_READINESS_TOKEN_KEY
    ExecutionProvider = execution_environments_module.ExecutionProvider

    def prepare_fast() -> Any:
        return PreparedEnvironmentState(
            environment_id="ssh:lambda",
            provider=ExecutionProvider.SSH_DOCKER,
            execution_location="lambda",
        )

    def prepare_slow_fail() -> Any:
        assert env_gates.release_slow.wait(timeout=5.0)
        raise RuntimeError("Colab refused slot")

    readiness = PromptEnvironmentReadiness.start(
        {"ssh:lambda": prepare_fast, "colab:cfg:slot-0": prepare_slow_fail},
        prompt_id="prompt-mapped-dynamic",
    )
    readiness.wait_for_first_ready(timeout=5.0)
    token = environment_readiness_module.register_prompt_readiness(readiness)

    executed_envs: list[str] = []

    async def fake_invoker(phase_payload: dict[str, Any], phase_inputs: bytes) -> bytes:
        env_id = str(phase_payload.get("execution_environment_id"))
        executed_envs.append(env_id)
        if len(executed_envs) == 1:
            # Release the failing slow lane only after the ready lane has already started work.
            env_gates.release_slow.set()
        inputs = serialization_module.deserialize_node_inputs(phase_inputs)
        return serialization_module.serialize_node_outputs((f"out:{inputs['x']}",))

    payload = {
        "payload_kind": "subgraph",
        "component_id": "10",
        "execution_provider": "ssh_docker",
        "execution_environment_id": "ssh:lambda",
        "component_node_ids": ["10"],
        "subgraph_prompt": {
            "10": {"class_type": "Dummy", "inputs": {"x": "a"}},
        },
        "boundary_inputs": [
            {
                "proxy_input_name": "x",
                "io_type": "STRING",
                "targets": [{"node_id": "10", "input_name": "x"}],
            }
        ],
        "boundary_outputs": [
            {
                "node_id": "10",
                "output_index": 0,
                "io_type": "STRING",
                "is_list": False,
            }
        ],
        "execute_node_ids": ["10"],
        "mapped_node_ids": ["10"],
        "mapped_boundary_inputs": [
            {
                "proxy_input_name": "x",
                "io_type": "STRING",
                "label": "x",
                "marker_node_id": "9",
            }
        ],
        "mapped_lane_placements": [
            {
                "execution_provider": "ssh_docker",
                "execution_environment_id": "ssh:lambda",
            },
            {
                "execution_provider": "colab",
                "execution_environment_id": "colab:cfg:slot-0",
                DEFERRED_READINESS_TOKEN_KEY: token,
            },
        ],
    }

    kwargs_bytes = serialization_module.serialize_node_inputs({"x": ["a", "b", "c"]})
    response_bytes = asyncio.run(
        mapped_execution_module._invoke_implicitly_mapped_subgraph_async(
            payload,
            kwargs_bytes,
            invoker=fake_invoker,
        )
    )
    outputs = serialization_module.deserialize_node_outputs(response_bytes)
    assert outputs[0] == ["out:a", "out:b", "out:c"]
    assert executed_envs == ["ssh:lambda", "ssh:lambda", "ssh:lambda"]

