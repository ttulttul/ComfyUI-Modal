"""Tests for multi-runtime mapped fan-out on Google Colab and Vast.ai."""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path
from typing import Any

import pytest


def _mod(extension_package: object, name: str) -> Any:
    """Import one submodule from the loaded extension package."""
    return importlib.import_module(f"{extension_package.__name__}.{name}")


def _make_colab_lease(
    colab_leases_module: Any,
    *,
    session_name: str,
    profile_id: str,
    profile_name: str,
    owner_id: str,
    slot: int,
    gpu_type: str = "L4",
) -> Any:
    """Construct a ready ColabLeaseRecord for tests."""
    return colab_leases_module.ColabLeaseRecord(
        session_name=session_name,
        profile_id=profile_id,
        profile_name=profile_name,
        profile_fingerprint="pfp-1",
        owner_id=owner_id,
        slot=slot,
        gpu_type=gpu_type,
        high_mem=False,
        vram_bytes=24 * 1024**3,
        ram_bytes=53 * 1024**3,
        hourly_cost_usd=0.0,
        idle_retention_seconds=1800,
        state=colab_leases_module.ColabLeaseState.READY,
        created_at_epoch=1000.0,
        last_activity_epoch=1000.0,
        idle_deadline_epoch=2800.0,
        runtime_fingerprint="fp-1",
    )


class _FakeColabService:
    """In-memory Colab service that records slot acquisitions."""

    def __init__(self, colab_leases_module: Any) -> None:
        """Initialize empty acquisition history."""
        self.colab_leases_module = colab_leases_module
        self.acquired_slots: list[tuple[str, int]] = []

    def acquire_sync(
        self,
        profile: Any,
        *,
        slot: int = 0,
        status_callback: Any | None = None,
        cancellation_check: Any | None = None,
    ) -> Any:
        """Return a deterministic ready lease for one requested slot."""
        del status_callback, cancellation_check
        self.acquired_slots.append((profile.profile_id, slot))
        session_name = f"comfy-{profile.profile_id}-slot-{slot}"
        return _make_colab_lease(
            self.colab_leases_module,
            session_name=session_name,
            profile_id=profile.profile_id,
            profile_name=profile.profile_name,
            owner_id="owner-1",
            slot=slot,
            gpu_type=profile.gpu_type,
        )


def _colab_configuration(
    extension_package: object,
    *,
    configuration_id: str = "colab-l4",
    instance_count: int = 4,
) -> Any:
    """Build one Colab configuration with the given instance count."""
    remote_configurations_module = _mod(extension_package, "remote_configurations")
    colab_models_module = _mod(extension_package, "colab_models")
    return remote_configurations_module.ColabRemoteConfiguration(
        configuration_id=configuration_id,
        display_name="Colab L4",
        profile=colab_models_module.ColabResourceProfile(
            profile_id=configuration_id,
            profile_name="Colab L4",
            gpu_type="L4",
            maximum_instances=instance_count,
        ),
    )


def _colab_assignment(
    extension_package: object,
    configuration: Any,
    *,
    slot_index: int = 0,
) -> Any:
    """Build one planned Colab assignment before concrete lease binding."""
    execution_environments_module = _mod(extension_package, "execution_environments")
    return execution_environments_module.ExecutionAssignment(
        environment_id=configuration.profile.environment_id,
        provider=execution_environments_module.ExecutionProvider.COLAB,
        predicted_cost_usd=0.0,
        predicted_completion_seconds=60.0,
        configuration_id=configuration.configuration_id,
        capacity_slot_index=slot_index,
    )


def test_prepare_selected_colab_capacity_acquires_multiple_slots_for_mapped_component(
    extension_package: object,
    colab_leases_module: Any,
    colab_scheduling_module: Any,
    remote_configurations_module: Any,
) -> None:
    """A mapped component on a 4-instance Colab pool acquires 4 distinct slots."""
    config = _colab_configuration(extension_package, instance_count=4)
    config_set = remote_configurations_module.RemoteConfigurationSet(
        configurations=(config,),
    )
    assignments = {"comp-mapped": _colab_assignment(extension_package, config, slot_index=0)}
    service = _FakeColabService(colab_leases_module)
    lane_env_ids: dict[str, tuple[str, ...]] = {}

    leases = colab_scheduling_module.prepare_selected_colab_capacity(
        assignments=assignments,
        configuration_set=config_set,
        colab_service=service,
        mapped_component_ids={"comp-mapped"},
        mapped_lane_environment_ids=lane_env_ids,
    )

    assert len(leases) == 4
    assert sorted(slot for _, slot in service.acquired_slots) == [0, 1, 2, 3]
    assert len(lane_env_ids["comp-mapped"]) == 4
    assert len(set(lane_env_ids["comp-mapped"])) == 4
    assert assignments["comp-mapped"].environment_id == lane_env_ids["comp-mapped"][0]


class _PartlyRefusingColabService(_FakeColabService):
    """Colab service that refuses some slots, or cancels, like a capped account."""

    def __init__(
        self,
        colab_leases_module: Any,
        *,
        refused_slots: set[int],
        cancelled_slot: int | None = None,
    ) -> None:
        """Record which slots to refuse or cancel."""
        super().__init__(colab_leases_module)
        self.refused_slots = refused_slots
        self.cancelled_slot = cancelled_slot
        self.cancelled_error: type[Exception] = RuntimeError

    def acquire_sync(self, profile: Any, *, slot: int = 0, **kwargs: Any) -> Any:
        """Refuse or cancel the configured slots; grant the rest."""
        if slot == self.cancelled_slot:
            raise self.cancelled_error("Remote workflow preparation was cancelled.")
        if slot in self.refused_slots:
            raise RuntimeError(f"Colab refused slot {slot}: too many sessions")
        return super().acquire_sync(profile, slot=slot, **kwargs)


def _prepare_mapped(
    extension_package: object,
    colab_scheduling_module: Any,
    remote_configurations_module: Any,
    service: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, tuple[str, ...]]]:
    """Plan one mapped component on a 4-instance pool against ``service``."""
    config = _colab_configuration(extension_package, instance_count=4)
    config_set = remote_configurations_module.RemoteConfigurationSet(
        configurations=(config,),
    )
    assignments = {"comp-mapped": _colab_assignment(extension_package, config)}
    lane_env_ids: dict[str, tuple[str, ...]] = {}
    leases = colab_scheduling_module.prepare_selected_colab_capacity(
        assignments=assignments,
        configuration_set=config_set,
        colab_service=service,
        mapped_component_ids={"comp-mapped"},
        mapped_lane_environment_ids=lane_env_ids,
    )
    return leases, assignments, lane_env_ids


def test_mapped_component_carries_on_with_the_runtimes_colab_grants(
    extension_package: object,
    colab_leases_module: Any,
    colab_scheduling_module: Any,
    remote_configurations_module: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Two refused slots out of four leave a two-runtime fan-out, not a failure."""
    service = _PartlyRefusingColabService(colab_leases_module, refused_slots={2, 3})

    with caplog.at_level("WARNING"):
        leases, assignments, lane_env_ids = _prepare_mapped(
            extension_package, colab_scheduling_module, remote_configurations_module, service
        )

    assert len(leases) == 2
    assert len(lane_env_ids["comp-mapped"]) == 2
    assert assignments["comp-mapped"].environment_id == lane_env_ids["comp-mapped"][0]
    messages = " ".join(record.getMessage() for record in caplog.records)
    assert "too many sessions" in messages
    assert "on 2 of 4 planned runtime(s)" in messages


def test_mapped_component_moves_off_a_refused_first_slot(
    extension_package: object,
    colab_leases_module: Any,
    colab_scheduling_module: Any,
    remote_configurations_module: Any,
) -> None:
    """When slot 0 is refused the component binds to the first runtime it did get."""
    service = _PartlyRefusingColabService(colab_leases_module, refused_slots={0})

    leases, assignments, lane_env_ids = _prepare_mapped(
        extension_package, colab_scheduling_module, remote_configurations_module, service
    )

    assert len(leases) == 3
    assert assignments["comp-mapped"].environment_id == lane_env_ids["comp-mapped"][0]
    assert assignments["comp-mapped"].environment_id in leases


def test_mapped_component_with_a_single_granted_runtime_runs_without_lanes(
    extension_package: object,
    colab_leases_module: Any,
    colab_scheduling_module: Any,
    remote_configurations_module: Any,
) -> None:
    """One granted runtime falls back to the ordinary single-runtime path."""
    service = _PartlyRefusingColabService(colab_leases_module, refused_slots={1, 2, 3})

    leases, assignments, lane_env_ids = _prepare_mapped(
        extension_package, colab_scheduling_module, remote_configurations_module, service
    )

    assert len(leases) == 1
    assert lane_env_ids == {}
    assert assignments["comp-mapped"].environment_id in leases


def test_mapped_component_fails_when_colab_grants_no_runtime(
    extension_package: object,
    colab_leases_module: Any,
    colab_scheduling_module: Any,
    remote_configurations_module: Any,
) -> None:
    """With every slot refused the prompt still fails with Colab's reason."""
    service = _PartlyRefusingColabService(colab_leases_module, refused_slots={0, 1, 2, 3})
    remote_plan_types_module = _mod(extension_package, "remote_plan_types")

    with pytest.raises(
        remote_plan_types_module.ModalPromptValidationError, match="too many sessions"
    ):
        _prepare_mapped(
            extension_package, colab_scheduling_module, remote_configurations_module, service
        )


def test_cancellation_during_multi_slot_acquisition_stops_preparation(
    extension_package: object,
    colab_leases_module: Any,
    colab_scheduling_module: Any,
    remote_configurations_module: Any,
) -> None:
    """A cancelled slot cancels the prompt instead of being treated as a refusal."""
    sync_engine_module = _mod(extension_package, "sync_engine")
    service = _PartlyRefusingColabService(
        colab_leases_module, refused_slots=set(), cancelled_slot=1
    )
    service.cancelled_error = sync_engine_module.SyncCancelledError

    with pytest.raises(sync_engine_module.SyncCancelledError):
        _prepare_mapped(
            extension_package, colab_scheduling_module, remote_configurations_module, service
        )


def test_prepare_selected_colab_capacity_caps_slots_by_known_item_count(
    extension_package: object,
    colab_leases_module: Any,
    colab_scheduling_module: Any,
    remote_configurations_module: Any,
) -> None:
    """When item count is known and smaller than instance_count, only min(N, items) slots are acquired."""
    config = _colab_configuration(extension_package, instance_count=4)
    config_set = remote_configurations_module.RemoteConfigurationSet(
        configurations=(config,),
    )
    assignments = {"comp-mapped": _colab_assignment(extension_package, config, slot_index=0)}
    service = _FakeColabService(colab_leases_module)
    lane_env_ids: dict[str, tuple[str, ...]] = {}

    leases = colab_scheduling_module.prepare_selected_colab_capacity(
        assignments=assignments,
        configuration_set=config_set,
        colab_service=service,
        mapped_component_ids={"comp-mapped"},
        mapped_item_counts={"comp-mapped": 2},
        mapped_lane_environment_ids=lane_env_ids,
    )

    assert len(leases) == 2
    assert sorted(slot for _, slot in service.acquired_slots) == [0, 1]
    assert len(lane_env_ids["comp-mapped"]) == 2


def test_prepare_selected_colab_capacity_keeps_single_slot_for_unmapped_component(
    extension_package: object,
    colab_leases_module: Any,
    colab_scheduling_module: Any,
    remote_configurations_module: Any,
) -> None:
    """An unmapped component still acquires only its single assigned slot."""
    config = _colab_configuration(extension_package, instance_count=4)
    config_set = remote_configurations_module.RemoteConfigurationSet(
        configurations=(config,),
    )
    assignments = {"comp-plain": _colab_assignment(extension_package, config, slot_index=0)}
    service = _FakeColabService(colab_leases_module)
    lane_env_ids: dict[str, tuple[str, ...]] = {}

    leases = colab_scheduling_module.prepare_selected_colab_capacity(
        assignments=assignments,
        configuration_set=config_set,
        colab_service=service,
        mapped_component_ids=set(),
        mapped_lane_environment_ids=lane_env_ids,
    )

    assert len(leases) == 1
    assert service.acquired_slots == [("colab-l4", 0)]
    assert lane_env_ids == {}


def test_mapped_lane_placements_contains_no_secrets_and_stamps_each_runtime(
    extension_package: object,
    colab_leases_module: Any,
    execution_environments_module: Any,
) -> None:
    """Per-lane placement dicts carry distinct session names and no credentials."""
    assignment_runtime_module = _mod(extension_package, "execution_assignment_runtime")
    remote_plan_types_module = _mod(extension_package, "remote_plan_types")

    config = _colab_configuration(extension_package, instance_count=2)
    service = _FakeColabService(colab_leases_module)
    lease0 = service.acquire_sync(config.profile, slot=0)
    lease1 = service.acquire_sync(config.profile, slot=1)
    assignment = execution_environments_module.ExecutionAssignment(
        environment_id=lease0.environment_id,
        provider=execution_environments_module.ExecutionProvider.COLAB,
        predicted_cost_usd=0.0,
        predicted_completion_seconds=60.0,
        configuration_id=config.configuration_id,
        capacity_slot_index=0,
    )
    plan = remote_plan_types_module.ComponentExecutionPlan(
        assignments={"comp": assignment},
        configurations_by_id={config.configuration_id: config},
        colab_leases_by_environment={
            lease0.environment_id: lease0,
            lease1.environment_id: lease1,
        },
        mapped_lane_environment_ids_by_component={
            "comp": (lease0.environment_id, lease1.environment_id)
        },
    )

    placements = assignment_runtime_module._mapped_lane_placements_for_component(
        execution_plan=plan,
        assignment=assignment,
        lane_environment_ids=(lease0.environment_id, lease1.environment_id),
        ssh_hosts_by_id={},
        vast_leases_by_environment={},
        colab_leases_by_environment=plan.colab_leases_by_environment,
    )

    assert len(placements) == 2
    assert [p["colab_session_name"] for p in placements] == [
        lease0.session_name,
        lease1.session_name,
    ]
    assert [p["execution_environment_id"] for p in placements] == [
        lease0.environment_id,
        lease1.environment_id,
    ]
    for placement in placements:
        for forbidden in ("token", "secret", "password", "email", "key"):
            assert not any(forbidden in k.lower() for k in placement)


def _mapped_subgraph_payload(
    extension_package: object,
    *,
    lane_count: int = 4,
    with_remote_session: bool = True,
) -> dict[str, Any]:
    """Build a minimal mapped subgraph payload with static and mapped nodes."""
    session_state_module = _mod(extension_package, "session_state")
    placements = [
        {
            "execution_provider": "colab",
            "execution_environment_id": f"colab:l4:comfy-slot-{idx}",
            "execution_worker_index": 0,
            "execution_location": f"Colab L4 (comfy-slot-{idx})",
            "colab_session_name": f"comfy-slot-{idx}",
        }
        for idx in range(lane_count)
    ]
    payload: dict[str, Any] = {
        "payload_kind": "subgraph",
        "component_id": "911:900__mapped",
        "component_node_ids": ["10", "20"],
        "execute_node_ids": ["10", "20"] if with_remote_session else ["20"],
        "subgraph_prompt": {
            "10": {"class_type": "StaticLoader", "inputs": {}},
            "20": {
                "class_type": "MappedWorker",
                "inputs": {
                    "model": ["10", 0],
                    "item": ["item_list", 0],
                },
            },
        },
        "boundary_inputs": [
            {
                "proxy_input_name": "item_list",
                "io_type": "STRING",
                "targets": [{"node_id": "20", "input_name": "item"}],
            }
        ],
        "boundary_outputs": [
            {
                "node_id": "20",
                "output_index": 0,
                "io_type": "STRING",
                "is_list": False,
            }
        ],
        "execution_provider": "colab",
        "execution_environment_id": placements[0]["execution_environment_id"],
        "colab_session_name": placements[0]["colab_session_name"],
        "mapped_lane_placements": placements if lane_count > 1 else [],
    }
    if with_remote_session:
        payload["remote_session"] = session_state_module.RemoteSessionHandle(
            session_id="sess-1",
            prompt_id="prompt-1",
            owner_component_id="911:900__mapped",
        ).to_payload()
        payload["clear_remote_session"] = True
        payload["static_phase"] = {
            "subgraph_prompt": {"10": {"class_type": "StaticLoader", "inputs": {}}},
            "execute_node_ids": ["10"],
            "boundary_inputs": [],
            "boundary_outputs": [],
        }
        payload["mapped_phase"] = {
            "subgraph_prompt": {
                "20": {
                    "class_type": "MappedWorker",
                    "inputs": {"item": ["item_list", 0]},
                }
            },
            "execute_node_ids": ["20"],
            "boundary_inputs": payload["boundary_inputs"],
            "boundary_outputs": payload["boundary_outputs"],
        }
    return payload


def test_provider_mapped_fan_out_distributes_32_items_across_4_runtimes_in_order(
    extension_package: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """32 items fan out across 4 Colab runtimes with per-lane seed, item, and cleanup."""
    _mod(extension_package, "remote.modal_app")
    mapped_execution_module = _mod(extension_package, "remote.mapped_execution")
    serialization_module = _mod(extension_package, "serialization")

    payload = _mapped_subgraph_payload(
        extension_package, lane_count=4, with_remote_session=True
    )
    items = [f"item-{idx}" for idx in range(32)]
    kwargs_bytes = serialization_module.serialize_node_inputs({"item_list": items})

    seeded_sessions: list[str] = []
    cleaned_sessions: list[str] = []
    item_sessions: dict[str, list[str]] = {}
    in_flight = 0
    max_in_flight = 0

    async def fake_invoker(phase_payload: dict[str, Any], phase_inputs: bytes) -> bytes:
        nonlocal in_flight, max_in_flight
        assert "mapped_lane_placements" not in phase_payload
        session = str(phase_payload["colab_session_name"])
        component_id = str(phase_payload.get("component_id", ""))
        if "::seed:" in component_id:
            seeded_sessions.append(session)
            await asyncio.sleep(0.005)
            return serialization_module.serialize_node_outputs(())
        if (
            "::cleanup:" in component_id
            or phase_payload.get("payload_kind") == "remote_session_cleanup"
        ):
            cleaned_sessions.append(session)
            return serialization_module.serialize_node_outputs(())
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            hydrated = serialization_module.deserialize_node_inputs(phase_inputs)
            value = str(hydrated["item_list"])
            item_sessions.setdefault(session, []).append(value)
            await asyncio.sleep(0.005)
            return serialization_module.serialize_node_outputs((f"done:{value}",))
        finally:
            in_flight -= 1

    monkeypatch.setattr(
        mapped_execution_module, "_local_processing_interrupted", lambda: False
    )

    response = asyncio.run(
        mapped_execution_module._invoke_implicitly_mapped_subgraph_async(
            payload,
            kwargs_bytes,
            invoker=fake_invoker,
        )
    )
    outputs = serialization_module.deserialize_node_outputs(response)

    assert list(outputs[0]) == [f"done:item-{idx}" for idx in range(32)]
    assert sorted(seeded_sessions) == [f"comfy-slot-{idx}" for idx in range(4)]
    assert sorted(cleaned_sessions) == [f"comfy-slot-{idx}" for idx in range(4)]
    assert set(item_sessions.keys()) == {f"comfy-slot-{idx}" for idx in range(4)}
    assert sum(len(v) for v in item_sessions.values()) == 32
    assert max_in_flight > 1


def test_provider_mapped_single_placement_stays_sequential(
    extension_package: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With only one placement, provider fan-out keeps parallelism=1."""
    _mod(extension_package, "remote.modal_app")
    mapped_execution_module = _mod(extension_package, "remote.mapped_execution")
    serialization_module = _mod(extension_package, "serialization")

    payload = _mapped_subgraph_payload(
        extension_package, lane_count=1, with_remote_session=False
    )
    kwargs_bytes = serialization_module.serialize_node_inputs(
        {"item_list": ["a", "b", "c"]}
    )
    in_flight = 0
    max_in_flight = 0

    async def fake_invoker(phase_payload: dict[str, Any], phase_inputs: bytes) -> bytes:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            hydrated = serialization_module.deserialize_node_inputs(phase_inputs)
            await asyncio.sleep(0.005)
            if "item_list" not in hydrated:
                return serialization_module.serialize_node_outputs(())
            return serialization_module.serialize_node_outputs((hydrated["item_list"],))
        finally:
            in_flight -= 1

    monkeypatch.setattr(
        mapped_execution_module, "_local_processing_interrupted", lambda: False
    )

    response = asyncio.run(
        mapped_execution_module._invoke_implicitly_mapped_subgraph_async(
            payload,
            kwargs_bytes,
            invoker=fake_invoker,
        )
    )
    outputs = serialization_module.deserialize_node_outputs(response)
    assert list(outputs[0]) == ["a", "b", "c"]
    assert max_in_flight == 1


def test_provider_mapped_failure_on_one_lane_stops_dispatch_and_surfaces_error(
    extension_package: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error on one provider lane cancels sibling lanes and propagates."""
    _mod(extension_package, "remote.modal_app")
    mapped_execution_module = _mod(extension_package, "remote.mapped_execution")
    serialization_module = _mod(extension_package, "serialization")

    payload = _mapped_subgraph_payload(
        extension_package, lane_count=3, with_remote_session=True
    )
    kwargs_bytes = serialization_module.serialize_node_inputs(
        {"item_list": [f"item-{idx}" for idx in range(12)]}
    )

    async def failing_invoker(phase_payload: dict[str, Any], phase_inputs: bytes) -> bytes:
        component_id = str(phase_payload.get("component_id", ""))
        if (
            "::seed:" in component_id
            or phase_payload.get("payload_kind") == "remote_session_cleanup"
        ):
            return serialization_module.serialize_node_outputs(())
        hydrated = serialization_module.deserialize_node_inputs(phase_inputs)
        if hydrated.get("item_list") == "item-2":
            raise RuntimeError("lane exploded on item-2")
        await asyncio.sleep(0.02)
        return serialization_module.serialize_node_outputs((hydrated["item_list"],))

    monkeypatch.setattr(
        mapped_execution_module, "_local_processing_interrupted", lambda: False
    )

    with pytest.raises(RuntimeError, match="lane exploded on item-2"):
        asyncio.run(
            mapped_execution_module._invoke_implicitly_mapped_subgraph_async(
                payload,
                kwargs_bytes,
                invoker=failing_invoker,
            )
        )


def test_provider_mapped_cancellation_stops_all_lanes_and_skips_cleanup(
    extension_package: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a multi-lane provider run cancels all lanes and skips cleanup."""
    _mod(extension_package, "remote.modal_app")
    mapped_execution_module = _mod(extension_package, "remote.mapped_execution")
    serialization_module = _mod(extension_package, "serialization")

    payload = _mapped_subgraph_payload(
        extension_package, lane_count=3, with_remote_session=True
    )
    kwargs_bytes = serialization_module.serialize_node_inputs(
        {"item_list": [f"item-{idx}" for idx in range(6)]}
    )
    started_items = asyncio.Event()
    cleanup_called = False

    async def slow_invoker(phase_payload: dict[str, Any], phase_inputs: bytes) -> bytes:
        nonlocal cleanup_called
        component_id = str(phase_payload.get("component_id", ""))
        if "::seed:" in component_id:
            return serialization_module.serialize_node_outputs(())
        if (
            "::cleanup:" in component_id
            or phase_payload.get("payload_kind") == "remote_session_cleanup"
        ):
            cleanup_called = True
            return serialization_module.serialize_node_outputs(())
        started_items.set()
        await asyncio.sleep(10.0)
        return serialization_module.serialize_node_outputs(("never",))

    monkeypatch.setattr(
        mapped_execution_module, "_local_processing_interrupted", lambda: False
    )

    async def run_and_cancel() -> None:
        task = asyncio.create_task(
            mapped_execution_module._invoke_implicitly_mapped_subgraph_async(
                payload,
                kwargs_bytes,
                invoker=slow_invoker,
            )
        )
        await started_items.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run_and_cancel())
    assert cleanup_called is False


def test_colab_lease_activity_held_per_runtime_during_multi_lane_execution(
    extension_package: object,
    colab_leases_module: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each lane runtime's lease is marked busy during execution and released after."""
    _mod(extension_package, "remote.modal_app")
    mapped_execution_module = _mod(extension_package, "remote.mapped_execution")
    serialization_module = _mod(extension_package, "serialization")

    registry = colab_leases_module.ColabLeaseRegistry(tmp_path / "colab-leases.json")
    manager = colab_leases_module.ColabLeaseManager(
        cli=object(),
        registry=registry,
        owner_id="owner-test",
        clock=lambda: 1000.0,
    )
    sessions = ["comfy-slot-0", "comfy-slot-1"]
    for slot, session_name in enumerate(sessions):
        registry.upsert(
            _make_colab_lease(
                colab_leases_module,
                session_name=session_name,
                profile_id="l4",
                profile_name="Colab L4",
                owner_id="owner-test",
                slot=slot,
            )
        )

    observed_busy: dict[str, int] = {}
    payload = _mapped_subgraph_payload(
        extension_package, lane_count=2, with_remote_session=False
    )
    kwargs_bytes = serialization_module.serialize_node_inputs(
        {"item_list": ["x", "y", "z", "w"]}
    )

    async def activity_tracking_invoker(
        phase_payload: dict[str, Any], phase_inputs: bytes
    ) -> bytes:
        session = str(phase_payload["colab_session_name"])
        active = manager.begin_activity(session)
        observed_busy[session] = max(
            observed_busy.get(session, 0), active.active_invocations
        )
        try:
            await asyncio.sleep(0.005)
            hydrated = serialization_module.deserialize_node_inputs(phase_inputs)
            if "item_list" not in hydrated:
                return serialization_module.serialize_node_outputs(())
            return serialization_module.serialize_node_outputs((hydrated["item_list"],))
        finally:
            manager.finish_activity(session)

    monkeypatch.setattr(
        mapped_execution_module, "_local_processing_interrupted", lambda: False
    )

    asyncio.run(
        mapped_execution_module._invoke_implicitly_mapped_subgraph_async(
            payload,
            kwargs_bytes,
            invoker=activity_tracking_invoker,
        )
    )

    for session_name in sessions:
        assert observed_busy[session_name] >= 1
        final_lease = registry.get(session_name)
        assert final_lease is not None
        assert final_lease.active_invocations == 0
