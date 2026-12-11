"""Tests for distributing Modal Map Input workloads across multiple remote configurations."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import importlib
from typing import Any, Mapping, Sequence

import pytest


def _mod(extension_package: Any, name: str) -> Any:
    """Import one submodule from the test package."""
    return importlib.import_module(f"{extension_package.__name__}.{name}")


def _gpu_capabilities(env_mod: Any, vram_gib: int = 24, ram_gib: int = 64) -> Any:
    """Return synthetic GPU capabilities for scheduler tests."""
    gib = 1024**3
    return env_mod.EnvironmentCapabilities(
        architecture="x86_64",
        operating_system="linux",
        cpu_count=16,
        gpus=(
            env_mod.GpuCapability(
                uuid="gpu-0",
                name="NVIDIA L40S",
                total_vram_bytes=vram_gib * gib,
                free_vram_bytes=vram_gib * gib,
            ),
        ),
        total_ram_bytes=ram_gib * gib,
        available_ram_bytes=ram_gib * gib,
        available_disk_bytes=200 * gib,
        docker_version="27.0.0",
        docker_rootless=False,
        nvidia_container_runtime=True,
    )


def _ssh_config(
    cfg_mod: Any,
    hosts_mod: Any,
    env_mod: Any,
    config_id: str,
    name: str,
    target: str,
) -> Any:
    """Return one synthetic SSH remote configuration."""
    return cfg_mod.SshRemoteConfiguration(
        configuration_id=config_id,
        display_name=name,
        host=hosts_mod.SshHostConfig(
            environment_id=config_id,
            display_name=name,
            ssh_target=target,
            maximum_workers=1,
            capabilities=_gpu_capabilities(env_mod, 24),
            health=env_mod.EnvironmentHealth.READY,
        ),
    )


def _modal_config(
    cfg_mod: Any,
    config_id: str = "modal-l40s",
    name: str = "Modal L40S",
    gpu_type: str = "L40S",
    instance_count: int = 2,
) -> Any:
    """Return one synthetic Modal remote configuration."""
    return cfg_mod.ModalRemoteConfiguration(
        configuration_id=config_id,
        display_name=name,
        gpu_type=gpu_type,
        instance_count=instance_count,
        cooldown=cfg_mod.ModalCooldownPolicy(),
    )


def _env_state(
    env_mod: Any,
    *,
    env_id: str,
    provider: Any,
    config_id: str,
    display_name: str,
    cost: float,
    vram_gib: int = 24,
    max_workers: int = 1,
) -> Any:
    """Return one synthetic scheduler candidate state."""
    return env_mod.EnvironmentSchedulingState(
        environment_id=env_id,
        provider=provider,
        enabled=True,
        health=env_mod.EnvironmentHealth.READY,
        cost_usd_per_second=cost,
        capabilities=_gpu_capabilities(env_mod, vram_gib),
        configuration_id=config_id,
        display_name=display_name,
        maximum_workers=max_workers,
    )


def test_plan_mapped_component_spreads_across_two_ssh_and_one_modal(
    extension_package: Any,
) -> None:
    """A mapped component should spread across all compatible SSH and Modal configs."""
    env_mod = _mod(extension_package, "execution_environments")
    cfg_mod = _mod(extension_package, "remote_configurations")
    hosts_mod = _mod(extension_package, "remote_hosts")
    sched_mod = _mod(extension_package, "execution_scheduling")

    ssh1 = _ssh_config(cfg_mod, hosts_mod, env_mod, "ssh-1", "Studio Box 1", "user@box1.local")
    ssh2 = _ssh_config(cfg_mod, hosts_mod, env_mod, "ssh-2", "Studio Box 2", "user@box2.local")
    modal_cfg = _modal_config(cfg_mod, "modal-l40s", "Modal L40S", "L40S", instance_count=2)
    configs_by_id = {
        ssh1.configuration_id: ssh1,
        ssh2.configuration_id: ssh2,
        modal_cfg.configuration_id: modal_cfg,
    }
    primary = env_mod.ExecutionAssignment(
        environment_id="ssh-1",
        provider=env_mod.ExecutionProvider.SSH_DOCKER,
        predicted_cost_usd=0.0,
        predicted_completion_seconds=60.0,
        configuration_id="ssh-1",
        capacity_slot_index=0,
    )
    envs = [
        _env_state(
            env_mod,
            env_id="ssh-1",
            provider=env_mod.ExecutionProvider.SSH_DOCKER,
            config_id="ssh-1",
            display_name="Studio Box 1",
            cost=0.0,
        ),
        _env_state(
            env_mod,
            env_id="ssh-2",
            provider=env_mod.ExecutionProvider.SSH_DOCKER,
            config_id="ssh-2",
            display_name="Studio Box 2",
            cost=0.0,
        ),
        _env_state(
            env_mod,
            env_id="modal:L40S",
            provider=env_mod.ExecutionProvider.MODAL,
            config_id="modal-l40s",
            display_name="Modal L40S",
            cost=0.0005,
            max_workers=2,
        ),
    ]
    requirements = env_mod.ComponentResourceRequirements(
        minimum_vram_bytes=16 * 1024**3,
        minimum_ram_bytes=16 * 1024**3,
        estimated_execution_seconds=60.0,
    )

    planned = sched_mod._plan_mapped_component_lane_assignments(
        assignments={"comp_1": primary},
        configurations_by_id=configs_by_id,
        environments_by_component={"comp_1": envs},
        requirements_by_component={"comp_1": requirements},
        mapped_component_ids={"comp_1"},
        mapped_item_counts={"comp_1": 16},
    )

    assert "comp_1" in planned
    lanes = planned["comp_1"]
    assert [(lane.provider, lane.configuration_id, lane.capacity_slot_index) for lane in lanes] == [
        (env_mod.ExecutionProvider.SSH_DOCKER, "ssh-1", 0),
        (env_mod.ExecutionProvider.SSH_DOCKER, "ssh-2", 0),
        (env_mod.ExecutionProvider.MODAL, "modal-l40s", 0),
        (env_mod.ExecutionProvider.MODAL, "modal-l40s", 1),
    ]


def test_plan_mapped_component_excludes_incompatible_configs_and_caps_by_items(
    extension_package: Any,
) -> None:
    """Incompatible configs are skipped, and total lanes are capped by known item count."""
    env_mod = _mod(extension_package, "execution_environments")
    cfg_mod = _mod(extension_package, "remote_configurations")
    hosts_mod = _mod(extension_package, "remote_hosts")
    sched_mod = _mod(extension_package, "execution_scheduling")

    ssh1 = _ssh_config(cfg_mod, hosts_mod, env_mod, "ssh-1", "Studio Box 1", "user@box1.local")
    ssh_small = _ssh_config(cfg_mod, hosts_mod, env_mod, "ssh-small", "Small Box", "user@small.local")
    modal_cfg = _modal_config(cfg_mod, "modal-l40s", "Modal L40S", "L40S", instance_count=4)
    configs_by_id = {
        ssh1.configuration_id: ssh1,
        ssh_small.configuration_id: ssh_small,
        modal_cfg.configuration_id: modal_cfg,
    }
    primary = env_mod.ExecutionAssignment(
        environment_id="ssh-1",
        provider=env_mod.ExecutionProvider.SSH_DOCKER,
        predicted_cost_usd=0.0,
        predicted_completion_seconds=60.0,
        configuration_id="ssh-1",
        capacity_slot_index=0,
    )
    envs = [
        _env_state(
            env_mod,
            env_id="ssh-1",
            provider=env_mod.ExecutionProvider.SSH_DOCKER,
            config_id="ssh-1",
            display_name="Studio Box 1",
            cost=0.0,
            vram_gib=24,
        ),
        _env_state(
            env_mod,
            env_id="ssh-small",
            provider=env_mod.ExecutionProvider.SSH_DOCKER,
            config_id="ssh-small",
            display_name="Small Box",
            cost=0.0,
            vram_gib=8,
        ),
        _env_state(
            env_mod,
            env_id="modal:L40S",
            provider=env_mod.ExecutionProvider.MODAL,
            config_id="modal-l40s",
            display_name="Modal L40S",
            cost=0.0005,
            vram_gib=48,
            max_workers=4,
        ),
    ]
    requirements = env_mod.ComponentResourceRequirements(
        minimum_vram_bytes=16 * 1024**3,
        minimum_ram_bytes=16 * 1024**3,
        estimated_execution_seconds=60.0,
    )

    planned = sched_mod._plan_mapped_component_lane_assignments(
        assignments={"comp_1": primary},
        configurations_by_id=configs_by_id,
        environments_by_component={"comp_1": envs},
        requirements_by_component={"comp_1": requirements},
        mapped_component_ids={"comp_1"},
        mapped_item_counts={"comp_1": 2},
    )

    lanes = planned["comp_1"]
    assert [(lane.configuration_id, lane.capacity_slot_index) for lane in lanes] == [
        ("ssh-1", 0),
        ("modal-l40s", 0),
    ]


def test_single_modal_configuration_keeps_native_modal_fan_out(
    extension_package: Any,
) -> None:
    """A single Modal configuration should not be converted to host-level lane placements."""
    env_mod = _mod(extension_package, "execution_environments")
    cfg_mod = _mod(extension_package, "remote_configurations")
    sched_mod = _mod(extension_package, "execution_scheduling")

    modal_cfg = _modal_config(cfg_mod, "modal-l40s", "Modal L40S", "L40S", instance_count=4)
    primary = env_mod.ExecutionAssignment(
        environment_id="modal:L40S",
        provider=env_mod.ExecutionProvider.MODAL,
        predicted_cost_usd=0.03,
        predicted_completion_seconds=60.0,
        configuration_id="modal-l40s",
        capacity_slot_index=0,
    )
    planned = sched_mod._plan_mapped_component_lane_assignments(
        assignments={"comp_1": primary},
        configurations_by_id={"modal-l40s": modal_cfg},
        environments_by_component={
            "comp_1": [
                _env_state(
                    env_mod,
                    env_id="modal:L40S",
                    provider=env_mod.ExecutionProvider.MODAL,
                    config_id="modal-l40s",
                    display_name="Modal L40S",
                    cost=0.0005,
                    max_workers=4,
                )
            ]
        },
        requirements_by_component={"comp_1": env_mod.ComponentResourceRequirements()},
        mapped_component_ids={"comp_1"},
        mapped_item_counts={"comp_1": 16},
    )
    assert planned == {}


def test_mapped_lane_placements_for_heterogeneous_assignments(
    extension_package: Any,
) -> None:
    """Per-lane placements should carry each lane's own provider and config metadata."""
    env_mod = _mod(extension_package, "execution_environments")
    cfg_mod = _mod(extension_package, "remote_configurations")
    hosts_mod = _mod(extension_package, "remote_hosts")
    runtime_mod = _mod(extension_package, "execution_assignment_runtime")
    plan_mod = _mod(extension_package, "remote_plan_types")

    ssh1 = _ssh_config(cfg_mod, hosts_mod, env_mod, "ssh-1", "Studio Box 1", "user@box1.local")
    ssh2 = _ssh_config(cfg_mod, hosts_mod, env_mod, "ssh-2", "Studio Box 2", "user@box2.local")
    modal_cfg = _modal_config(cfg_mod, "modal-l40s", "Modal L40S", "L40S", instance_count=1)
    lanes = (
        env_mod.ExecutionAssignment(
            environment_id="ssh-1",
            provider=env_mod.ExecutionProvider.SSH_DOCKER,
            predicted_cost_usd=0.0,
            predicted_completion_seconds=60.0,
            configuration_id="ssh-1",
            capacity_slot_index=0,
        ),
        env_mod.ExecutionAssignment(
            environment_id="ssh-2",
            provider=env_mod.ExecutionProvider.SSH_DOCKER,
            predicted_cost_usd=0.0,
            predicted_completion_seconds=60.0,
            configuration_id="ssh-2",
            capacity_slot_index=0,
        ),
        env_mod.ExecutionAssignment(
            environment_id="modal:L40S",
            provider=env_mod.ExecutionProvider.MODAL,
            predicted_cost_usd=0.03,
            predicted_completion_seconds=60.0,
            configuration_id="modal-l40s",
            capacity_slot_index=0,
        ),
    )
    plan = plan_mod.ComponentExecutionPlan(
        assignments={"comp_1": lanes[0]},
        configurations_by_id={
            "ssh-1": ssh1,
            "ssh-2": ssh2,
            "modal-l40s": modal_cfg,
        },
        ssh_hosts_by_id={"ssh-1": ssh1.host, "ssh-2": ssh2.host},
        mapped_lane_assignments_by_component={"comp_1": lanes},
    )

    placements = runtime_mod._mapped_lane_placements_for_component(
        execution_plan=plan,
        assignment=lanes[0],
        lane_environment_ids=tuple(lane.environment_id for lane in lanes),
        ssh_hosts_by_id=plan.ssh_hosts_by_id,
        vast_leases_by_environment={},
        colab_leases_by_environment={},
        lane_assignments=lanes,
    )

    assert len(placements) == 3
    assert placements[0]["execution_provider"] == "ssh_docker"
    assert placements[0]["execution_environment_id"] == "ssh-1"
    assert "ssh_host_config" in placements[0]
    assert placements[1]["execution_provider"] == "ssh_docker"
    assert placements[1]["execution_environment_id"] == "ssh-2"
    assert placements[2]["execution_provider"] == "modal"
    assert placements[2]["execution_environment_id"] == "modal:L40S"
    assert placements[2]["modal_gpu"] == "L40S"
    assert "ssh_host_config" not in placements[2]


def test_apply_lane_placement_strips_stale_provider_fields(
    extension_package: Any,
) -> None:
    """Routing an SSH-primary payload to a Modal lane must not leak ssh_host_config."""
    mapped_mod = _mod(extension_package, "remote.mapped_execution")
    ssh_payload = {
        "component_id": "comp_1",
        "execution_provider": "ssh_docker",
        "execution_environment_id": "ssh-1",
        "ssh_host_config": {"ssh_target": "user@box1.local"},
        "mapped_lane_placements": [{"execution_provider": "modal"}],
    }
    modal_placement = {
        "execution_provider": "modal",
        "execution_environment_id": "modal:L40S",
        "modal_gpu": "L40S",
    }
    routed = mapped_mod._apply_lane_placement(ssh_payload, modal_placement)
    assert routed["execution_provider"] == "modal"
    assert routed["modal_gpu"] == "L40S"
    assert "ssh_host_config" not in routed
    assert "mapped_lane_placements" not in routed


def test_replica_lane_placements_deduplicates_shared_environment_ids(
    remote_executor_router_module: Any,
) -> None:
    """Run-once replication runs once per distinct environment, not once per Modal lane."""
    payload = {
        "execution_provider": "ssh_docker",
        "execution_environment_id": "ssh-1",
        "remote_session": {"session_id": "sess-1"},
        "mapped_lane_placements": [
            {"execution_provider": "ssh_docker", "execution_environment_id": "ssh-1"},
            {"execution_provider": "ssh_docker", "execution_environment_id": "ssh-2"},
            {
                "execution_provider": "modal",
                "execution_environment_id": "modal:L40S",
                "execution_worker_index": 0,
            },
            {
                "execution_provider": "modal",
                "execution_environment_id": "modal:L40S",
                "execution_worker_index": 1,
            },
        ],
    }
    replicas = remote_executor_router_module._replica_lane_placements(payload)
    assert [r["execution_environment_id"] for r in replicas] == ["ssh-2", "modal:L40S"]


def test_bridge_key_matches_across_heterogeneous_modal_and_colab_replicas(
    extension_package: Any,
    remote_executor_router_module: Any,
) -> None:
    """Run-once bridge keys must match between primary and replica across providers."""
    session_mod = _mod(extension_package, "session_state")
    primary = {
        "component_id": "911:900",
        "execution_provider": "colab",
        "execution_environment_id": "colab-0",
        "colab_session_name": "sess-0",
        "modal_gpu": "L40S",
        "modal_max_containers": 4,
        "remote_session": {"session_id": "s1"},
        "subgraph_prompt": {"1": {"class_type": "Dummy", "inputs": {}}},
    }
    replica = remote_executor_router_module._replica_payload(
        primary,
        {
            "execution_provider": "colab",
            "execution_environment_id": "colab-1",
            "colab_session_name": "sess-1",
        },
    )
    key_primary = session_mod.stable_session_bridge_key(
        producer_payload=primary,
        producer_inputs={},
        node_id="1",
        output_index=0,
    )
    key_replica = session_mod.stable_session_bridge_key(
        producer_payload=replica,
        producer_inputs={},
        node_id="1",
        output_index=0,
    )
    assert key_primary == key_replica


def test_router_fans_out_mapped_items_across_ssh_and_modal_lanes(
    extension_package: Any,
    remote_executor_router_module: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Router should dispatch mapped items across heterogeneous SSH and Modal lanes."""
    ser_mod = _mod(extension_package, "serialization")
    modal_app_mod = _mod(extension_package, "remote.modal_app")
    ssh_seen: list[tuple[str, Any]] = []
    modal_seen: list[tuple[str, Any]] = []

    @dataclass
    class _FakeSshClient:
        async def execute_payload_async(
            self,
            payload: Mapping[str, Any],
            kwargs: Mapping[str, Any],
        ) -> Sequence[Any]:
            env_id = str(payload["execution_environment_id"])
            assert "modal_gpu" not in payload
            ssh_seen.append((env_id, kwargs["remote_input_0"]))
            await asyncio.sleep(0.01)
            return (f"{env_id}:{kwargs['remote_input_0']}",)

    async def _fake_modal_invoke(
        payload: dict[str, Any],
        kwargs_payload: bytes,
        *,
        allow_implicit_mapping: bool = True,
    ) -> bytes:
        assert allow_implicit_mapping is False
        assert "ssh_host_config" not in payload
        inputs = ser_mod.deserialize_node_inputs(kwargs_payload)
        env_id = str(payload["execution_environment_id"])
        modal_seen.append((env_id, inputs["remote_input_0"]))
        await asyncio.sleep(0.01)
        return ser_mod.serialize_node_outputs((f"{env_id}:{inputs['remote_input_0']}",))

    monkeypatch.setattr(modal_app_mod, "invoke_remote_engine_async", _fake_modal_invoke)

    router = remote_executor_router_module.RemoteExecutorRouterClient()
    fake_ssh = _FakeSshClient()

    def _client_for_payload(payload: Mapping[str, Any]) -> Any:
        if payload.get("execution_provider") == "modal":
            return remote_executor_router_module.ModalRemoteExecutorClient()
        return fake_ssh

    monkeypatch.setattr(router, "_client_for_payload", _client_for_payload)
    monkeypatch.setattr(router, "_record_success", lambda *_args, **_kwargs: None)

    payload = {
        "payload_kind": "subgraph",
        "component_id": "comp_1",
        "execution_provider": "modal",
        "execution_environment_id": "modal:L40S",
        "modal_gpu": "L40S",
        "mapped_input": "remote_input_0",
        "mapped_inputs": [{"proxy_input_name": "remote_input_0", "label": "seed"}],
        "boundary_inputs": [
            {"proxy_input_name": "remote_input_0", "node_id": "1", "input_name": "seed"}
        ],
        "boundary_outputs": [{"node_id": "1", "output_index": 0}],
        "component_node_ids": ["1"],
        "execute_node_ids": ["1"],
        "subgraph_prompt": {"1": {"class_type": "Dummy", "inputs": {}}},
        "mapped_lane_placements": [
            {
                "execution_provider": "modal",
                "execution_environment_id": "modal:L40S",
                "modal_gpu": "L40S",
                "execution_worker_index": 0,
            },
            {
                "execution_provider": "ssh_docker",
                "execution_environment_id": "ssh-1",
                "ssh_host_config": {"ssh_target": "user@box1.local"},
                "execution_worker_index": 0,
            },
            {
                "execution_provider": "ssh_docker",
                "execution_environment_id": "ssh-2",
                "ssh_host_config": {"ssh_target": "user@box2.local"},
                "execution_worker_index": 0,
            },
        ],
    }
    kwargs = {"remote_input_0": [10, 20, 30, 40, 50, 60]}

    assert remote_executor_router_module._requires_provider_mapped_fan_out(
        remote_executor_router_module.ModalRemoteExecutorClient(), payload, kwargs
    )

    outputs = asyncio.run(router.execute_payload_async(payload, kwargs))
    assert len(outputs) == 1
    results = list(outputs[0])
    assert len(results) == 6
    assert [int(item.rsplit(":", 1)[1]) for item in results] == [10, 20, 30, 40, 50, 60]
    assert len(modal_seen) >= 1
    assert any(env == "ssh-1" for env, _ in ssh_seen)
    assert any(env == "ssh-2" for env, _ in ssh_seen)
