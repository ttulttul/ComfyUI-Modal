"""Bridges carrying custom runtime objects rebuild from their producer, not a replay."""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any

import pytest

_MANIFEST = [
    {"relative_path": "models/Nudenet/nudenet.onnx", "remote_path": "/assets/abc_nudenet.onnx"}
]


@pytest.fixture
def bridge_module(modal_cloud_module: Any) -> Any:
    """Return the flat cloud session-bridge module used inside Modal workers."""
    return importlib.import_module("cloud_session_bridge")


def _node_class(*return_types: str) -> type:
    """Return a stand-in ComfyUI node class with the given outputs."""
    return type("FakeNode", (), {"RETURN_TYPES": tuple(return_types)})


@pytest.fixture
def registered_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register sampler-named classes the way a loaded ComfyUI runtime would."""
    monkeypatch.setitem(
        sys.modules,
        "nodes",
        types.SimpleNamespace(
            NODE_CLASS_MAPPINGS={
                "KSampler": _node_class("LATENT"),
                "SamplerCustomAdvanced": _node_class("LATENT", "LATENT"),
                "KSamplerSelect": _node_class("SAMPLER"),
                "SamplerEulerAncestral": _node_class("SAMPLER"),
                "VAEDecode": _node_class("IMAGE"),
            }
        ),
    )


def _nudenet_producer_payload() -> dict[str, Any]:
    """Return a producer component like the failing workflow's component 530:6."""
    return {
        "component_id": "530:6",
        "execute_node_ids": ["530:6", "530:9", "559:547:557"],
        "custom_nodes_bundle": "/custom_nodes/bundle.zip",
        "synchronized_files": _MANIFEST,
        "subgraph_prompt": {
            "530:6": {
                "class_type": "NudenetModelLoader",
                "inputs": {"model": "nudenet.onnx"},
            },
            "530:9": {
                "class_type": "FilterdLabel",
                "inputs": {"model": ["530:6", 0]},
            },
            "559:547:557": {
                "class_type": "KSamplerSelect",
                "inputs": {"sampler_name": "euler"},
            },
        },
    }


def test_custom_runtime_object_from_a_literal_loader_gets_a_single_node_plan(
    bridge_module: Any,
) -> None:
    """A NudeNet model bridge rebuilds by re-running only the loader, with its files."""
    record = bridge_module._build_remote_session_bridge_record(
        payload=_nudenet_producer_payload(),
        hydrated_inputs={},
        node_id="530:6",
        output_index=0,
        io_type="NUDENET_MODEL",
        output_value=object(),
    )

    assert record.recovery_kind is bridge_module.RemoteSessionBridgeRecoveryKind.SINGLE_NODE_PLAN
    assert record.rehydration_plan == {
        "kind": "single_node_output",
        "node_data": {
            "class_type": "NudenetModelLoader",
            "custom_nodes_bundle": "/custom_nodes/bundle.zip",
            "synchronized_files": _MANIFEST,
        },
        "node_inputs": {"model": "nudenet.onnx"},
    }


def test_custom_runtime_object_with_linked_inputs_gets_a_subgraph_plan(
    bridge_module: Any,
    registered_nodes: None,
) -> None:
    """A linked custom object rebuilds from its own closure, not the whole component."""
    record = bridge_module._build_remote_session_bridge_record(
        payload=_nudenet_producer_payload(),
        hydrated_inputs={},
        node_id="530:9",
        output_index=0,
        io_type="NUDENET_FILTER",
        output_value=object(),
    )

    assert record.recovery_kind is bridge_module.RemoteSessionBridgeRecoveryKind.SUBGRAPH_PLAN
    plan_payload = record.rehydration_plan["payload"]
    assert sorted(plan_payload["subgraph_prompt"]) == ["530:6", "530:9"]
    assert plan_payload["execute_node_ids"] == ["530:9"]
    assert plan_payload["synchronized_files"] == _MANIFEST


def test_serializable_outputs_still_use_serialized_restore(bridge_module: Any) -> None:
    """Transport-safe values keep the cheaper serialized-output recovery."""
    record = bridge_module._build_remote_session_bridge_record(
        payload=_nudenet_producer_payload(),
        hydrated_inputs={},
        node_id="530:9",
        output_index=0,
        io_type="STRING",
        output_value="labels",
    )

    assert record.recovery_kind is bridge_module.RemoteSessionBridgeRecoveryKind.SERIALIZED_OUTPUT


@pytest.mark.parametrize(
    ("class_type", "is_sampling"),
    [
        ("KSampler", True),
        ("SamplerCustomAdvanced", True),
        ("KSamplerSelect", False),
        ("SamplerEulerAncestral", False),
        ("VAEDecode", False),
        ("UnregisteredSampler", True),
    ],
)
def test_sampling_detection_requires_a_latent_output(
    bridge_module: Any,
    registered_nodes: None,
    class_type: str,
    is_sampling: bool,
) -> None:
    """Sampler-object helpers are setup; only LATENT-producing samplers count as sampling."""
    assert bridge_module._is_sampling_class_type(class_type) is is_sampling


def test_sampler_select_does_not_block_producer_replay(
    bridge_module: Any,
    registered_nodes: None,
) -> None:
    """Regression: KSamplerSelect in the producer made the guard refuse a cheap replay."""
    record = bridge_module.RemoteSessionBridgeRecord(
        bridge_key="RSB_nudenet",
        node_id="530:6",
        output_index=0,
        producer_payload=_nudenet_producer_payload(),
        producer_inputs={},
    )

    assert bridge_module._bridge_record_replays_sampling_node(record) is False


def test_real_sampler_still_blocks_producer_replay(
    bridge_module: Any,
    registered_nodes: None,
) -> None:
    """A producer whose closure denoises must still never be silently re-run."""
    payload = _nudenet_producer_payload()
    payload["subgraph_prompt"]["559:547:557"] = {
        "class_type": "KSampler",
        "inputs": {"seed": 1},
    }
    record = bridge_module.RemoteSessionBridgeRecord(
        bridge_key="RSB_sampled",
        node_id="530:6",
        output_index=0,
        producer_payload=payload,
        producer_inputs={},
    )

    assert bridge_module._bridge_record_replays_sampling_node(record) is True
