"""Tests for delivering multi-item ComfyUI list boundary inputs to remote nodes."""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any

import pytest

from conftest import PACKAGE_NAME


class _ListConsumer:
    """Minimal V1 node that consumes whole lists, like SaveImageTextDataSetToFolder."""

    INPUT_IS_LIST = True
    RETURN_TYPES = ()
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Declare one IMAGE list input, one STRING list input, and one widget."""
        return {
            "required": {
                "images": ("IMAGE",),
                "texts": ("STRING", {"forceInput": True}),
                "folder_name": ("STRING", {"default": "out"}),
            }
        }


@pytest.fixture
def list_inputs_module(modal_cloud_module: Any) -> Any:
    """Return the flat-imported cloud list-input module used by the cloud runtime."""
    return importlib.import_module("cloud_list_inputs")


@pytest.fixture
def execution_module(modal_cloud_module: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Return ComfyUI's real execution module, stubbing the sampler-only torchsde import."""
    monkeypatch.setitem(sys.modules, "torchsde", types.ModuleType("torchsde"))
    return modal_cloud_module._load_execution_module()


def test_wrapped_get_input_data_delivers_list_marker_as_scheduler_list(
    list_inputs_module: Any,
    execution_module: Any,
) -> None:
    """A list marker must reach an INPUT_IS_LIST node as the items, not as `[[items]]`."""
    get_input_data = list_inputs_module._wrap_get_input_data(
        execution_module.get_input_data
    )
    images = ["image-0", "image-1", "image-2"]
    inputs = {
        "images": list_inputs_module.ComfyListInput(images),
        "texts": list_inputs_module.ComfyListInput(["a", "b", "c"]),
        "folder_name": "redressed",
    }

    input_data_all = get_input_data(inputs, _ListConsumer, "564")[0]

    assert input_data_all["images"] == images
    assert input_data_all["texts"] == ["a", "b", "c"]
    assert input_data_all["folder_name"] == ["redressed"]


def test_wrapped_get_input_data_does_not_mistake_two_item_lists_for_links(
    list_inputs_module: Any,
    execution_module: Any,
) -> None:
    """A two-item `[str, int]` list looks like a ComfyUI link and must still be data."""
    get_input_data = list_inputs_module._wrap_get_input_data(
        execution_module.get_input_data
    )
    inputs = {
        "images": list_inputs_module.ComfyListInput(["5", 0]),
        "texts": "only",
        "folder_name": "out",
    }

    input_data_all, missing_keys = get_input_data(inputs, _ListConsumer, "564")[:2]

    assert input_data_all["images"] == ["5", 0]
    assert "images" not in missing_keys


def test_unwrapped_get_input_data_reproduces_the_nested_list_bug(
    execution_module: Any,
) -> None:
    """Document why the wrapper exists: ComfyUI wraps every constant once more."""
    inputs = {"images": ["image-0", "image-1"], "texts": "t", "folder_name": "out"}

    input_data_all = execution_module.get_input_data(inputs, _ListConsumer, "564")[0]

    assert input_data_all["images"] == [["image-0", "image-1"]]


def test_install_list_input_expansion_is_idempotent(
    list_inputs_module: Any,
) -> None:
    """Installing twice must not stack wrappers."""

    def original(inputs: Any, *args: Any, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Stand-in for ComfyUI get_input_data."""
        return ({name: [value] for name, value in inputs.items()}, {})

    class FakeExecution:
        """Execution-module stand-in exposing get_input_data."""

        get_input_data = staticmethod(original)

    list_inputs_module.install_list_input_expansion(FakeExecution)
    first_wrapper = FakeExecution.get_input_data
    list_inputs_module.install_list_input_expansion(FakeExecution)

    assert FakeExecution.get_input_data is first_wrapper
    assert first_wrapper({"x": list_inputs_module.ComfyListInput([1, 2])})[0] == {
        "x": [1, 2]
    }


def _boundary_spec() -> list[dict[str, Any]]:
    """Return one IMAGE boundary input feeding node 564."""
    return [
        {
            "proxy_input_name": "remote_input_0",
            "io_type": "IMAGE",
            "targets": [{"node_id": "564", "input_name": "images"}],
        }
    ]


def test_apply_boundary_inputs_marks_recorded_multi_item_lists(
    modal_cloud_module: Any,
    list_inputs_module: Any,
) -> None:
    """A boundary input recorded as a 3-item list is injected as a list marker."""
    prompt = {"564": {"class_type": "SaveImageTextDataSetToFolder", "inputs": {}}}

    modal_cloud_module._apply_boundary_inputs(
        prompt,
        _boundary_spec(),
        {"remote_input_0": ["a", "b", "c"]},
        comfy_list_input_counts={"remote_input_0": 3},
    )

    injected = prompt["564"]["inputs"]["images"]
    assert isinstance(injected, list_inputs_module.ComfyListInput)
    assert list(injected) == ["a", "b", "c"]


@pytest.mark.parametrize(
    ("value", "counts"),
    [
        (["a", "b", "c"], None),
        (["a", "b"], {"remote_input_0": 3}),
        ("single", {"remote_input_0": 3}),
    ],
)
def test_apply_boundary_inputs_leaves_unrecorded_or_mismatched_values_plain(
    modal_cloud_module: Any,
    list_inputs_module: Any,
    value: Any,
    counts: dict[str, int] | None,
) -> None:
    """Only values matching their recorded item count become list markers."""
    prompt = {"564": {"class_type": "SaveImageTextDataSetToFolder", "inputs": {}}}

    modal_cloud_module._apply_boundary_inputs(
        prompt,
        _boundary_spec(),
        {"remote_input_0": value},
        comfy_list_input_counts=counts,
    )

    injected = prompt["564"]["inputs"]["images"]
    assert not isinstance(injected, list_inputs_module.ComfyListInput)
    assert injected == value


def test_proxy_records_only_multi_item_list_inputs(extension_package: object) -> None:
    """The INPUT_IS_LIST proxy records inputs holding more than one scheduler item."""
    proxy_payloads = importlib.import_module(f"{PACKAGE_NAME}.proxy_payloads")
    payload = {"component_id": "564"}
    kwargs = {
        "remote_input_0": ["image-0", "image-1", "image-2"],
        "remote_input_1": ["only-text"],
        "remote_input_2": "scalar",
    }

    attached = proxy_payloads._attach_comfy_list_input_counts(payload, kwargs)

    assert attached["comfy_list_input_counts"] == {"remote_input_0": 3}
    assert "comfy_list_input_counts" not in payload
    assert proxy_payloads._attach_comfy_list_input_counts(payload, {"x": [1]}) is payload


def test_mapped_item_and_static_payloads_drop_list_input_counts(
    extension_package: object,
) -> None:
    """Per-item payloads carry single items, so the whole-list record must not follow."""
    mapped_execution = importlib.import_module(
        f"{PACKAGE_NAME}.remote.mapped_execution"
    )
    payload = {
        "component_id": "564",
        "payload_kind": "subgraph",
        "subgraph_prompt": {},
        "boundary_inputs": [],
        "boundary_outputs": [],
        "comfy_list_input_counts": {"remote_input_0": 3},
    }

    item_payload = mapped_execution._build_mapped_item_payload(payload, 0, 0)
    static_payload = mapped_execution._build_static_mapped_payload(payload)

    assert "comfy_list_input_counts" not in item_payload
    assert "comfy_list_input_counts" not in static_payload
    assert payload["comfy_list_input_counts"] == {"remote_input_0": 3}
