"""Deterministic graphs and an offline ComfyUI/Modal execution fixture."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from itertools import combinations, product
import logging
import random
from threading import Lock
from typing import Any
from uuid import uuid4

import pytest

logger = logging.getLogger(__name__)
Prompt = dict[str, dict[str, Any]]


def node(kind: str, **inputs: Any) -> dict[str, Any]:
    """Build one queued prompt entry."""
    return {"class_type": f"Differential{kind}", "inputs": inputs}


class Add:
    """Add two scalar inputs using ComfyUI's normal list mapping."""

    RETURN_TYPES = ("INT",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Declare two scalar values."""
        return {"required": {"a": ("INT",), "b": ("INT",)}}

    def run(self, a: int, b: int) -> tuple[int]:
        """Return their sum."""
        return (a + b,)


class ProduceList:
    """Produce a list with a configurable length, including zero."""

    RETURN_TYPES = ("INT",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Declare the requested list length."""
        return {"required": {"count": ("INT",)}}

    def run(self, count: int) -> tuple[list[int]]:
        """Return distinct values in a predictable order."""
        return (list(range(1, count + 1)),)


class Fold:
    """Consume a whole ComfyUI list and preserve order in its fingerprint."""

    INPUT_IS_LIST = True
    RETURN_TYPES = ("INT",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Declare a scheduler list of scalar values."""
        return {"required": {"values": ("INT",)}}

    def run(self, values: list[int]) -> tuple[int]:
        """Encode the ordered list as a single integer."""
        return (sum(value * 10**index for index, value in enumerate(values)),)


class Save:
    """Record outputs by original node ID without saving real images."""

    OUTPUT_NODE = True
    RETURN_TYPES = ()
    FUNCTION = "run"
    observed: dict[str, list[int]] = {}

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Request the value and the original node identity."""
        return {"required": {"value": ("INT",)}, "hidden": {"identity": "UNIQUE_ID"}}

    def run(self, value: int, identity: str) -> tuple[()]:
        """Capture every execution of this output node."""
        self.observed.setdefault(identity, []).append(value)
        return ()


@dataclass(frozen=True)
class RuntimeValue:
    """Represent a native runtime object with no transport codec."""

    value: int


class LoadRuntime:
    """Produce an opaque model fixture."""

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Declare a scalar seed."""
        return {"required": {"value": ("INT",)}}

    def run(self, value: int) -> tuple[RuntimeValue]:
        """Wrap the scalar in a model-shaped value."""
        return (RuntimeValue(value),)


class KSampler:
    """Produce a one-pixel latent and count actual sampler execution."""

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "run"
    calls = 0

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Accept a model and a nullable bias."""
        return {"required": {"model": ("MODEL",)}, "optional": {"bias": ("*",)}}

    def run(self, model: RuntimeValue, bias: int | None = None) -> tuple[dict[str, Any]]:
        """Return a deterministic CPU latent."""
        import torch

        type(self).calls += 1
        return ({"samples": torch.full((1, 4, 1, 1), float(model.value + (bias or 0)))},)


class Decode:
    """Read the deterministic scalar from a latent fixture."""

    RETURN_TYPES = ("INT",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Declare a latent input."""
        return {"required": {"latent": ("LATENT",)}}

    def run(self, latent: dict[str, Any]) -> tuple[int]:
        """Recover the first channel."""
        return (int(latent["samples"][0, 0, 0, 0]),)


class LoadCustom:
    """Return a non-transportable runtime value and a scalar control value."""

    RETURN_TYPES = ("DIFFERENTIAL_RUNTIME", "INT")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Declare a scalar initial value."""
        return {"required": {"value": ("INT",)}}

    def run(self, value: int) -> tuple[RuntimeValue, int]:
        """Return the runtime object and its observable scalar."""
        return RuntimeValue(value), value


class UseCustom:
    """Read a custom runtime value after a local dependency finishes."""

    RETURN_TYPES = ("INT",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Declare both the runtime value and the control input."""
        return {"required": {"runtime": ("DIFFERENTIAL_RUNTIME",), "bias": ("INT",)}}

    def run(self, runtime: RuntimeValue, bias: int) -> tuple[int]:
        """Combine both dependencies."""
        return (runtime.value + bias,)


class Image:
    """Produce a tiny RGB or RGBA image with different per-item dimensions."""

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Declare a scalar that controls shape and pixel value."""
        return {"required": {"index": ("INT",)}}

    def run(self, index: int) -> tuple[Any]:
        """Return one CPU image batch."""
        import torch

        return (torch.full((1, index + 1, 2, 3 + index % 2), index / 8),)


class InspectImages:
    """Fingerprint a scheduler list of heterogeneous image tensors."""

    INPUT_IS_LIST = True
    RETURN_TYPES = ("INT",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Declare an image-list input."""
        return {"required": {"images": ("IMAGE",)}}

    def run(self, images: list[Any]) -> tuple[list[int]]:
        """Compare shape, channels, and pixel values for every image."""
        return ([image.shape[1] * 100 + image.shape[-1] * 10 + int(image.mean() * 8)
                 for image in images],)


class ReadFixture:
    """Open a synchronized file directly beneath ComfyUI's models directory."""

    RETURN_TYPES = ("INT",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        """Declare a fixed miniature fixture with no filename widget."""
        return {"required": {}}

    def run(self) -> tuple[int]:
        """Read the same file from local and remote model trees."""
        import folder_paths

        return (int((Path(folder_paths.models_dir) / "differential" / "value.txt").read_text()),)


def placements(ids: Iterable[str], *, exhaustive: bool) -> list[frozenset[str]]:
    """Generate deterministic assignments with every Boolean pair represented."""
    keys = tuple(ids)
    masks = {0, (1 << len(keys)) - 1}
    for index in range(len(keys)):
        masks.update((1 << index, ((1 << len(keys)) - 1) ^ (1 << index)))
    if exhaustive and len(keys) <= 8:
        masks.update(range(1 << len(keys)))
    elif exhaustive:
        rng = random.Random(20261201)
        for first, second in combinations(range(len(keys)), 2):
            for left, right in product((0, 1), repeat=2):
                base = rng.randrange(1 << len(keys)) & ~((1 << first) | (1 << second))
                masks.add(base | (left << first) | (right << second))
    return [
        frozenset(key for index, key in enumerate(keys) if mask & (1 << index))
        for mask in sorted(masks)
    ]


@dataclass
class Harness:
    """Run the original or rewritten graph through the real ComfyUI scheduler."""

    execution: Any
    server_type: type
    nodes: Any
    rewrite: Any
    node_cache: dict[str, Any]
    bridge_records: dict[str, Any]
    rewrite_settings: Any = None
    worker_models: Path | None = None
    dispatches: list[dict[str, Any]] = field(default_factory=list)

    def run(
        self, prompt: Prompt, remote: frozenset[str] = frozenset(), *, reuse_cache: bool = False
    ) -> dict[str, list[int]]:
        """Execute one fresh prompt and return its observed output values."""
        if not reuse_cache:
            self.node_cache.clear()
        Save.observed.clear()
        self.dispatches.clear()
        self.bridge_records.clear()
        queued = deepcopy(prompt)
        if remote:
            workflow = {
                "nodes": [
                    {"id": key, "properties": {"is_modal_remote": True}}
                    for key in sorted(remote)
                ]
            }
            queued, summary = self.rewrite(
                queued, workflow, nodes_module=self.nodes, settings=self.rewrite_settings
            )
            assert remote <= set(summary.remote_node_ids), summary.remote_node_ids
        outputs = [
            key for key, entry in queued.items()
            if getattr(self.nodes.NODE_CLASS_MAPPINGS[entry["class_type"]], "OUTPUT_NODE", False)
        ]
        executor = self.execution.PromptExecutor(
            self.server_type(), cache_args={"ram": 0, "ram_inactive": 0}
        )
        executor.execute(queued, uuid4().hex, execute_outputs=outputs)
        assert executor.success, executor.status_messages
        if remote:
            assert self.dispatches, f"No worker invocation for {sorted(remote)}"
        return deepcopy(Save.observed)


def install_worker_transport(
    monkeypatch: pytest.MonkeyPatch,
    harness: Harness,
    remote_modal_app_module: Any,
    mapped_execution_module: Any,
) -> None:
    """Install serialized worker calls with independent live state per invocation."""
    import cloud_mapped_execution as mapped
    import cloud_prompt_execution as worker
    import cloud_session_bridge as bridges
    import folder_paths
    from session_state import InMemoryRemoteSessionStore

    dispatch_lock = Lock()

    def check_event(event: dict[str, Any]) -> None:
        """Surface worker errors even when ComfyUI records them as status events."""
        assert event.get("phase") not in {"execution_error", "execution_interrupted"}, event

    @contextmanager
    def recycled_worker(payload: dict[str, Any]) -> Iterator[None]:
        """Keep durable stores intact while replacing live worker state."""
        with dispatch_lock, pytest.MonkeyPatch.context() as worker_patch:
            worker_patch.setattr(bridges, "_REMOTE_SESSION_STORE", InMemoryRemoteSessionStore())
            worker.clear_warm_caches()
            bridges.clear_warm_caches()
            harness.dispatches.append(deepcopy(payload))
            if harness.worker_models is not None:
                worker_patch.setattr(folder_paths, "models_dir", str(harness.worker_models))
            yield

    def dispatch(payload: dict[str, Any], inputs: bytes) -> bytes:
        """Round-trip a component through the same byte protocol as the cloud."""
        with recycled_worker(payload):
            return worker.execute_subgraph_locally(payload, inputs, status_callback=check_event)

    def dispatch_mapped(payload: dict[str, Any], inputs: dict[str, Any]) -> tuple[Any, ...]:
        """Run the explicit mapped payload through cloud phase execution."""
        with recycled_worker(payload):
            return mapped._execute_mapped_subgraph_payload(payload, inputs, None, check_event)

    monkeypatch.setattr(mapped_execution_module, "_execute_mapped_subgraph_payload", dispatch_mapped)
    monkeypatch.setattr(remote_modal_app_module, "execute_subgraph_locally", dispatch)


@pytest.fixture
def differential_harness(
    monkeypatch: pytest.MonkeyPatch,
    modal_cloud_module: Any,
    prompt_interception_module: Any,
    host_session_bridge_module: Any,
    mapped_execution_module: Any,
    modal_executor_module: Any,
    proxy_payloads_module: Any,
) -> Iterator[Harness]:
    """Route serialized proxy invocations into the real offline cloud worker."""
    import importlib
    import socket
    import sys
    from collections import OrderedDict
    import execution
    import nodes
    import cloud_prompt_execution as worker
    import cloud_runtime_context as runtime
    import cloud_comfy_bootstrap as bootstrap
    import durable_state
    from conftest import PACKAGE_NAME, _comfyui_root
    import cloud_session_bridge as bridges
    from cloud_prompt_server_shims import _NullPromptServer

    def deny_network(*args: Any, **kwargs: Any) -> None:
        """Fail the test immediately on any attempted external connection."""
        raise AssertionError("Differential workflows must execute offline")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    monkeypatch.setitem(sys.modules, "modal", None)
    remote_modal_app_module = importlib.import_module(f"{PACKAGE_NAME}.remote.modal_app")
    monkeypatch.setattr(remote_modal_app_module, "modal", None)
    monkeypatch.setattr(proxy_payloads_module, "_PROXY_EXECUTION_CONTEXTS", {})
    monkeypatch.setattr(proxy_payloads_module, "_PROXY_EXECUTION_CONTEXTS_BY_PROMPT", OrderedDict())
    monkeypatch.setattr(proxy_payloads_module, "_MODAL_MAP_WARMUP_CONTEXTS", {})
    monkeypatch.setattr(worker, "_PROMPT_EXECUTOR_STATES", {})
    for name in ("get_input_data", "DynamicPrompt"):
        monkeypatch.setattr(execution, name, getattr(execution, name))

    def use_registered_nodes(root: Path | None) -> None:
        """Keep worker startup offline and use the fixture's node registry."""
        assert root is None

    monkeypatch.setattr(worker, "_ensure_comfy_runtime_initialized", use_registered_nodes)
    monkeypatch.setattr(bootstrap, "_active_comfyui_root", _comfyui_root)
    bridge_records: dict[str, Any] = {}
    objects: dict[str, bytes] = {}

    class ObjectStore:
        """Hold content-addressed durable bridge objects across worker recycling."""

        def put(self, namespace: str, payload: bytes) -> Any:
            """Store bytes and return a wire-compatible reference."""
            digest = sha256(payload).hexdigest()
            path = f"{namespace}/{digest}"
            objects[path] = payload
            return durable_state.DurableObjectRef(path, digest, len(payload))

        def get(self, ref: Any) -> bytes:
            """Read an object using its durable reference."""
            return objects[ref.object_path]

    object_store = ObjectStore()
    monkeypatch.setattr(bridges, "_durable_object_store", lambda: object_store)
    node_cache: dict[str, Any] = {}
    monkeypatch.setattr(runtime, "_RUNTIME_STORES", runtime.CloudRuntimeStores(
        session_bridge_cache=bridge_records,
        node_output_cache=node_cache, invocation_records={}, interrupt_flags={},
    ))

    def load_host_bridge(key: str) -> Any:
        """Read the same durable record through the host's decoder."""
        return host_session_bridge_module.RemoteSessionBridgeRecord.from_payload(bridge_records[key])

    monkeypatch.setattr(host_session_bridge_module, "_load_local_materialization_bridge_record", load_host_bridge)
    monkeypatch.setattr(nodes, "NODE_CLASS_MAPPINGS", nodes.NODE_CLASS_MAPPINGS.copy())
    monkeypatch.setattr(nodes, "NODE_DISPLAY_NAME_MAPPINGS", nodes.NODE_DISPLAY_NAME_MAPPINGS.copy())
    fixture_nodes = (
        Add, ProduceList, Fold, Save, LoadRuntime, KSampler, Decode,
        ReadFixture, LoadCustom, UseCustom, Image, InspectImages,
    )
    for cls in fixture_nodes:
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, f"Differential{cls.__name__}", cls)

    for name in ("ModalMapInput", "ModalInputChannel"):
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, name, getattr(modal_executor_module, name))

    harness = Harness(
        execution, _NullPromptServer, nodes, prompt_interception_module.rewrite_prompt_for_modal,
        node_cache, bridge_records,
    )

    install_worker_transport(monkeypatch, harness, remote_modal_app_module, mapped_execution_module)
    yield harness
    bridges.clear_warm_caches()
