"""Exercise model staging from queue rewrite through provider dispatch."""

from __future__ import annotations

import asyncio
import importlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from api_intercept_test_support import (
    _FakeLocalStringSinkNode,
    _FakeModalMapInputNode,
    _FakePromptListNode,
    _FakeRemoteStringEchoNode,
    _FakeTextNode,
)
from conftest import PACKAGE_NAME


def _module(name: str) -> Any:
    """Return a module under the extension's test identity."""
    return importlib.import_module(f"{PACKAGE_NAME}.{name}")


def _rewrite(mapped: bool, engine: Any) -> Any:
    """Link a local filename producer to a remote loader, optionally through a map."""
    nodes = SimpleNamespace(
        NODE_CLASS_MAPPINGS={
            "Names": _FakePromptListNode if mapped else _FakeTextNode,
            "ModalMapInput": _FakeModalMapInputNode,
            "Loader": _FakeRemoteStringEchoNode,
            "Sink": _FakeLocalStringSinkNode,
        },
        NODE_DISPLAY_NAME_MAPPINGS={},
    )
    prompt = {
        "1": {"class_type": "Names", "inputs": {}},
        "3": {
            "class_type": "Loader",
            "inputs": {"unet_name": ["2" if mapped else "1", 0]},
        },
        "4": {"class_type": "Sink", "inputs": {"text": ["3", 0]}},
    }
    if mapped:
        prompt["2"] = {"class_type": "ModalMapInput", "inputs": {"value": ["1", 0]}}
    rewritten, _ = _module("api_intercept").rewrite_prompt_for_modal(
        prompt=prompt,
        workflow={
            "nodes": [
                {"id": int(key), "properties": {"is_modal_remote": key == "3"}}
                for key in prompt
            ]
        },
        sync_engine=engine,
        settings=engine.settings,
        nodes_module=nodes,
        extra_data={"prompt_id": "models"},
    )
    return _module("proxy_payloads")._rehydrate_proxy_payload(
        rewritten["3"]["inputs"]["original_node_data"],
        unique_id="3",
        prompt_id="models",
    )


@pytest.mark.parametrize("mapped", [False, True])
def test_linked_model_dispatch(
    mapped: bool,
    sync_engine_module: Any,
    settings_module: Any,
    remote_executor_router_module: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mirror and worker receive the correct files without changing list semantics."""
    import folder_paths

    settings = replace(
        settings_module.get_settings(),
        local_storage_root=tmp_path / "mirror",
        sync_custom_nodes=False,
        execution_mode="local",
    )
    engine = sync_engine_module.ModalAssetSyncEngine.from_environment(settings)
    names = ["nested/a.safetensors", "b.gguf"]
    for category in ("diffusion_models", "checkpoints"):
        root = tmp_path / category
        (root / "nested").mkdir(parents=True)
        monkeypatch.setitem(
            folder_paths.folder_names_and_paths, category, ([str(root)], set())
        )
        for name in names:
            (root / name).write_bytes(category.encode())
    payload = _rewrite(mapped, engine)
    assert payload["payload_kind"] == ("mapped_subgraph" if mapped else "subgraph")
    worker = _module("cloud_synchronized_files")
    monkeypatch.setattr(worker, "_active_comfyui_root", lambda: tmp_path / "worker")
    monkeypatch.setattr(worker, "_resolve_runtime_asset_path", engine.volume._resolve)
    router = remote_executor_router_module.RemoteExecutorRouterClient()
    client = remote_executor_router_module.ModalRemoteExecutorClient()
    send = Mock(return_value=())
    monkeypatch.setattr(client, "execute_payload", send)
    monkeypatch.setattr(client, "execute_payload_async", send)
    monkeypatch.setattr(router, "_client_for_payload", lambda _: client)
    monkeypatch.setattr(router, "_record_success", lambda *_: None)
    inputs = {"remote_input_0": names + names if mapped else names[0]}
    if mapped:
        asyncio.run(router.execute_payload_async(payload, inputs))
    else:
        router.execute_payload(payload, inputs)
    staged, actual_inputs = send.call_args.args
    assert inputs == actual_inputs
    assert len(staged["synchronized_files"]) == (2 if mapped else 1)
    assert staged["requires_volume_reload"]
    assert worker.materialize_synchronized_files(staged) == (2 if mapped else 1)
    for name in names if mapped else names[:1]:
        assert (
            tmp_path / "worker/models/diffusion_models" / name
        ).read_bytes() == b"diffusion_models"
    _module("environment_readiness").finish_prompt_readiness("models")
    assert _module("boundary_models").stage_boundary_models(payload, inputs) is payload


def test_model_stores_follow_environment_and_ignore_text(
    extension_package: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Per-lane uploads are deduplicated and unrelated inputs remain private."""
    import folder_paths

    module = _module("boundary_models")
    readiness = _module("environment_readiness")
    name = "sample.safetensors"
    (tmp_path / name).write_bytes(b"weights")
    monkeypatch.setitem(
        folder_paths.folder_names_and_paths, "clip_vision", ([str(tmp_path)], set())
    )
    engines = {
        key: SimpleNamespace(
            remote_activity=None,
            sync_file=Mock(
                return_value=SimpleNamespace(
                    remote_path=f"/assets/{key}", uploaded=False
                )
            ),
        )
        for key in ("a", "b")
    }
    stores = module.PromptModelStores()
    stores.register("lanes")
    for key, engine in engines.items():
        stores.add(key, engine)
    payload = {
        "prompt_id": "lanes",
        "execution_environment_id": "a",
        "subgraph_prompt": {"1": {"class_type": "CLIPVisionLoader"}},
        "boundary_inputs": [
            {
                "proxy_input_name": "x",
                "targets": [{"node_id": "1", "input_name": "clip_name"}],
            },
            {
                "proxy_input_name": "y",
                "targets": [{"node_id": "2", "input_name": "text"}],
            },
        ],
        "synchronized_files": [
            {"relative_path": "models/other", "remote_path": "/assets/other"}
        ],
    }
    try:
        assert module.stage_boundary_models(payload, {"y": name}) is payload
        for key in ("a", "a", "b"):
            staged = module.stage_boundary_models(
                {**payload, "execution_environment_id": key}, {"x": [name, name]}
            )
            assert staged["synchronized_files"] == [
                *payload["synchronized_files"],
                {
                    "relative_path": f"models/clip_vision/{name}",
                    "remote_path": f"/assets/{key}",
                },
            ]
        for engine in engines.values():
            engine.sync_file.assert_called_once_with(tmp_path / name)
        with pytest.raises(FileNotFoundError):
            module.stage_boundary_models(payload, {"x": "missing.safetensors"})
        with pytest.raises(ValueError):
            module.stage_boundary_models(payload, {"x": "../sample.safetensors"})
    finally:
        readiness.cancel_prompt_readiness("lanes")
    assert module.stage_boundary_models(payload, {"x": name}) is payload


def test_host_split_stages_only_the_assigned_item(
    remote_executor_router_module: Any,
    remote_modal_app_module: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each dispatch must use the selected lane's storage after splitting."""
    import folder_paths
    from test_remote_executor_router import (
        _RecordingProviderClient,
        _ssh_mapped_text_payload,
    )

    payload = _ssh_mapped_text_payload()
    payload["boundary_inputs"][0]["targets"][0]["input_name"] = "unet_name"
    payload["subgraph_prompt"]["5"]["class_type"] = "UNETLoader"
    payload["subgraph_prompt"]["5"]["inputs"] = {"unet_name": ["remote_input_0", 0]}
    payload["mapped_lane_placements"] = [
        {"execution_provider": "ssh_docker", "execution_environment_id": key}
        for key in ("a", "b")
    ]
    names = ["one.safetensors", "two.safetensors", "three.safetensors"]
    for name in names:
        (tmp_path / name).write_bytes(b"weights")
    monkeypatch.setitem(
        folder_paths.folder_names_and_paths,
        "diffusion_models",
        ([str(tmp_path)], set()),
    )
    stores = _module("boundary_models").PromptModelStores()
    for key in ("a", "b"):
        asset = SimpleNamespace(remote_path=f"/{key}", uploaded=True)
        stores.add(
            key,
            SimpleNamespace(remote_activity=None, sync_file=Mock(return_value=asset)),
        )
    stores.register(payload["prompt_id"])
    client = _RecordingProviderClient()
    router = remote_executor_router_module.RemoteExecutorRouterClient()
    monkeypatch.setattr(router, "_client_for_payload", lambda _: client)
    monkeypatch.setattr(router, "_record_success", lambda *_: None)
    try:
        asyncio.run(
            router.execute_payload_async(
                payload, {"remote_input_0": names, "static_input_0": ["ref"]}
            )
        )
    finally:
        _module("environment_readiness").finish_prompt_readiness(payload["prompt_id"])
    items = [(p, k) for p, k in client.calls if p.get("map_item_index") is not None]
    assert len(items) == len(names)
    for item, inputs in items:
        assert item["synchronized_files"] == [
            {
                "relative_path": f"models/diffusion_models/{inputs['remote_input_0']}",
                "remote_path": f"/{item['execution_environment_id']}",
            }
        ]
