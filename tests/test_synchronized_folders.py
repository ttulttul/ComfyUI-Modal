"""Tests for the Synchronize Folder configuration and its remote materialization."""

from __future__ import annotations

import hashlib
import importlib
import os
from pathlib import Path
from typing import Any

import pytest

from conftest import PACKAGE_NAME


def _package_module(name: str) -> Any:
    """Import one extension module under the test package identity."""
    return importlib.import_module(f"{PACKAGE_NAME}.{name}")


def _configured_prompt(module: Any, *folder_inputs: str) -> dict[str, Any]:
    """Return a prompt with one Modal pool and the given Synchronize Folder nodes."""
    prompt: dict[str, Any] = {
        "10": {
            "class_type": module.MODAL_REMOTE_CONFIGURATION_NODE_ID,
            "inputs": {"configuration_name": "modal", "gpu_type": "L4"},
        }
    }
    configurator_inputs = {"configuration_0": ["10", 0]}
    for index, folder_path in enumerate(folder_inputs, start=1):
        node_id = str(20 + index)
        prompt[node_id] = {
            "class_type": module.SYNCHRONIZE_FOLDER_CONFIGURATION_NODE_ID,
            "inputs": {"folder_path": folder_path},
        }
        configurator_inputs[f"configuration_{index}"] = [node_id, 0]
    prompt["99"] = {
        "class_type": module.REMOTE_EXECUTION_CONFIGURATOR_NODE_ID,
        "inputs": configurator_inputs,
    }
    return prompt


def test_synchronize_folder_node_connects_to_the_configurator(
    remote_configuration_nodes_module: Any,
) -> None:
    """The node is named Synchronize Folder and emits a REMOTE_CONFIGURATION."""
    module = remote_configuration_nodes_module
    schema = module.SynchronizeFolder.define_schema()

    assert schema.display_name == "Synchronize Folder"
    assert schema.node_id == module.SYNCHRONIZE_FOLDER_CONFIGURATION_NODE_ID
    assert [output.io_type for output in schema.outputs] == [
        module.REMOTE_CONFIGURATION_IO_TYPE
    ]
    assert [item.id for item in schema.inputs] == ["folder_path"]
    assert module.SYNCHRONIZE_FOLDER_CONFIGURATION_NODE_ID in (
        module.REMOTE_CONFIGURATION_NODE_IDS
    )


def test_compiler_collects_synchronized_folders_without_capacity(
    remote_configuration_nodes_module: Any,
) -> None:
    """Folders join the configuration set but contribute no execution capacity."""
    module = remote_configuration_nodes_module

    configuration_set = module.compile_remote_configuration_set(
        _configured_prompt(module, " models/Nudenet/ ", "./models\\extra")
    )

    assert configuration_set is not None
    assert len(configuration_set.capacity_configurations) == 1
    assert [folder.folder_path for folder in configuration_set.synchronized_folders] == [
        "models/Nudenet",
        "models/extra",
    ]
    assert configuration_set.synchronized_folders[0].to_safe_dict() == {
        "configuration_id": "21",
        "display_name": "folder:models/Nudenet/",
        "configuration_kind": "synchronized_folder",
        "folder_path": "models/Nudenet",
    }


@pytest.mark.parametrize(
    "folder_path",
    ["", "/", "/etc", "~/models", "../models", "models/../custom_nodes", "C:/models"],
)
def test_compiler_rejects_folders_outside_the_comfyui_tree(
    remote_configuration_nodes_module: Any,
    folder_path: str,
) -> None:
    """Absolute, home-relative, drive, and dot-segment paths are refused."""
    module = remote_configuration_nodes_module

    with pytest.raises(ValueError):
        module.compile_remote_configuration_set(_configured_prompt(module, folder_path))


def test_compiler_rejects_the_same_folder_twice(
    remote_configuration_nodes_module: Any,
) -> None:
    """Two nodes naming one folder are ambiguous and rejected."""
    module = remote_configuration_nodes_module

    with pytest.raises(ValueError, match="only one Synchronize Folder"):
        module.compile_remote_configuration_set(
            _configured_prompt(module, "models/Nudenet", "models/Nudenet/")
        )


def _write(path: Path, content: bytes) -> Path:
    """Create one file with its parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_folder_listing_includes_nested_files_and_skips_hidden_entries(
    tmp_path: Path,
    extension_package: object,
) -> None:
    """Everything beneath the folder is listed except dot-files and dot-folders."""
    module = _package_module("synchronized_folders")
    _write(tmp_path / "models/Nudenet/nudenet.onnx", b"onnx")
    _write(tmp_path / "models/Nudenet/labels/classes.txt", b"labels")
    _write(tmp_path / "models/Nudenet/.DS_Store", b"junk")
    _write(tmp_path / "models/Nudenet/.cache/blob", b"junk")

    files = module.list_synchronized_folder_files(tmp_path, "models/Nudenet")

    assert [relative for relative, _ in files] == [
        "models/Nudenet/labels/classes.txt",
        "models/Nudenet/nudenet.onnx",
    ]


def test_folder_listing_rejects_a_missing_folder(
    tmp_path: Path,
    extension_package: object,
) -> None:
    """A typo in the folder path fails loudly at queue time."""
    module = _package_module("synchronized_folders")

    with pytest.raises(FileNotFoundError, match="models/Nudnet"):
        module.list_synchronized_folder_files(tmp_path, "models/Nudnet")


class _RecordingSyncEngine:
    """Sync-engine double that content-addresses files and records uploads."""

    def __init__(self, already_uploaded: set[str] | None = None) -> None:
        """Track which content hashes count as already present remotely."""
        self.already_uploaded = already_uploaded or set()
        self.synced_paths: list[Path] = []

    def sync_file(self, local_path: Path, remote_folder: str = "/assets", **_: Any) -> Any:
        """Return a SyncedAsset for one local file."""
        sync_protocols = _package_module("sync_protocols")
        self.synced_paths.append(local_path)
        sha256 = hashlib.sha256(local_path.read_bytes()).hexdigest()
        return sync_protocols.SyncedAsset(
            local_path=local_path,
            remote_path=f"{remote_folder}/{sha256}_{local_path.name}",
            sha256=sha256,
            uploaded=sha256 not in self.already_uploaded,
        )


def test_sync_builds_a_manifest_and_reports_new_uploads(
    tmp_path: Path,
    extension_package: object,
) -> None:
    """Each file maps its ComfyUI-relative path to its content-addressed copy."""
    module = _package_module("synchronized_folders")
    _write(tmp_path / "models/Nudenet/nudenet.onnx", b"onnx")
    _write(tmp_path / "models/Nudenet/labels.txt", b"labels")
    known_sha = hashlib.sha256(b"labels").hexdigest()
    engine = _RecordingSyncEngine(already_uploaded={known_sha})

    synchronized = module.sync_synchronized_folders(
        engine, comfyui_root=tmp_path, folder_paths=["models/Nudenet"]
    )

    onnx_sha = hashlib.sha256(b"onnx").hexdigest()
    assert module.synchronized_files_payload(synchronized) == [
        {
            "relative_path": "models/Nudenet/labels.txt",
            "remote_path": f"/assets/{known_sha}_labels.txt",
        },
        {
            "relative_path": "models/Nudenet/nudenet.onnx",
            "remote_path": f"/assets/{onnx_sha}_nudenet.onnx",
        },
    ]
    assert module.uploaded_synchronized_paths(synchronized) == [
        f"/assets/{onnx_sha}_nudenet.onnx"
    ]


def test_environment_folder_sync_reports_missing_folders_as_validation_errors(
    tmp_path: Path,
    extension_package: object,
) -> None:
    """Queue-time preparation surfaces a bad folder path as a prompt validation error."""
    interception = _package_module("prompt_interception")
    plan_types = _package_module("remote_plan_types")

    with pytest.raises(plan_types.ModalPromptValidationError, match="models/Nope"):
        interception._sync_environment_folders(
            sync_engine=_RecordingSyncEngine(),
            synchronized_folders=("models/Nope",),
            comfyui_root=tmp_path,
            status_callback=None,
        )
    assert (
        interception._sync_environment_folders(
            sync_engine=_RecordingSyncEngine(),
            synchronized_folders=(),
            comfyui_root=tmp_path,
            status_callback=None,
        )
        == ()
    )


def test_mapped_phase_payloads_carry_the_synchronized_manifest(
    extension_package: object,
) -> None:
    """Per-phase payloads built from a component keep the folder manifest."""
    mapped_execution = _package_module("remote.mapped_execution")
    manifest = [{"relative_path": "models/Nudenet/a.onnx", "remote_path": "/assets/x"}]

    shared = mapped_execution._shared_subgraph_payload_fields(
        {"synchronized_files": manifest}
    )

    assert shared["synchronized_files"] == manifest
    assert "synchronized_files" not in mapped_execution._shared_subgraph_payload_fields(
        {}
    )


@pytest.fixture
def cloud_files_module(modal_cloud_module: Any, tmp_path: Path, monkeypatch: Any) -> Any:
    """Return the flat cloud module with its ComfyUI root and storage redirected."""
    module = importlib.import_module("cloud_synchronized_files")
    comfyui_root = tmp_path / "comfyui_src"
    comfyui_root.mkdir()
    storage_root = tmp_path / "volume"
    monkeypatch.setattr(module, "_active_comfyui_root", lambda: comfyui_root)
    monkeypatch.setattr(
        module,
        "_resolve_runtime_asset_path",
        lambda value: str(storage_root / value.lstrip("/")),
    )
    module.test_comfyui_root = comfyui_root
    module.test_storage_root = storage_root
    return module


def test_worker_links_synchronized_files_into_the_comfyui_tree(
    cloud_files_module: Any,
) -> None:
    """The NudeNet model appears at models/Nudenet/nudenet.onnx on the worker."""
    module = cloud_files_module
    stored = _write(module.test_storage_root / "assets/abc_nudenet.onnx", b"onnx")
    payload = {
        "synchronized_files": [
            {
                "relative_path": "models/Nudenet/nudenet.onnx",
                "remote_path": "/assets/abc_nudenet.onnx",
            }
        ]
    }

    assert module.materialize_synchronized_files(payload) == 1
    linked = module.test_comfyui_root / "models/Nudenet/nudenet.onnx"
    assert linked.is_symlink()
    assert Path(os.readlink(linked)) == stored
    assert linked.read_bytes() == b"onnx"
    assert module.materialize_synchronized_files(payload) == 0


def test_worker_relinks_changed_content_but_keeps_real_files(
    cloud_files_module: Any,
) -> None:
    """A new content hash replaces an old link; an image-provided file is untouched."""
    module = cloud_files_module
    _write(module.test_storage_root / "assets/old_model.onnx", b"old")
    new_copy = _write(module.test_storage_root / "assets/new_model.onnx", b"new")
    _write(module.test_storage_root / "assets/x_keep.txt", b"synced")
    real_file = _write(module.test_comfyui_root / "models/keep.txt", b"baked-in")

    def payload(remote_path: str) -> dict[str, Any]:
        """Return a two-entry manifest using `remote_path` for the model."""
        return {
            "synchronized_files": [
                {"relative_path": "models/model.onnx", "remote_path": remote_path},
                {"relative_path": "models/keep.txt", "remote_path": "/assets/x_keep.txt"},
            ]
        }

    module.materialize_synchronized_files(payload("/assets/old_model.onnx"))
    assert module.materialize_synchronized_files(payload("/assets/new_model.onnx")) == 1

    assert Path(os.readlink(module.test_comfyui_root / "models/model.onnx")) == new_copy
    assert not real_file.is_symlink()
    assert real_file.read_bytes() == b"baked-in"


@pytest.mark.parametrize(
    "relative_path",
    ["../escape.onnx", "/root/escape.onnx", "models/../../escape.onnx", ""],
)
def test_worker_rejects_manifest_paths_that_escape_the_root(
    cloud_files_module: Any,
    relative_path: str,
) -> None:
    """Manifest entries can never write outside the ComfyUI root."""
    payload = {
        "synchronized_files": [
            {"relative_path": relative_path, "remote_path": "/assets/abc_x.onnx"}
        ]
    }

    with pytest.raises(ValueError):
        cloud_files_module.materialize_synchronized_files(payload)


def test_worker_reports_a_missing_stored_copy(cloud_files_module: Any) -> None:
    """A manifest entry whose stored copy is absent fails before execution."""
    payload = {
        "synchronized_files": [
            {"relative_path": "models/Nudenet/nudenet.onnx", "remote_path": "/assets/gone"}
        ]
    }

    with pytest.raises(FileNotFoundError, match="models/Nudenet/nudenet.onnx"):
        cloud_files_module.materialize_synchronized_files(payload)


def test_volume_reload_considers_synchronized_files(modal_cloud_module: Any) -> None:
    """Synchronized copies count as payload volume paths for reload and read-through."""
    volume_reload = importlib.import_module("cloud_volume_reload")
    settings = importlib.import_module("settings").get_settings()
    payload = {
        "subgraph_prompt": {},
        "synchronized_files": [
            {"relative_path": "models/Nudenet/a.onnx", "remote_path": "/assets/abc_a.onnx"}
        ],
    }

    assert volume_reload._payload_volume_paths(payload) == {
        Path(settings.remote_storage_root.rstrip("/")) / "assets/abc_a.onnx"
    }


def test_component_payloads_carry_the_synchronized_manifest(
    extension_package: object,
) -> None:
    """The payload builder adds the manifest only when folders were synchronized."""
    building = _package_module("prompt_payload_building")
    manifest = ({"relative_path": "models/Nudenet/a.onnx", "remote_path": "/assets/x"},)

    def context(synchronized_files: tuple[dict[str, str], ...]) -> Any:
        """Return a minimal payload build context."""
        return building._PayloadBuildContext(
            component_prompt={},
            signature_prompt={},
            prompt_id="prompt",
            extra_data=None,
            settings=None,
            requires_volume_reload=False,
            volume_reload_marker=None,
            custom_nodes_bundle_path=None,
            uploaded_volume_paths=[],
            terminate_container_on_error=True,
            nodes_module=None,
            synchronized_files=synchronized_files,
        )

    with_manifest: dict[str, Any] = {}
    without_manifest: dict[str, Any] = {}
    building._attach_synchronized_files(with_manifest, context(manifest))
    building._attach_synchronized_files(without_manifest, context(()))

    assert with_manifest == {"synchronized_files": [dict(manifest[0])]}
    assert without_manifest == {}


def test_node_selected_files(tmp_path: Path, monkeypatch: Any, extension_package: object) -> None:
    """Two nodes using faces from one collection upload it once."""
    import sys
    from types import SimpleNamespace

    module = _package_module("synchronized_folders")
    source = tmp_path / "Collection.ttc"
    source.write_bytes(b"collection")

    def files(inputs: dict[str, str]) -> dict[str, Path]:
        """Return the selected face's remote destination."""
        return {f"models/fonts/{inputs['font']}.ttc": source}

    node = SimpleNamespace(MODAL_SYNC_FILES=files)
    monkeypatch.setitem(sys.modules, "nodes", SimpleNamespace(NODE_CLASS_MAPPINGS={"Overlay": node}))
    engine = _RecordingSyncEngine()
    prompt = [{"class_type": "Overlay", "inputs": {"font": font}}
              for font in ("Regular", "Bold", "Regular")]
    result = module.sync_node_files(engine, [*prompt, {"class_type": "Unrelated"}])
    assert engine.synced_paths == [source]
    assert [item.relative_path for item in result] == ["models/fonts/Regular.ttc", "models/fonts/Bold.ttc"]
    with pytest.raises(ValueError, match="destination"):
        module.sync_node_files(engine, [{"class_type": "Overlay", "inputs": {"font": "../../bad"}}])
