"""Stage model filenames that become available only at proxy execution time."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if __package__:
    from .remote_protocol import SYNCHRONIZED_FILES_PAYLOAD_KEY
    from .sync_custom_nodes import MODEL_FILE_EXTENSIONS
    from .synchronized_folders import SynchronizedFile, uploaded_synchronized_paths
else:
    from remote_protocol import SYNCHRONIZED_FILES_PAYLOAD_KEY
    from sync_custom_nodes import MODEL_FILE_EXTENSIONS
    from synchronized_folders import SynchronizedFile, uploaded_synchronized_paths

if TYPE_CHECKING:
    from .sync_engine import ModalAssetSyncEngine

logger = logging.getLogger(__name__)

_MODEL_INPUTS = {
    "unet_name": "diffusion_models",
    "diffusion_model": "diffusion_models",
    "diffusion_model_name": "diffusion_models",
    "ckpt_name": "checkpoints",
    "lora_name": "loras",
    "vae_name": "vae",
    "clip_name": "text_encoders",
    **{f"clip_name{i}": "text_encoders" for i in range(1, 5)},
    "clip_vision_name": "clip_vision",
    "control_net_name": "controlnet",
    "style_model_name": "style_models",
    "gligen_name": "gligen",
}


@dataclass
class _ModelStore:
    """Serialize uploads sharing a backend and reuse files within a prompt."""

    engine: ModalAssetSyncEngine
    files: dict[str, SynchronizedFile] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def stage(self, category: str, name: str) -> SynchronizedFile:
        """Resolve a model only in the folder expected by its consumer."""
        import folder_paths

        destination = f"models/{category}/{name}"
        with self.lock:
            if destination not in self.files:
                source = folder_paths.get_full_path_or_raise(category, name)
                activity = self.engine.remote_activity
                with activity() if activity else nullcontext():
                    asset = self.engine.sync_file(Path(source))
                self.files[destination] = SynchronizedFile(destination, asset)
            return self.files[destination]


@dataclass
class PromptModelStores:
    """Track the upload backend for each environment as it becomes ready."""

    stores: dict[str, _ModelStore] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, environment_id: str, engine: ModalAssetSyncEngine) -> None:
        """Share the same cache and lock for lanes using the same backend."""
        with self.lock:
            for store in self.stores.values():
                if store.engine is engine:
                    break
            else:
                store = _ModelStore(engine)
            self.stores[environment_id] = store

    def register(self, prompt_id: str) -> None:
        """Keep provider credentials and upload clients on the controller."""
        with _LOCK:
            _STORES[prompt_id] = self

    def get(self, environment_id: str) -> _ModelStore | None:
        """Look up the backend after deferred placement has resolved."""
        with self.lock:
            return self.stores.get(environment_id)


_STORES: dict[str, PromptModelStores] = {}
_LOCK = threading.Lock()


def release_model_stores(prompt_id: str) -> None:
    """Drop upload clients when the queue finishes or cancels the prompt."""
    with _LOCK:
        _STORES.pop(prompt_id, None)


def _model_names(value: Any) -> Iterator[str]:
    """Yield relative model filenames without interpreting session handles or text."""
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _model_names(item)
    elif isinstance(value, str) and Path(value).suffix.lower() in MODEL_FILE_EXTENSIONS:
        path = Path(value)
        if path.is_absolute():
            return
        if ".." in path.parts:
            raise ValueError("Model names must stay within their model directory.")
        yield path.as_posix()


def model_boundaries(payload: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    """Find dependencies by destination socket, independent of the producer."""
    prompt = payload.get("subgraph_prompt", {})
    for boundary in payload.get("boundary_inputs", ()):
        for target in boundary.get("targets", ()):
            socket = target.get("input_name")
            node_type = prompt.get(str(target.get("node_id")), {}).get("class_type")
            if node_type == "CLIPVisionLoader" and socket == "clip_name":
                category = "clip_vision"
            elif node_type == "UpscaleModelLoader" and socket == "model_name":
                category = "upscale_models"
            else:
                category = _MODEL_INPUTS.get(socket)
            if category:
                yield boundary["proxy_input_name"], category


def stage_boundary_models(
    payload: Mapping[str, Any], kwargs: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Extend the selected worker's manifest without changing any boundary values."""
    with _LOCK:
        stores = _STORES.get(str(payload.get("prompt_id")))
    if stores is None:
        return payload
    store = stores.get(str(payload.get("execution_environment_id")))
    if store is None:
        return payload
    references = (
        (category, name)
        for key, category in model_boundaries(payload)
        for name in _model_names(kwargs.get(key))
    )
    files = [store.stage(*ref) for ref in dict.fromkeys(references)]
    if not files:
        return payload
    manifest = {
        entry["relative_path"]: entry
        for entry in payload.get(SYNCHRONIZED_FILES_PAYLOAD_KEY, ())
    }
    for item in files:
        manifest[item.relative_path] = item.to_payload()
    result = {**payload, SYNCHRONIZED_FILES_PAYLOAD_KEY: list(manifest.values())}
    uploaded = uploaded_synchronized_paths(files)
    if uploaded and payload.get("execution_provider", "modal") == "modal":
        result["requires_volume_reload"] = True
        result["volume_reload_marker"] = None
        result["uploaded_volume_paths"] = sorted(
            set(payload.get("uploaded_volume_paths", ())).union(uploaded)
        )
    logger.info(
        "Staged %d boundary models for component %s.",
        len(files),
        payload.get("component_id"),
    )
    return result
