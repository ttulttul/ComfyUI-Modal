"""Link Synchronize Folder files into the remote ComfyUI tree before execution.

The controller uploads every file beneath a workflow's synchronized folders
into content-addressed remote storage and sends a manifest mapping each
ComfyUI-relative path (for example ``models/Nudenet/nudenet.onnx``) to its
stored copy. This module creates a symlink at that relative path inside the
worker's ComfyUI root, so custom nodes that open files directly beneath
``folder_paths.models_dir`` find them exactly where they expect.
"""

from __future__ import annotations

import logging
import os
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

try:
    from .cloud_comfy_bootstrap import _active_comfyui_root, _resolve_runtime_asset_path
    from .remote_protocol import SYNCHRONIZED_FILES_PAYLOAD_KEY
except ImportError:  # pragma: no cover - flat Modal-container import.
    from cloud_comfy_bootstrap import _active_comfyui_root, _resolve_runtime_asset_path
    from remote_protocol import SYNCHRONIZED_FILES_PAYLOAD_KEY

logger = logging.getLogger(__name__)

_LINK_LOCK = threading.Lock()


@dataclass(frozen=True)
class SynchronizedFileEntry:
    """One manifest entry mapping a ComfyUI-relative path to stored content."""

    relative_path: PurePosixPath
    remote_path: str


def payload_synchronized_file_entries(
    payload: Mapping[str, Any],
) -> list[SynchronizedFileEntry]:
    """Return validated manifest entries, rejecting paths that escape the root."""
    raw_entries = payload.get(SYNCHRONIZED_FILES_PAYLOAD_KEY)
    if not isinstance(raw_entries, list):
        return []
    entries: list[SynchronizedFileEntry] = []
    for raw_entry in raw_entries:
        if not isinstance(raw_entry, Mapping):
            raise ValueError(f"Invalid synchronized-file manifest entry: {raw_entry!r}")
        relative_path = PurePosixPath(str(raw_entry.get("relative_path") or ""))
        remote_path = raw_entry.get("remote_path")
        if (
            relative_path.is_absolute()
            or not relative_path.parts
            or any(part in {"", ".", ".."} for part in relative_path.parts)
            or not isinstance(remote_path, str)
            or not remote_path.strip()
        ):
            raise ValueError(f"Invalid synchronized-file manifest entry: {raw_entry!r}")
        entries.append(SynchronizedFileEntry(relative_path, remote_path))
    return entries


def payload_synchronized_remote_paths(payload: Mapping[str, Any]) -> list[str]:
    """Return the stored remote paths referenced by one payload's manifest."""
    return [entry.remote_path for entry in payload_synchronized_file_entries(payload)]


def _replace_with_symlink(destination: Path, target: Path) -> None:
    """Atomically point `destination` at `target`."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_link = destination.with_name(
        f".{destination.name}.comfy-modal-{uuid.uuid4().hex}"
    )
    os.symlink(target, temporary_link)
    try:
        os.replace(temporary_link, destination)
    except OSError:
        temporary_link.unlink(missing_ok=True)
        raise


def _link_synchronized_file(
    comfyui_root: Path,
    entry: SynchronizedFileEntry,
) -> bool:
    """Link one manifest entry into place and return whether anything changed."""
    destination = comfyui_root.joinpath(*entry.relative_path.parts)
    target = Path(_resolve_runtime_asset_path(entry.remote_path))
    if not target.exists():
        raise FileNotFoundError(
            f"Synchronized file {entry.relative_path} is missing its stored copy {target}."
        )
    if destination.is_symlink():
        if Path(os.readlink(destination)) == target:
            return False
    elif destination.exists():
        logger.warning(
            "Keeping existing file %s instead of linking synchronized copy %s.",
            destination,
            target,
        )
        return False
    _replace_with_symlink(destination, target)
    return True


def materialize_synchronized_files(payload: Mapping[str, Any]) -> int:
    """Link every synchronized file named by `payload` into the ComfyUI root."""
    entries = payload_synchronized_file_entries(payload)
    if not entries:
        return 0
    comfyui_root = _active_comfyui_root()
    if comfyui_root is None:
        raise FileNotFoundError(
            "Cannot link synchronized files because no ComfyUI root is available."
        )
    with _LINK_LOCK:
        linked_count = sum(
            _link_synchronized_file(comfyui_root, entry) for entry in entries
        )
    logger.info(
        "Synchronized files ready under %s: %d linked, %d already in place.",
        comfyui_root,
        linked_count,
        len(entries) - linked_count,
    )
    return linked_count
