"""Mirror workflow-declared ComfyUI folders into remote execution environments.

A `Synchronize Folder` configuration names a folder relative to the local
ComfyUI installation. Every file beneath it is uploaded through the ordinary
content-addressed asset sync, and the remote payload carries a manifest that
maps each ComfyUI-relative path to its uploaded copy. The remote worker then
links those files into place before executing the prompt.
"""

from __future__ import annotations

import logging
import sys
from typing import Any
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Protocol

if __package__:
    from .sync_protocols import SyncedAsset
else:  # pragma: no cover - flat import inside the Modal container.
    from sync_protocols import SyncedAsset

logger = logging.getLogger(__name__)
SetupStatusCallback = Callable[[str, int | None, int | None], None]


class _FileSyncEngine(Protocol):
    """Subset of the asset sync engine used to upload synchronized files."""

    def sync_file(
        self,
        local_path: Path,
        remote_folder: str = "/assets",
        *,
        status_callback: SetupStatusCallback | None = None,
        item_index: int | None = None,
        total_items: int | None = None,
    ) -> SyncedAsset:
        """Upload one file into content-addressed remote storage."""


@dataclass(frozen=True)
class SynchronizedFile:
    """One local file mirrored to a ComfyUI-relative path in a remote environment."""

    relative_path: str
    asset: SyncedAsset

    def to_payload(self) -> dict[str, str]:
        """Return the JSON manifest entry consumed by remote workers."""
        return {
            "relative_path": self.relative_path,
            "remote_path": self.asset.remote_path,
        }


def local_comfyui_root(configured_root: Path | None) -> Path:
    """Return the local ComfyUI folder that synchronized paths are relative to."""
    if configured_root is not None:
        return configured_root.expanduser().resolve()
    try:
        import folder_paths
    except ModuleNotFoundError as exc:
        raise FileNotFoundError(
            "Cannot resolve the local ComfyUI folder for Synchronize Folder."
        ) from exc
    return Path(folder_paths.base_path).expanduser().resolve()


def _is_hidden(relative_path: PurePosixPath) -> bool:
    """Return whether any path component is a dot-file or dot-directory."""
    return any(part.startswith(".") for part in relative_path.parts)


def list_synchronized_folder_files(
    comfyui_root: Path,
    folder_path: str,
) -> list[tuple[str, Path]]:
    """Return `(comfyui_relative_path, local_path)` for every file beneath one folder."""
    folder = comfyui_root / folder_path
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Synchronize Folder path {folder_path!r} is not a folder under {comfyui_root}."
        )
    files: list[tuple[str, Path]] = []
    for local_path in sorted(folder.rglob("*")):
        relative_to_folder = PurePosixPath(local_path.relative_to(folder).as_posix())
        if _is_hidden(relative_to_folder) or not local_path.is_file():
            continue
        files.append((f"{folder_path}/{relative_to_folder}", local_path))
    if not files:
        logger.warning(
            "Synchronize Folder path %s under %s contains no files.",
            folder_path,
            comfyui_root,
        )
    return files


def sync_node_files(
    sync_engine: _FileSyncEngine,
    prompt_nodes: Iterable[Mapping[str, Any]],
    *,
    status_callback: SetupStatusCallback | None = None,
) -> tuple[SynchronizedFile, ...]:
    """Upload files selected by installed nodes assigned to this environment."""
    registry = getattr(sys.modules.get("nodes"), "NODE_CLASS_MAPPINGS", {})
    planned: dict[str, Path] = {}
    for node in prompt_nodes:
        node_class = registry.get(node.get("class_type"))
        resolve = getattr(node_class, "MODAL_SYNC_FILES", None)
        if not callable(resolve):
            continue
        for relative, source in resolve(node.get("inputs", {})).items():
            destination = PurePosixPath(relative)
            if (destination.parts[:1] != ("models",) or len(destination.parts) < 2
                    or ".." in destination.parts or "\\" in relative):
                raise ValueError(f"Invalid node asset destination: {relative!r}")
            key = destination.as_posix()
            if planned.setdefault(key, source) != source:
                raise ValueError(f"Conflicting node assets for {key}")
    assets: dict[Path, SyncedAsset] = {}
    for source in dict.fromkeys(planned.values()):
        assets[source] = sync_engine.sync_file(source, status_callback=status_callback)
    if planned:
        logger.info("Synchronized %d node-selected files.", len(assets))
    return tuple(SynchronizedFile(key, assets[source]) for key, source in planned.items())


def sync_synchronized_folders(
    sync_engine: _FileSyncEngine,
    *,
    comfyui_root: Path,
    folder_paths: Sequence[str],
    status_callback: SetupStatusCallback | None = None,
) -> tuple[SynchronizedFile, ...]:
    """Upload every file beneath the declared folders and return the manifest."""
    planned_files = [
        planned_file
        for folder_path in folder_paths
        for planned_file in list_synchronized_folder_files(comfyui_root, folder_path)
    ]
    synchronized: list[SynchronizedFile] = []
    for index, (relative_path, local_path) in enumerate(planned_files, start=1):
        asset = sync_engine.sync_file(
            local_path,
            status_callback=status_callback,
            item_index=index,
            total_items=len(planned_files),
        )
        synchronized.append(SynchronizedFile(relative_path=relative_path, asset=asset))
    logger.info(
        "Synchronized %d file(s) from folders %s (%d newly uploaded).",
        len(synchronized),
        list(folder_paths),
        sum(1 for item in synchronized if item.asset.uploaded),
    )
    return tuple(synchronized)


def synchronized_files_payload(
    synchronized_files: Iterable[SynchronizedFile],
) -> list[dict[str, str]]:
    """Return the sorted remote manifest for one environment's synchronized files."""
    return sorted(
        (item.to_payload() for item in synchronized_files),
        key=lambda entry: entry["relative_path"],
    )


def uploaded_synchronized_paths(
    synchronized_files: Iterable[SynchronizedFile],
) -> list[str]:
    """Return remote paths of synchronized files uploaded during this request."""
    return sorted(
        {item.asset.remote_path for item in synchronized_files if item.asset.uploaded}
    )
