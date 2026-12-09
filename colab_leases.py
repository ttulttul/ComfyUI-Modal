"""Persistent Colab runtime leases: allocation, reuse, activity, and idle stop."""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

if __package__:
    from .colab_cli import (
        ColabCli,
        ColabCliCancelledError,
        ColabCliError,
        ColabSessionListing,
        validate_colab_session_name,
    )
    from .colab_models import ColabResourceProfile
else:  # pragma: no cover - direct debugging imports.
    from colab_cli import (
        ColabCli,
        ColabCliCancelledError,
        ColabCliError,
        ColabSessionListing,
        validate_colab_session_name,
    )
    from colab_models import ColabResourceProfile

logger = logging.getLogger(__name__)

COLAB_LEASE_REGISTRY_FILENAME = "colab-leases.json"
COLAB_LEASE_REGISTRY_VERSION = 1
COLAB_SESSION_PREFIX = "comfy"
_REGISTRY_LOCKS_GUARD = threading.Lock()
_REGISTRY_LOCKS: dict[Path, threading.RLock] = {}
_SLOT_LOCKS: dict[tuple[str, str, int], threading.Lock] = {}
_PREPARING_GUARD = threading.Lock()
_PREPARING_SESSIONS: dict[str, int] = {}
_SLOT_LOCK_POLL_SECONDS = 0.25
_SLUG_PATTERN = re.compile(r"[^a-z0-9]+")


class ColabLeaseState(str, Enum):
    """Describe whether a managed runtime may receive work."""

    STARTING = "starting"
    READY = "ready"
    DRAINING = "draining"


@dataclass(frozen=True)
class ColabLeaseRecord:
    """Describe one Colab runtime this controller allocated, without secrets."""

    session_name: str
    owner_id: str
    profile_id: str
    profile_name: str
    profile_fingerprint: str
    slot: int
    gpu_type: str
    high_mem: bool
    vram_bytes: int
    ram_bytes: int
    hourly_cost_usd: float
    idle_retention_seconds: float
    runtime_fingerprint: str
    created_at_epoch: float
    last_activity_epoch: float
    idle_deadline_epoch: float
    state: ColabLeaseState = ColabLeaseState.STARTING
    active_invocations: int = 0
    last_error: str | None = None

    def __post_init__(self) -> None:
        """Validate identity and accounting fields."""
        validate_colab_session_name(self.session_name)
        object.__setattr__(self, "state", ColabLeaseState(self.state))
        if self.slot < 0 or self.active_invocations < 0:
            raise ValueError("Colab lease slot and activity counts must not be negative.")

    @property
    def environment_id(self) -> str:
        """Return the concrete scheduler identity, prefixed by its pool identity."""
        return f"colab:{self.profile_id}:{self.session_name}"

    @property
    def ready_for_work(self) -> bool:
        """Return whether new invocations may use this runtime."""
        return self.state is ColabLeaseState.READY

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible state."""
        payload = asdict(self)
        payload["state"] = self.state.value
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ColabLeaseRecord":
        """Build one record from persisted JSON."""
        return cls(**{name: payload[name] for name in _RECORD_FIELDS if name in payload})


_RECORD_FIELDS = tuple(ColabLeaseRecord.__dataclass_fields__)


def _registry_lock(path: Path) -> threading.RLock:
    """Return the process-wide lock guarding one registry file."""
    with _REGISTRY_LOCKS_GUARD:
        lock = _REGISTRY_LOCKS.get(path)
        if lock is None:
            lock = threading.RLock()
            _REGISTRY_LOCKS[path] = lock
        return lock


@dataclass
class ColabLeaseRegistry:
    """Atomically persist managed Colab runtimes below the ComfyUI user directory."""

    config_path: Path

    @classmethod
    def for_user_directory(cls, user_directory: Path) -> "ColabLeaseRegistry":
        """Create a registry below one ComfyUI user directory."""
        return cls(
            config_path=(
                user_directory.expanduser().resolve()
                / "comfyui-modal"
                / COLAB_LEASE_REGISTRY_FILENAME
            )
        )

    @property
    def lock(self) -> threading.RLock:
        """Return the shared lock for this registry file."""
        return _registry_lock(self.config_path)

    def load(self) -> tuple[ColabLeaseRecord, ...]:
        """Return every persisted lease, or none when the file does not exist."""
        with self.lock:
            if not self.config_path.exists():
                return ()
            try:
                payload = json.loads(self.config_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Colab lease registry {self.config_path} is unreadable."
                ) from exc
            raw_leases = payload.get("leases") if isinstance(payload, Mapping) else None
            if not isinstance(raw_leases, list):
                raise ValueError("Colab lease registry must contain a leases list.")
            return tuple(ColabLeaseRecord.from_dict(item) for item in raw_leases)

    def save(self, leases: tuple[ColabLeaseRecord, ...]) -> None:
        """Atomically replace the persisted lease list."""
        serialized = json.dumps(
            {
                "version": COLAB_LEASE_REGISTRY_VERSION,
                "leases": [
                    lease.to_dict()
                    for lease in sorted(leases, key=lambda item: item.session_name)
                ],
            },
            indent=2,
            sort_keys=True,
        )
        with self.lock:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{self.config_path.name}.",
                suffix=".tmp",
                dir=self.config_path.parent,
            )
            temporary_path = Path(temporary_name)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as output_file:
                    output_file.write(serialized + "\n")
                    output_file.flush()
                    os.fsync(output_file.fileno())
                os.replace(temporary_path, self.config_path)
            finally:
                temporary_path.unlink(missing_ok=True)

    def get(self, session_name: str) -> ColabLeaseRecord | None:
        """Return one lease by session name."""
        return next(
            (lease for lease in self.load() if lease.session_name == session_name),
            None,
        )

    def upsert(self, lease: ColabLeaseRecord) -> ColabLeaseRecord:
        """Insert or replace one lease by session name."""
        with self.lock:
            others = tuple(
                existing
                for existing in self.load()
                if existing.session_name != lease.session_name
            )
            self.save((*others, lease))
        return lease

    def remove(self, session_name: str) -> ColabLeaseRecord | None:
        """Remove and return one lease when present."""
        with self.lock:
            leases = self.load()
            removed = next(
                (lease for lease in leases if lease.session_name == session_name),
                None,
            )
            if removed is not None:
                self.save(
                    tuple(lease for lease in leases if lease is not removed)
                )
        return removed

    def update(
        self,
        session_name: str,
        transform: Callable[[ColabLeaseRecord], ColabLeaseRecord],
    ) -> ColabLeaseRecord:
        """Atomically replace one lease through a deterministic transform."""
        with self.lock:
            current = self.get(session_name)
            if current is None:
                raise KeyError(f"Unknown Colab lease {session_name!r}.")
            updated = transform(current)
            if updated.session_name != session_name:
                raise ValueError("Colab lease transforms cannot change the session name.")
            return self.upsert(updated)


def colab_session_name(profile: ColabResourceProfile, slot: int) -> str:
    """Return a unique, recognizable session name for one profile slot."""
    slug = _SLUG_PATTERN.sub("-", profile.profile_name.casefold()).strip("-")[:24]
    suffix = secrets.token_hex(3)
    return validate_colab_session_name(
        f"{COLAB_SESSION_PREFIX}-{slug or 'colab'}-s{slot}-{suffix}"
    )


@dataclass
class ColabLeaseManager:
    """Allocate, reuse, account for, and release managed Colab runtimes."""

    cli: ColabCli
    registry: ColabLeaseRegistry
    owner_id: str
    clock: Callable[[], float] = time.time

    def slot_lock(self, profile_id: str, slot: int) -> threading.Lock:
        """Return the process-wide lock that serializes one profile slot."""
        key = (str(self.registry.config_path), profile_id, slot)
        with _REGISTRY_LOCKS_GUARD:
            lock = _SLOT_LOCKS.get(key)
            if lock is None:
                lock = threading.Lock()
                _SLOT_LOCKS[key] = lock
            return lock

    def acquire_slot_lock(
        self,
        profile_id: str,
        slot: int,
        cancellation_check: Callable[[], bool] | None = None,
    ) -> threading.Lock:
        """Wait for one slot's lock, giving up when the prompt is cancelled.

        Another prompt may hold the slot through a long allocation, so waiting
        must not block a cancellation of this prompt.
        """
        lock = self.slot_lock(profile_id, slot)
        while not lock.acquire(timeout=_SLOT_LOCK_POLL_SECONDS):
            if cancellation_check is not None and cancellation_check():
                raise ColabLeaseCancelledError(
                    "Cancelled while waiting for another prompt to finish preparing "
                    f"Colab slot {slot}."
                )
        return lock

    @contextmanager
    def preparing(self, session_name: str) -> Iterator[None]:
        """Protect one runtime from the reaper while this process sets it up."""
        with _PREPARING_GUARD:
            _PREPARING_SESSIONS[session_name] = _PREPARING_SESSIONS.get(session_name, 0) + 1
        try:
            yield
        finally:
            with _PREPARING_GUARD:
                remaining = _PREPARING_SESSIONS.get(session_name, 1) - 1
                if remaining > 0:
                    _PREPARING_SESSIONS[session_name] = remaining
                else:
                    _PREPARING_SESSIONS.pop(session_name, None)

    def reusable_lease(
        self,
        profile: ColabResourceProfile,
        slot: int,
        runtime_fingerprint: str,
    ) -> ColabLeaseRecord | None:
        """Return this slot's existing runtime when it is interchangeable."""
        fingerprint = profile.fingerprint()
        for lease in self.registry.load():
            if (
                lease.owner_id == self.owner_id
                and lease.profile_id == profile.profile_id
                and lease.slot == slot
                and lease.profile_fingerprint == fingerprint
                and lease.state is not ColabLeaseState.DRAINING
            ):
                if lease.runtime_fingerprint != runtime_fingerprint:
                    logger.info(
                        "Reusing Colab runtime session=%s with new worker sources.",
                        lease.session_name,
                    )
                return lease
        return None

    def allocate(
        self,
        profile: ColabResourceProfile,
        slot: int,
        runtime_fingerprint: str,
        cancellation_check: Callable[[], bool] | None = None,
    ) -> ColabLeaseRecord:
        """Create one Colab runtime and record it before any setup runs.

        The record is protected from the reaper for the whole allocation,
        because `colab sessions` does not list a runtime until `colab new`
        returns.
        """
        session_name = colab_session_name(profile, slot)
        now = self.clock()
        lease = ColabLeaseRecord(
            session_name=session_name,
            owner_id=self.owner_id,
            profile_id=profile.profile_id,
            profile_name=profile.profile_name,
            profile_fingerprint=profile.fingerprint(),
            slot=slot,
            gpu_type=profile.gpu_type,
            high_mem=profile.effective_high_mem,
            vram_bytes=profile.vram_bytes,
            ram_bytes=profile.ram_bytes,
            hourly_cost_usd=profile.hourly_cost_usd,
            idle_retention_seconds=profile.idle_retention_seconds,
            runtime_fingerprint=runtime_fingerprint,
            created_at_epoch=now,
            last_activity_epoch=now,
            idle_deadline_epoch=now + profile.idle_retention_seconds,
        )
        with self.preparing(session_name):
            self.registry.upsert(lease)
            allocated = False
            try:
                self.cli.create_session(
                    session_name,
                    gpu_type=profile.gpu_type,
                    high_mem=profile.effective_high_mem,
                    cancellation_check=cancellation_check,
                )
                allocated = True
            except ColabCliCancelledError:
                logger.info("Colab allocation session=%s was cancelled.", session_name)
                raise
            except ColabCliError as exc:
                logger.warning(
                    "Colab refused to allocate session=%s gpu=%s slot=%d: %s",
                    session_name,
                    profile.gpu_type,
                    slot,
                    exc,
                )
                raise
            finally:
                if not allocated:
                    self._abandon_allocation(session_name)
        return lease

    def _abandon_allocation(self, session_name: str) -> None:
        """Release a runtime Colab may have assigned before allocation failed.

        A cancelled or timed-out `colab new` can still leave an assignment on
        the backend, which would bill with nothing tracking it.
        """
        self.registry.remove(session_name)
        try:
            self.cli.stop_session(session_name)
        except ColabCliError as exc:
            logger.error(
                "Unable to release abandoned Colab runtime session=%s; stop it with "
                "`colab stop -s %s`: %s",
                session_name,
                session_name,
                exc,
            )

    def mark_ready(
        self,
        session_name: str,
        *,
        runtime_fingerprint: str,
        profile: ColabResourceProfile,
    ) -> ColabLeaseRecord:
        """Record a verified worker and refresh the slot's retention policy."""
        now = self.clock()
        return self.registry.update(
            session_name,
            lambda lease: replace(
                lease,
                state=ColabLeaseState.READY,
                runtime_fingerprint=runtime_fingerprint,
                hourly_cost_usd=profile.hourly_cost_usd,
                idle_retention_seconds=profile.idle_retention_seconds,
                last_activity_epoch=now,
                idle_deadline_epoch=max(
                    lease.idle_deadline_epoch,
                    now + profile.idle_retention_seconds,
                ),
                last_error=None,
            ),
        )

    def begin_activity(self, session_name: str) -> ColabLeaseRecord:
        """Mark one runtime busy so the idle reaper leaves it alone."""
        now = self.clock()
        return self.registry.update(
            session_name,
            lambda lease: replace(
                lease,
                active_invocations=lease.active_invocations + 1,
                last_activity_epoch=now,
            ),
        )

    def finish_activity(
        self,
        session_name: str,
        *,
        error: str | None = None,
    ) -> ColabLeaseRecord:
        """Release activity and restart the runtime's idle-retention clock."""
        now = self.clock()
        return self.registry.update(
            session_name,
            lambda lease: replace(
                lease,
                active_invocations=max(0, lease.active_invocations - 1),
                last_activity_epoch=now,
                idle_deadline_epoch=now + lease.idle_retention_seconds,
                last_error=error,
            ),
        )

    def clear_stale_activity(self) -> tuple[str, ...]:
        """Forget busy counts a previous ComfyUI process left behind.

        Activity is persisted, so a process killed mid-workflow leaves its
        runtimes marked busy forever and the reaper would never stop them. Call
        this only at startup, when no invocation of this owner can be running.
        The idle clock restarts from the last recorded activity.
        """
        cleared: list[str] = []
        for lease in self.registry.load():
            if lease.owner_id != self.owner_id or lease.active_invocations == 0:
                continue
            self.registry.update(
                lease.session_name,
                lambda stale: replace(
                    stale,
                    active_invocations=0,
                    idle_deadline_epoch=(
                        stale.last_activity_epoch + stale.idle_retention_seconds
                    ),
                ),
            )
            logger.warning(
                "Cleared %d stale active invocation(s) on Colab runtime session=%s "
                "left by an earlier ComfyUI process.",
                lease.active_invocations,
                lease.session_name,
            )
            cleared.append(lease.session_name)
        return tuple(cleared)

    def stop(self, session_name: str) -> ColabLeaseRecord | None:
        """Release one runtime at Colab and forget it locally."""
        lease = self.registry.get(session_name)
        if lease is None:
            return None
        self.registry.update(
            session_name,
            lambda current: replace(current, state=ColabLeaseState.DRAINING),
        )
        self.cli.stop_session(session_name)
        return self.registry.remove(session_name)

    def expired_leases(self) -> tuple[ColabLeaseRecord, ...]:
        """Return idle owned runtimes whose retention deadline has passed."""
        now = self.clock()
        return tuple(
            lease
            for lease in self.registry.load()
            if lease.owner_id == self.owner_id
            and lease.active_invocations == 0
            and lease.idle_deadline_epoch <= now
            and not _is_preparing(lease.session_name)
        )

    def stop_expired(self) -> tuple[str, ...]:
        """Stop every idle-expired runtime and return the stopped session names."""
        stopped: list[str] = []
        for lease in self.expired_leases():
            logger.info(
                "Stopping idle Colab runtime session=%s gpu=%s after %.0fs retention.",
                lease.session_name,
                lease.gpu_type,
                lease.idle_retention_seconds,
            )
            self.stop(lease.session_name)
            stopped.append(lease.session_name)
        return tuple(stopped)

    def reconcile(
        self,
        listings: tuple[ColabSessionListing, ...] | None = None,
    ) -> tuple[str, ...]:
        """Forget owned leases that Colab no longer reports as assigned."""
        live = listings if listings is not None else self.cli.list_sessions()
        live_names = {listing.name for listing in live if listing.name}
        forgotten: list[str] = []
        for lease in self.registry.load():
            if (
                lease.owner_id != self.owner_id
                or lease.session_name in live_names
                or _is_preparing(lease.session_name)
            ):
                continue
            logger.warning(
                "Colab runtime session=%s is no longer assigned; forgetting it.",
                lease.session_name,
            )
            self.registry.remove(lease.session_name)
            forgotten.append(lease.session_name)
        return tuple(forgotten)


class ColabLeaseCancelledError(RuntimeError):
    """Raised when a prompt is cancelled while waiting for a Colab slot."""


def _is_preparing(session_name: str) -> bool:
    """Return whether this process is allocating or setting up one runtime."""
    with _PREPARING_GUARD:
        return session_name in _PREPARING_SESSIONS


__all__ = [
    "COLAB_LEASE_REGISTRY_FILENAME",
    "ColabLeaseCancelledError",
    "ColabLeaseManager",
    "ColabLeaseRecord",
    "ColabLeaseRegistry",
    "ColabLeaseState",
    "colab_session_name",
]
