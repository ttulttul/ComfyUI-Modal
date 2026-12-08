"""Remote executor client for direct workers inside managed Colab runtimes."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ClassVar, Hashable, Mapping

if __package__:
    from .colab_cli import ColabCli
    from .colab_leases import ColabLeaseManager, ColabLeaseRecord, ColabLeaseRegistry
    from .colab_runtime import ColabRuntimeConfiguration, ColabRuntimeManager
    from .colab_ssh import colab_ssh_runner
    from .settings import ModalSyncSettings
    from .vast_executor import (
        DirectSshWorkerExecutor,
        DirectWorkerInvocationError,
    )
    from .vast_ssh import VastSshRunner
else:  # pragma: no cover - direct debugging imports.
    from colab_cli import ColabCli
    from colab_leases import ColabLeaseManager, ColabLeaseRecord, ColabLeaseRegistry
    from colab_runtime import ColabRuntimeConfiguration, ColabRuntimeManager
    from colab_ssh import colab_ssh_runner
    from settings import ModalSyncSettings
    from vast_executor import DirectSshWorkerExecutor, DirectWorkerInvocationError
    from vast_ssh import VastSshRunner

logger = logging.getLogger(__name__)


@dataclass
class ColabExecutorClient(DirectSshWorkerExecutor):
    """Execute serialized ComfyUI components on one Colab runtime's worker."""

    provider_value: ClassVar[str] = "colab"
    provider_label: ClassVar[str] = "Colab"
    provider_display_name: ClassVar[str] = "Google Colab"
    missing_postmortem_hint: ClassVar[str] = (
        "Check /storage/logs/colab-worker.log on the Colab runtime."
    )

    registry: ColabLeaseRegistry
    lease_manager: ColabLeaseManager
    runtime_configuration: ColabRuntimeConfiguration
    source_bundle: Callable[[], bytes]
    colab_cli: ColabCli
    user_directory: Path
    settings: ModalSyncSettings | None = None
    identity_file: Path | None = None
    runner_factory: Callable[[ColabLeaseRecord], VastSshRunner] | None = None

    def _execute_with_activity(
        self,
        payload: dict[str, Any],
        inputs_payload: bytes,
    ) -> bytes:
        """Hold the runtime busy for the reaper around one invocation."""
        lease, _runner, _runtime = self._runtime(payload)
        self.lease_manager.begin_activity(lease.session_name)
        terminal_error: str | None = None
        try:
            return self._consume_stream(payload, inputs_payload)
        except (RuntimeError, OSError, ValueError) as exc:
            terminal_error = str(exc)
            raise
        finally:
            try:
                self.lease_manager.finish_activity(
                    lease.session_name,
                    error=terminal_error,
                )
            except (KeyError, OSError, ValueError) as state_error:
                logger.error(
                    "Unable to record terminal Colab activity session=%s: %s",
                    lease.session_name,
                    state_error,
                )

    def _staging_cache_key(self, lease: ColabLeaseRecord) -> Hashable:
        """Scope staged LLM profiles to one Colab runtime."""
        return f"colab:{lease.session_name}"

    def _runtime(
        self,
        payload: Mapping[str, Any],
    ) -> tuple[ColabLeaseRecord, VastSshRunner, ColabRuntimeManager]:
        """Resolve the assigned runtime, its SSH runner, and worker manager."""
        session_name = payload_session_name(payload)
        lease = self.registry.get(session_name)
        if lease is None:
            raise DirectWorkerInvocationError(
                f"Assigned Colab runtime {session_name!r} is not present in the "
                "local registry. It may have been stopped after idling."
            )
        if not lease.ready_for_work:
            raise DirectWorkerInvocationError(
                f"Assigned Colab runtime {session_name!r} is {lease.state.value}."
            )
        runner = (
            self.runner_factory(lease)
            if self.runner_factory is not None
            else colab_ssh_runner(
                session_name=lease.session_name,
                colab_cli=self.colab_cli,
                user_directory=self.user_directory,
                identity_file=self.identity_file,
            )
        )
        runtime = ColabRuntimeManager(
            runner=runner,
            configuration=self.runtime_configuration,
            source_bundle=self.source_bundle,
        )
        return lease, runner, runtime


def payload_session_name(payload: Mapping[str, Any]) -> str:
    """Return the concrete Colab session assigned by queue-time planning."""
    session_name = str(payload.get("colab_session_name") or "").strip()
    if not session_name:
        environment_id = str(payload.get("execution_environment_id") or "")
        if environment_id.startswith("colab:") and environment_id.count(":") >= 2:
            session_name = environment_id.rsplit(":", maxsplit=1)[-1]
    if not session_name:
        raise DirectWorkerInvocationError(
            "Colab execution payload is missing a concrete session identity."
        )
    return session_name


__all__ = ["ColabExecutorClient", "payload_session_name"]
