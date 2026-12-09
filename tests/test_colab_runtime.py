"""Tests for Colab worker bootstrap, leases, service, scheduling, and executor."""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

FINGERPRINT = "f" * 64


class _FakeProcess:
    """Stand in for one streamed `bash -s` bootstrap process."""

    def __init__(self, stdout: bytes, returncode: int, stderr: bytes = b"") -> None:
        """Script the process output and exit status."""
        self.stdin = io.BytesIO()
        self.stdin.close = lambda: None  # type: ignore[method-assign]
        self.stdout = io.BytesIO(stdout)
        self.stderr = io.BytesIO(stderr)
        self.returncode = returncode

    def wait(self) -> int:
        """Return the scripted exit status."""
        return self.returncode

    def kill(self) -> None:
        """Ignore kill requests from the timeout timer."""


class _FakeRunner:
    """Emulate a Colab runtime's filesystem markers and worker process."""

    def __init__(
        self,
        vast_ssh_module: Any,
        *,
        dependency: str = "",
        source: str = "",
        worker_fingerprint: str | None = None,
        bootstrap_returncode: int = 0,
    ) -> None:
        """Record the runtime's starting state."""
        self.vast_ssh_module = vast_ssh_module
        self.dependency = dependency
        self.source = source
        self.worker_fingerprint = worker_fingerprint
        self.bootstrap_returncode = bootstrap_returncode
        self.commands: list[tuple[str, ...]] = []
        self.uploaded: bytes | None = None
        self.expected_dependency = ""

    def _result(self, returncode: int = 0, stdout: str = "") -> Any:
        """Return one SSH command result."""
        return self.vast_ssh_module.VastSshCommandResult(
            stdout=stdout.encode("utf-8"),
            stderr=b"",
            returncode=returncode,
        )

    def run(self, argv: Any, *, input_payload: bytes | None = None, **_kwargs: Any) -> Any:
        """Dispatch one remote command against the emulated state."""
        command = tuple(str(value) for value in argv)
        self.commands.append(command)
        if command[1:4] == ("-m", "remote.ssh_worker", "runtime-info"):
            if self.worker_fingerprint is None:
                return self._result(127)
            return self._result(
                stdout=json.dumps(
                    {
                        "runtime_fingerprint": self.worker_fingerprint,
                        "worker_socket_ready": True,
                    }
                )
            )
        if command[0] == "sh":
            return self._result(stdout=f"{self.dependency}\n|\n{self.source}\n")
        if command[0] == "python3":
            self.uploaded = input_payload
            self.source = command[3]
            return self._result()
        if command[1:3] == ("-m", "remote.colab_supervisor"):
            self.worker_fingerprint = self.source
            return self._result(stdout="{}")
        raise AssertionError(f"Unexpected command {command}")

    def popen(self, argv: Any) -> _FakeProcess:
        """Run the bootstrap script, recording the installed dependency marker."""
        self.commands.append(tuple(argv))
        if self.bootstrap_returncode == 0:
            self.dependency = self.expected_dependency
        return _FakeProcess(
            b"[comfy-colab] GPU: NVIDIA L4\nnoise\n[comfy-colab] Dependencies installed\n",
            self.bootstrap_returncode,
            stderr=b"ERROR: resolution failed\n",
        )


def _manager(
    colab_runtime_module: Any,
    runner: _FakeRunner,
    statuses: list[str] | None = None,
    **configuration: Any,
) -> Any:
    """Return a runtime manager over the fake runner."""
    runtime_configuration = colab_runtime_module.ColabRuntimeConfiguration(
        runtime_fingerprint=FINGERPRINT,
        **configuration,
    )
    runner.expected_dependency = runtime_configuration.dependency_fingerprint()
    return colab_runtime_module.ColabRuntimeManager(
        runner=runner,  # type: ignore[arg-type]
        configuration=runtime_configuration,
        source_bundle=lambda: b"bundle",
        status_callback=(statuses.append if statuses is not None else None),
        sleep=lambda _seconds: None,
    )


def test_fresh_runtime_installs_dependencies_sources_and_starts_worker(
    colab_runtime_module: Any,
    vast_ssh_module: Any,
) -> None:
    """A brand-new VM is bootstrapped end to end before the worker answers."""
    runner = _FakeRunner(vast_ssh_module)
    statuses: list[str] = []

    info = _manager(colab_runtime_module, runner, statuses).ensure_worker()

    assert info["runtime_fingerprint"] == FINGERPRINT
    assert runner.uploaded == b"bundle"
    assert ("bash", "-s") in runner.commands
    assert any(command[-1] == "start" for command in runner.commands)
    assert "GPU: NVIDIA L4" in statuses
    assert statuses[-1] == "Colab worker is ready"


def test_current_worker_needs_only_one_probe(
    colab_runtime_module: Any,
    vast_ssh_module: Any,
) -> None:
    """A reused runtime with matching sources skips every setup step."""
    runner = _FakeRunner(vast_ssh_module, worker_fingerprint=FINGERPRINT)

    _manager(colab_runtime_module, runner).ensure_worker()

    assert len(runner.commands) == 1


def test_stale_worker_gets_new_sources_and_a_restart(
    colab_runtime_module: Any,
    vast_ssh_module: Any,
) -> None:
    """Changed worker sources are re-uploaded without reinstalling dependencies."""
    runner = _FakeRunner(vast_ssh_module, worker_fingerprint="0" * 64)
    manager = _manager(colab_runtime_module, runner)
    runner.dependency = manager.configuration.dependency_fingerprint()
    runner.source = "0" * 64

    manager.ensure_worker()

    assert ("bash", "-s") not in runner.commands
    assert runner.uploaded == b"bundle"
    assert any(command[-1] == "restart-worker" for command in runner.commands)


def test_bootstrap_failure_reports_output_tail(
    colab_runtime_module: Any,
    vast_ssh_module: Any,
) -> None:
    """A failed dependency install explains itself with the script's output."""
    runner = _FakeRunner(vast_ssh_module, bootstrap_returncode=1)

    with pytest.raises(colab_runtime_module.ColabRuntimeError, match="resolution failed"):
        _manager(colab_runtime_module, runner).ensure_worker()


def test_bootstrap_script_reuses_colab_torch_by_default(
    colab_runtime_module: Any,
    colab_models_module: Any,
) -> None:
    """The default stack keeps Colab's PyTorch; pinned creates a virtualenv."""
    colab = colab_runtime_module.ColabRuntimeConfiguration(runtime_fingerprint=FINGERPRINT)
    pinned = colab_runtime_module.ColabRuntimeConfiguration(
        runtime_fingerprint=FINGERPRINT,
        torch_source=colab_models_module.ColabTorchSource.PINNED,
    )

    colab_script = colab.bootstrap_script()
    pinned_script = pinned.bootstrap_script()

    assert colab_script.startswith("set -euo pipefail")
    assert "download.pytorch.org" not in colab_script
    assert "--break-system-packages --constraint" in colab_script
    assert "torch-constraints.txt" in colab_script
    assert "--constraint" not in pinned_script
    assert "comfy-kitchen==" in colab_script
    assert "torch.cuda.is_available()" in colab_script
    assert "venv --allow-existing --python 3.13" in pinned_script
    assert "download.pytorch.org/whl/cu130" in pinned_script
    assert colab.dependency_fingerprint() != pinned.dependency_fingerprint()


def test_environment_file_exports_worker_identity(colab_runtime_module: Any) -> None:
    """SSH commands load the worker's PATH, PYTHONPATH, and fingerprint."""
    text = colab_runtime_module.ColabRuntimeConfiguration(
        runtime_fingerprint=FINGERPRINT,
    ).environment_file_text()

    assert text.startswith('export PATH=/opt/comfy-remote/bin:"$PATH"\n')
    assert f"export COMFY_MODAL_RUNTIME_FINGERPRINT={FINGERPRINT}" in text
    assert "export PYTHONPATH=/opt/comfy-remote/repo:/opt/comfy-remote/ComfyUI" in text
    assert "export COMFY_MODAL_LLM_EXECUTION_TARGET=colab" in text


def test_source_bundle_contains_repo_and_comfyui_sources(
    colab_runtime_module: Any,
    tmp_path: Path,
) -> None:
    """The uploaded bundle mirrors the worker image's source layout."""
    repo = tmp_path / "repo"
    (repo / "remote").mkdir(parents=True)
    (repo / "remote" / "ssh_worker.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "README.md").write_text("ignored", encoding="utf-8")
    comfyui = tmp_path / "ComfyUI"
    (comfyui / "comfy").mkdir(parents=True)
    (comfyui / "comfy" / "model.py").write_text("y = 2\n", encoding="utf-8")
    (comfyui / "nodes.py").write_text("z = 3\n", encoding="utf-8")

    payload = colab_runtime_module.build_source_bundle(
        repo_root=repo,
        comfyui_root=comfyui,
    )

    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        names = sorted(archive.getnames())
    assert names == [
        "comfyui/comfy/model.py",
        "comfyui/nodes.py",
        "repo/remote/ssh_worker.py",
    ]


class _FakeCli:
    """Record Colab CLI lifecycle calls."""

    def __init__(self, *, fail_create: bool = False) -> None:
        """Start with no live sessions."""
        self.fail_create = fail_create
        self.block_create: threading.Event | None = None
        self.cancelled_error: type[Exception] = RuntimeError
        self.created: list[tuple[str, str, bool]] = []
        self.stopped: list[str] = []
        self.keepalives: list[str] = []
        self.live: set[str] = set()

    def create_session(
        self,
        name: str,
        *,
        gpu_type: str,
        high_mem: bool,
        cancellation_check: Any = None,
    ) -> None:
        """Record, refuse, or (when told to) block one allocation until cancelled."""
        if self.fail_create:
            raise RuntimeError("allocation refused")
        if self.block_create is not None:
            self.block_create.set()
            while not cancellation_check():
                time.sleep(0.01)
            raise self.cancelled_error("Colab CLI command was cancelled.")
        self.created.append((name, gpu_type, high_mem))
        self.live.add(name)

    def stop_session(self, name: str) -> bool:
        """Record one release."""
        self.stopped.append(name)
        self.live.discard(name)
        return True

    def list_sessions(self) -> tuple[Any, ...]:
        """Return the live sessions."""
        return tuple(
            SimpleNamespace(name=name, endpoint=f"e-{name}", hardware="L4")
            for name in sorted(self.live)
        )

    def keep_alive(self, name: str) -> None:
        """Record one keepalive."""
        self.keepalives.append(name)


class _Clock:
    """Provide a controllable wall clock."""

    def __init__(self) -> None:
        """Start at a fixed epoch."""
        self.now = 1_000_000.0

    def __call__(self) -> float:
        """Return the current time."""
        return self.now


def _lease_manager(
    colab_leases_module: Any,
    tmp_path: Path,
    cli: _FakeCli,
    clock: _Clock | None = None,
) -> Any:
    """Return a lease manager with a temporary registry."""
    return colab_leases_module.ColabLeaseManager(
        cli=cli,  # type: ignore[arg-type]
        registry=colab_leases_module.ColabLeaseRegistry.for_user_directory(tmp_path),
        owner_id="owner",
        clock=clock or _Clock(),
    )


def _profile(colab_models_module: Any, **overrides: Any) -> Any:
    """Return one representative Colab profile."""
    values: dict[str, Any] = {
        "profile_id": "5:3",
        "profile_name": "Colab L4 Pool",
        "gpu_type": "L4",
        "idle_retention_seconds": 600.0,
    }
    values.update(overrides)
    return colab_models_module.ColabResourceProfile(**values)


def test_allocate_records_lease_with_pool_prefixed_environment(
    colab_leases_module: Any,
    colab_models_module: Any,
    tmp_path: Path,
) -> None:
    """A new runtime is persisted with a lane id the UI can promote."""
    cli = _FakeCli()
    manager = _lease_manager(colab_leases_module, tmp_path, cli)

    lease = manager.allocate(_profile(colab_models_module), 0, FINGERPRINT)

    assert lease.session_name.startswith("comfy-colab-l4-pool-s0-")
    assert lease.environment_id == f"colab:5:3:{lease.session_name}"
    assert cli.created == [(lease.session_name, "L4", False)]
    assert manager.registry.get(lease.session_name) is not None


def test_failed_allocation_leaves_no_registry_record(
    colab_leases_module: Any,
    colab_models_module: Any,
    tmp_path: Path,
) -> None:
    """A refused allocation must not leave a phantom lease behind."""
    manager = _lease_manager(colab_leases_module, tmp_path, _FakeCli(fail_create=True))

    with pytest.raises(RuntimeError, match="allocation refused"):
        manager.allocate(_profile(colab_models_module), 0, FINGERPRINT)

    assert manager.registry.load() == ()


def test_refused_allocation_logs_colabs_reason(
    colab_leases_module: Any,
    colab_models_module: Any,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A refused `colab new` must log Colab's own diagnostic, not just "already gone"."""
    cli = _FakeCli()
    reason = (
        "Colab CLI `new` failed with exit status 1: [colab] Too many sessions "
        "for this account"
    )

    def refuse(name: str, **kwargs: Any) -> None:
        """Refuse the allocation the way the CLI wrapper reports it."""
        raise colab_leases_module.ColabCliError(reason)

    cli.create_session = refuse  # type: ignore[method-assign]
    manager = _lease_manager(colab_leases_module, tmp_path, cli)

    with caplog.at_level("WARNING"), pytest.raises(
        colab_leases_module.ColabCliError
    ):
        manager.allocate(_profile(colab_models_module), 2, FINGERPRINT)

    refusal = [
        record.getMessage()
        for record in caplog.records
        if "Colab refused to allocate" in record.getMessage()
    ]
    assert len(refusal) == 1
    assert "slot=2" in refusal[0]
    assert "Too many sessions for this account" in refusal[0]


def test_idle_runtimes_stop_after_retention_but_busy_ones_do_not(
    colab_leases_module: Any,
    colab_models_module: Any,
    tmp_path: Path,
) -> None:
    """Retention restarts when activity finishes and protects active work."""
    cli = _FakeCli()
    clock = _Clock()
    manager = _lease_manager(colab_leases_module, tmp_path, cli, clock)
    profile = _profile(colab_models_module)
    idle = manager.allocate(profile, 0, FINGERPRINT)
    busy = manager.allocate(profile, 1, FINGERPRINT)
    manager.begin_activity(busy.session_name)

    clock.now += 601.0
    stopped = manager.stop_expired()

    assert stopped == (idle.session_name,)
    assert cli.stopped == [idle.session_name]
    manager.finish_activity(busy.session_name)
    clock.now += 599.0
    assert manager.stop_expired() == ()
    clock.now += 2.0
    assert manager.stop_expired() == (busy.session_name,)


def test_reconcile_forgets_sessions_colab_reclaimed(
    colab_leases_module: Any,
    colab_models_module: Any,
    tmp_path: Path,
) -> None:
    """A runtime Colab reclaimed for inactivity disappears from local state."""
    cli = _FakeCli()
    manager = _lease_manager(colab_leases_module, tmp_path, cli)
    lease = manager.allocate(_profile(colab_models_module), 0, FINGERPRINT)
    cli.live.clear()

    assert manager.reconcile() == (lease.session_name,)
    assert manager.registry.load() == ()


def _service(
    colab_service_module: Any,
    colab_leases_module: Any,
    tmp_path: Path,
    cli: _FakeCli,
) -> Any:
    """Return a Colab service over the fake CLI and a temporary user directory."""
    settings = SimpleNamespace(
        app_name="owner",
        modal_gpu="L4",
        custom_nodes_dir=None,
        comfyui_root=None,
        local_storage_root=tmp_path / "storage",
    )
    return colab_service_module.ColabService(
        settings=settings,  # type: ignore[arg-type]
        repo_root=tmp_path,
        user_directory=tmp_path,
        cli=cli,  # type: ignore[arg-type]
        registry=colab_leases_module.ColabLeaseRegistry.for_user_directory(tmp_path),
        runtime_fingerprint=FINGERPRINT,
    )


def test_acquire_allocates_then_reuses_a_ready_runtime(
    colab_service_module: Any,
    colab_leases_module: Any,
    colab_models_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The second prompt reuses the first prompt's warm runtime."""
    prepared: list[str] = []
    monkeypatch.setattr(
        colab_service_module.ColabRuntimeManager,
        "ensure_worker",
        lambda manager: prepared.append(manager.runner.session_name) or {},
    )
    cli = _FakeCli()
    service = _service(colab_service_module, colab_leases_module, tmp_path, cli)
    profile = _profile(colab_models_module)

    first = service.acquire_sync(profile, slot=0)
    second = service.acquire_sync(profile, slot=0)

    assert first.session_name == second.session_name
    assert second.ready_for_work
    assert len(cli.created) == 1
    assert prepared == [first.session_name, first.session_name]
    assert cli.keepalives == [first.session_name, first.session_name]


def test_failed_bootstrap_stops_the_new_runtime(
    colab_service_module: Any,
    colab_leases_module: Any,
    colab_models_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A runtime that cannot be prepared is released instead of billing idly."""

    def fail(_manager: Any) -> dict[str, Any]:
        """Simulate a failed dependency install."""
        raise colab_service_module.ColabCliError("bootstrap failed")

    monkeypatch.setattr(colab_service_module.ColabRuntimeManager, "ensure_worker", fail)
    cli = _FakeCli()
    service = _service(colab_service_module, colab_leases_module, tmp_path, cli)

    with pytest.raises(colab_service_module.ColabCliError, match="bootstrap failed"):
        service.acquire_sync(_profile(colab_models_module), slot=0)

    assert cli.stopped == [cli.created[0][0]]
    assert service.registry.load() == ()


def test_scheduling_state_prices_profile_and_marks_cold_start(
    colab_service_module: Any,
    colab_leases_module: Any,
    colab_models_module: Any,
    execution_environments_module: Any,
    tmp_path: Path,
) -> None:
    """Planner state carries GPU memory, price, and an allocation penalty."""
    service = _service(colab_service_module, colab_leases_module, tmp_path, _FakeCli())
    profile = _profile(colab_models_module, maximum_instances=3)

    state = service.scheduling_state(profile)

    assert state.provider is execution_environments_module.ExecutionProvider.COLAB
    assert state.environment_id == "colab:5:3"
    assert state.cost_usd_per_second == pytest.approx(profile.hourly_cost_usd / 3600)
    assert state.capabilities.gpus[0].total_vram_bytes == profile.vram_bytes
    assert state.maximum_workers == 3
    assert state.cold_start_seconds > 0


def test_reaper_cycle_stops_expired_and_pings_retained_runtimes(
    colab_service_module: Any,
    colab_leases_module: Any,
    colab_models_module: Any,
    tmp_path: Path,
) -> None:
    """Retained runtimes get kernel keepalives; expired ones are stopped."""
    cli = _FakeCli()
    clock = _Clock()
    manager = _lease_manager(colab_leases_module, tmp_path, cli, clock)
    short = manager.allocate(_profile(colab_models_module), 0, FINGERPRINT)
    long = manager.allocate(
        _profile(colab_models_module, idle_retention_seconds=7200.0),
        1,
        FINGERPRINT,
    )
    for lease in (short, long):
        manager.mark_ready(
            lease.session_name,
            runtime_fingerprint=FINGERPRINT,
            profile=_profile(
                colab_models_module,
                idle_retention_seconds=lease.idle_retention_seconds,
            ),
        )
    clock.now += 1200.0

    colab_service_module.run_colab_reaper_cycle(manager)

    assert cli.stopped == [short.session_name]
    assert cli.keepalives == [long.session_name]


def test_prepare_selected_capacity_binds_components_to_runtimes(
    colab_scheduling_module: Any,
    colab_models_module: Any,
    colab_leases_module: Any,
    execution_environments_module: Any,
    remote_configurations_module: Any,
    tmp_path: Path,
) -> None:
    """Only planned Colab slots are acquired and assignments move to them."""
    profile = _profile(colab_models_module)
    configuration = remote_configurations_module.ColabRemoteConfiguration(
        configuration_id=profile.profile_id,
        display_name=profile.profile_name,
        profile=profile,
    )
    configuration_set = remote_configurations_module.RemoteConfigurationSet(
        (configuration,)
    )
    provider = execution_environments_module.ExecutionProvider
    assignment = execution_environments_module.ExecutionAssignment(
        environment_id=profile.environment_id,
        provider=provider.COLAB,
        predicted_cost_usd=0.01,
        predicted_completion_seconds=60.0,
        reasons=("cheapest",),
        configuration_id=profile.profile_id,
        capacity_slot_index=0,
    )
    manager = _lease_manager(colab_leases_module, tmp_path, _FakeCli())
    lease = manager.allocate(profile, 0, FINGERPRINT)
    acquired: list[tuple[str, int]] = []

    class Service:
        """Return the pre-allocated lease for the requested slot."""

        def acquire_sync(
            self,
            requested: Any,
            *,
            slot: int,
            status_callback: Any,
            cancellation_check: Any = None,
        ) -> Any:
            """Record one acquisition."""
            acquired.append((requested.profile_id, slot))
            status_callback("Allocating")
            return lease

    statuses: list[tuple[str, str]] = []
    assignments = {"10": assignment}
    leases = colab_scheduling_module.prepare_selected_colab_capacity(
        assignments=assignments,
        configuration_set=configuration_set,
        colab_service=Service(),
        environment_status_callback=lambda env, message, _c, _t: statuses.append(
            (env, message)
        ),
    )

    assert acquired == [("5:3", 0)]
    assert leases == {lease.environment_id: lease}
    assert assignments["10"].environment_id == lease.environment_id
    assert statuses[0] == ("colab:5:3", "Allocating")
    assert statuses[-1][0] == lease.environment_id


def test_unavailable_cli_yields_unavailable_candidate(
    colab_scheduling_module: Any,
    colab_models_module: Any,
    execution_environments_module: Any,
    remote_configurations_module: Any,
) -> None:
    """Without the CLI the pool stays visible but unschedulable, with a reason."""
    profile = _profile(colab_models_module)
    configuration = remote_configurations_module.ColabRemoteConfiguration(
        configuration_id=profile.profile_id,
        display_name=profile.profile_name,
        profile=profile,
    )

    state = colab_scheduling_module.colab_candidate_environment(
        configuration,
        colab_service=None,
        unavailable_reason="The Google Colab CLI is not installed.",
    )

    assert state.health is execution_environments_module.EnvironmentHealth.UNAVAILABLE
    assert state.unavailable_reason == "The Google Colab CLI is not installed."


def test_executor_resolves_session_from_payload(
    colab_executor_module: Any,
    colab_leases_module: Any,
    colab_models_module: Any,
    colab_runtime_module: Any,
    tmp_path: Path,
) -> None:
    """The executor finds the planned runtime and refuses unknown sessions."""
    manager = _lease_manager(colab_leases_module, tmp_path, _FakeCli())
    lease = manager.allocate(_profile(colab_models_module), 0, FINGERPRINT)
    manager.mark_ready(
        lease.session_name,
        runtime_fingerprint=FINGERPRINT,
        profile=_profile(colab_models_module),
    )
    client = colab_executor_module.ColabExecutorClient(
        registry=manager.registry,
        lease_manager=manager,
        runtime_configuration=colab_runtime_module.ColabRuntimeConfiguration(
            runtime_fingerprint=FINGERPRINT,
        ),
        source_bundle=lambda: b"",
        colab_cli=SimpleNamespace(),  # type: ignore[arg-type]
        user_directory=tmp_path,
        runner_factory=lambda _lease: SimpleNamespace(),  # type: ignore[arg-type]
    )

    resolved, _runner, _runtime = client._runtime(
        {"execution_environment_id": lease.environment_id}
    )
    prepared = client._prepare_payload({}, b"inputs")

    assert resolved.session_name == lease.session_name
    assert prepared["execution_provider"] == "colab"
    assert client._staging_cache_key(resolved) == f"colab:{lease.session_name}"
    with pytest.raises(
        colab_executor_module.DirectWorkerInvocationError,
        match="not present in the local registry",
    ):
        client._runtime({"colab_session_name": "comfy-gone-s0-000000"})
    assert replace(lease, slot=1).environment_id == lease.environment_id


def test_reaper_resumes_at_startup_only_when_runtimes_remain(
    colab_service_module: Any,
    colab_leases_module: Any,
    colab_models_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A restart re-arms idle cleanup for runtimes left by the previous process."""
    started: list[Any] = []
    settings = SimpleNamespace(app_name="owner")
    monkeypatch.setattr(
        colab_service_module,
        "discover_comfyui_user_directory",
        lambda _settings: tmp_path,
    )
    monkeypatch.setattr(
        colab_service_module,
        "find_colab_binary",
        lambda _user_directory: Path("/opt/bin/colab"),
    )
    monkeypatch.setattr(
        colab_service_module.ColabCli,
        "from_environment",
        classmethod(lambda _cls, binary: _FakeCli()),
    )
    monkeypatch.setattr(colab_service_module, "start_colab_lease_reaper", started.append)

    assert colab_service_module.resume_colab_lease_reaper(settings) is False
    _lease_manager(colab_leases_module, tmp_path, _FakeCli()).allocate(
        _profile(colab_models_module),
        0,
        FINGERPRINT,
    )
    assert colab_service_module.resume_colab_lease_reaper(settings) is True
    assert started[0].owner_id == "owner"


class _CancelAfter:
    """Report cancellation once an event fires, like the queue's cancel button."""

    def __init__(self) -> None:
        """Start uncancelled."""
        self.event = threading.Event()

    def __call__(self) -> bool:
        """Return whether cancellation was requested."""
        return self.event.is_set()


def test_cli_cancellation_terminates_a_running_command(
    colab_cli_module: Any,
    tmp_path: Path,
) -> None:
    """A long `colab new` is terminated promptly instead of blocking the prompt."""
    binary = tmp_path / "colab"
    binary.write_text("#!/bin/sh\nsleep 30\n", encoding="utf-8")
    binary.chmod(0o755)
    cli = colab_cli_module.ColabCli(binary=binary)
    cancel = _CancelAfter()
    threading.Timer(0.3, cancel.event.set).start()
    started = time.monotonic()

    with pytest.raises(colab_cli_module.ColabCliCancelledError):
        cli.create_session("comfy-test-s0-abc123", gpu_type="H100", high_mem=False, cancellation_check=cancel)

    assert time.monotonic() - started < 5.0


def _blocking_cli(colab_cli_module: Any) -> _FakeCli:
    """Return a fake CLI whose allocation waits until it is cancelled."""
    cli = _FakeCli()
    cli.block_create = threading.Event()
    cli.cancelled_error = colab_cli_module.ColabCliCancelledError
    return cli


def test_cancelled_allocation_releases_the_runtime_and_forgets_it(
    colab_cli_module: Any,
    colab_leases_module: Any,
    colab_models_module: Any,
    tmp_path: Path,
) -> None:
    """Colab may already have assigned the runtime, so cancellation stops it too."""
    cli = _blocking_cli(colab_cli_module)
    manager = _lease_manager(colab_leases_module, tmp_path, cli)
    cancel = _CancelAfter()
    cancel.event.set()

    with pytest.raises(colab_cli_module.ColabCliCancelledError):
        manager.allocate(_profile(colab_models_module), 0, FINGERPRINT, cancellation_check=cancel)

    assert len(cli.stopped) == 1
    assert manager.registry.load() == ()


def test_reaper_leaves_a_runtime_alone_while_it_is_being_allocated(
    colab_cli_module: Any,
    colab_leases_module: Any,
    colab_models_module: Any,
    tmp_path: Path,
) -> None:
    """`colab sessions` omits a runtime until `colab new` returns; that is not a reclaim."""
    cli = _blocking_cli(colab_cli_module)
    clock = _Clock()
    manager = _lease_manager(colab_leases_module, tmp_path, cli, clock)
    cancel = _CancelAfter()
    errors: list[BaseException] = []

    def allocate() -> None:
        """Allocate on a worker thread, as a queued prompt would."""
        try:
            manager.allocate(_profile(colab_models_module), 0, FINGERPRINT, cancellation_check=cancel)
        except colab_cli_module.ColabCliCancelledError as exc:
            errors.append(exc)

    worker = threading.Thread(target=allocate)
    worker.start()
    assert cli.block_create.wait(5.0)
    clock.now += 10_000.0

    assert manager.reconcile() == ()
    assert manager.stop_expired() == ()
    assert len(manager.registry.load()) == 1
    cancel.event.set()
    worker.join(5.0)
    assert errors and manager.registry.load() == ()


def test_waiting_for_a_busy_slot_can_be_cancelled(
    colab_service_module: Any,
    colab_leases_module: Any,
    colab_models_module: Any,
    tmp_path: Path,
) -> None:
    """A prompt queued behind another prompt's allocation still cancels at once."""
    service = _service(colab_service_module, colab_leases_module, tmp_path, _FakeCli())
    profile = _profile(colab_models_module)
    cancel = _CancelAfter()
    cancel.event.set()

    with service.lease_manager.slot_lock(profile.profile_id, 0):
        with pytest.raises(colab_service_module.SyncCancelledError):
            service.acquire_sync(profile, slot=0, cancellation_check=cancel)


def test_cancelled_bootstrap_releases_a_new_runtime_but_keeps_a_warm_one(
    colab_service_module: Any,
    colab_leases_module: Any,
    colab_models_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A half-built runtime is stopped; a healthy reused one stays for the next prompt."""
    cancelled = {"value": False}

    def ensure_worker(_manager: Any) -> dict[str, Any]:
        """Prepare normally, or fail the way a cancelled SSH command does."""
        if cancelled["value"]:
            raise colab_service_module.VastSshCancelledError("cancelled")
        return {}

    monkeypatch.setattr(colab_service_module.ColabRuntimeManager, "ensure_worker", ensure_worker)
    cli = _FakeCli()
    service = _service(colab_service_module, colab_leases_module, tmp_path, cli)
    profile = _profile(colab_models_module)
    warm = service.acquire_sync(profile, slot=0)
    cancelled["value"] = True

    with pytest.raises(colab_service_module.SyncCancelledError):
        service.acquire_sync(profile, slot=0)
    assert cli.stopped == []
    assert service.registry.get(warm.session_name) is not None

    with pytest.raises(colab_service_module.SyncCancelledError):
        service.acquire_sync(profile, slot=1)
    assert cli.stopped == [cli.created[-1][0]]


def test_cancellation_kills_the_bootstrap_shell(
    colab_runtime_module: Any,
    vast_ssh_module: Any,
) -> None:
    """The dependency install stops as soon as the prompt is cancelled."""

    class _SleepingRunner:
        """Start a shell that would run for a long time."""

        def popen(self, _argv: Any) -> subprocess.Popen[bytes]:
            """Return a long-running local process in place of SSH."""
            return subprocess.Popen(
                ["sh", "-c", "cat >/dev/null; exec sleep 30"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

    cancel = _CancelAfter()
    threading.Timer(0.3, cancel.event.set).start()
    started = time.monotonic()

    with pytest.raises(vast_ssh_module.VastSshCancelledError):
        colab_runtime_module._run_streamed_script(
            _SleepingRunner(),  # type: ignore[arg-type]
            "echo hi",
            timeout_seconds=60.0,
            status_callback=lambda _message: None,
            cancellation_check=cancel,
        )

    assert time.monotonic() - started < 5.0


def test_asset_upload_holds_the_runtime_busy_against_the_reaper(
    colab_service_module: Any,
    colab_leases_module: Any,
    colab_models_module: Any,
    settings_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A long model upload must not let the idle reaper stop the runtime it fills."""
    monkeypatch.setattr(
        colab_service_module,
        "VastSshVolumeBackend",
        lambda *_args, **_kwargs: object(),
    )
    cli = _FakeCli()
    clock = _Clock()
    manager = _lease_manager(colab_leases_module, tmp_path, cli, clock)
    lease = manager.allocate(_profile(colab_models_module, idle_retention_seconds=120.0), 0, FINGERPRINT)
    service = SimpleNamespace(
        settings=settings_module.ModalSyncSettings(
            app_name="owner",
            auto_deploy=True,
            allow_ephemeral_fallback=False,
            enable_memory_snapshot=True,
            enable_gpu_memory_snapshot=False,
            execution_mode="colab",
            sync_custom_nodes=False,
            volume_name="volume",
            route_path="/modal/queue_prompt",
            marker_property="is_modal_remote",
            local_storage_root=tmp_path / "storage",
            remote_storage_root="/storage",
            custom_nodes_archive_name="custom_nodes_bundle.zip",
            comfyui_root=None,
            custom_nodes_dir=None,
        ),
        lease_manager=manager,
        huggingface_asset_registry=None,
        huggingface_asset_discovery=None,
        r2_cache=None,
        _runner=lambda _lease: object(),
        runtime_configuration=lambda _source: SimpleNamespace(
            storage_root=PurePosixPath("/storage")
        ),
    )

    engine = colab_service_module.ColabService.sync_engine(service, lease)

    assert engine.remote_activity is not None
    with engine.remote_activity():
        clock.now += 600.0
        assert manager.stop_expired() == ()
    clock.now += 119.0
    assert manager.stop_expired() == ()
    clock.now += 2.0
    assert manager.stop_expired() == (lease.session_name,)


def test_environment_asset_preparation_runs_inside_the_remote_activity_hold(
    prompt_interception_module: Any,
) -> None:
    """Every upload for one environment happens while its machine is held busy."""
    events: list[str] = []

    @contextmanager
    def remote_activity() -> Iterator[None]:
        """Record when the machine is held and released."""
        events.append("hold")
        yield
        events.append("release")

    def create_request_asset_cache(inputs: Iterator[Any]) -> object:
        """Record the asset scan that precedes uploads."""
        list(inputs)
        events.append("sync")
        return object()

    sync_engine = SimpleNamespace(
        remote_activity=remote_activity,
        preflight_r2_access=lambda **_kwargs: events.append("preflight"),
        create_request_asset_cache=create_request_asset_cache,
    )

    prompt_interception_module._prepare_environment_assets(
        environment_id="colab:5:3:session",
        components=(),
        sync_engine=sync_engine,
        engine_lock=threading.Lock(),
        rewritten_prompt={},
        sync_custom_nodes=False,
        completion_message="done",
        status_callback=None,
        environment_status_callback=None,
    )

    assert events == ["hold", "preflight", "sync", "release"]


def test_startup_clears_busy_counts_left_by_a_killed_process(
    colab_service_module: Any,
    colab_leases_module: Any,
    colab_models_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A restart mid-workflow must not leave a runtime marked busy and billing forever."""
    cli = _FakeCli()
    clock = _Clock()
    manager = _lease_manager(colab_leases_module, tmp_path, cli, clock)
    mine = manager.allocate(_profile(colab_models_module, idle_retention_seconds=1200.0), 0, FINGERPRINT)
    theirs = manager.allocate(_profile(colab_models_module), 1, FINGERPRINT)
    manager.registry.update(theirs.session_name, lambda lease: replace(lease, owner_id="other"))
    manager.begin_activity(mine.session_name)
    manager.begin_activity(theirs.session_name)
    clock.now += 3000.0
    assert manager.stop_expired() == ()

    started: list[Any] = []
    monkeypatch.setattr(colab_service_module, "discover_comfyui_user_directory", lambda _s: tmp_path)
    monkeypatch.setattr(colab_service_module, "find_colab_binary", lambda _d: Path("/opt/bin/colab"))
    monkeypatch.setattr(
        colab_service_module.ColabCli,
        "from_environment",
        classmethod(lambda _cls, binary: cli),
    )
    monkeypatch.setattr(colab_service_module, "start_colab_lease_reaper", started.append)

    assert colab_service_module.resume_colab_lease_reaper(SimpleNamespace(app_name="owner"))

    assert manager.registry.get(mine.session_name).active_invocations == 0
    assert manager.registry.get(theirs.session_name).active_invocations == 1
    assert manager.stop_expired() == (mine.session_name,)
