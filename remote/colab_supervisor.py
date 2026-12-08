"""Process supervisor for the direct ComfyUI worker inside a Colab runtime.

Colab runtimes have no provider API key inside the VM, so unlike Vast there is
no in-instance watchdog: the local controller stops idle runtimes itself.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

from .vast_supervisor import (
    DEFAULT_LOG_ROOT,
    DEFAULT_RUN_ROOT,
    ManagedProcess,
    start_process,
    status_payload,
    stop_process,
)

logger = logging.getLogger(__name__)


def colab_worker_process(
    *,
    run_root: Path = DEFAULT_RUN_ROOT,
    log_root: Path = DEFAULT_LOG_ROOT,
) -> ManagedProcess:
    """Return the single supervised worker process specification."""
    return ManagedProcess(
        name="worker",
        argv=(sys.executable, "-m", "remote.ssh_worker", "serve"),
        pid_path=run_root / "colab-worker.pid",
        log_path=log_root / "colab-worker.log",
    )


def _parser() -> argparse.ArgumentParser:
    """Return the supervisor command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "status", "restart-worker", "stop"))
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--log-root", type=Path, default=DEFAULT_LOG_ROOT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Start, inspect, restart, or stop the Colab worker process."""
    arguments = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    worker = colab_worker_process(
        run_root=arguments.run_root,
        log_root=arguments.log_root,
    )
    if arguments.command == "start":
        start_process(worker)
    elif arguments.command == "restart-worker":
        stop_process(worker)
        start_process(worker)
    elif arguments.command == "stop":
        stop_process(worker)
    print(json.dumps(status_payload((worker,)), sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - remote process entrypoint.
    raise SystemExit(main())


__all__ = ["colab_worker_process", "main"]
