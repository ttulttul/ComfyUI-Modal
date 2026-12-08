"""Google Colab CLI installation and sign-in routes for the configuration node."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from aiohttp import web

if __package__:
    from .colab_cli import ColabCli, ColabCliError
    from .colab_leases import ColabLeaseManager, ColabLeaseRegistry
    from .colab_cli_install import (
        ensure_colab_cli,
        ensure_colab_ssh_identity,
        find_colab_binary,
    )
    from .colab_login import ColabAuthStatus, ColabLoginManager
    from .route_context import RouteContext
    from .settings import discover_comfyui_user_directory
else:  # pragma: no cover - flat import inside the Modal container.
    from colab_cli import ColabCli, ColabCliError
    from colab_leases import ColabLeaseManager, ColabLeaseRegistry
    from colab_cli_install import (
        ensure_colab_cli,
        ensure_colab_ssh_identity,
        find_colab_binary,
    )
    from colab_login import ColabAuthStatus, ColabLoginManager
    from route_context import RouteContext
    from settings import discover_comfyui_user_directory

logger = logging.getLogger(__name__)

COLAB_STATUS_ROUTE = "/remote/colab/status"
COLAB_LOGIN_START_ROUTE = "/remote/colab/login/start"
COLAB_LOGIN_COMPLETE_ROUTE = "/remote/colab/login/complete"
COLAB_LOGIN_CANCEL_ROUTE = "/remote/colab/login/cancel"
COLAB_LOGOUT_ROUTE = "/remote/colab/logout"
_STATUS_CACHE_SECONDS = 30.0


class ColabAccountController:
    """Install the CLI and run sign-in on behalf of the configuration node."""

    def __init__(
        self,
        user_directory: Path | None,
        login_manager: ColabLoginManager | None = None,
        *,
        owner_id: str = "",
    ) -> None:
        """Bind the controller to the ComfyUI user directory and lease owner."""
        self.user_directory = user_directory
        self.owner_id = owner_id
        self.login_manager = login_manager or ColabLoginManager()
        self._cached_status: tuple[float, dict[str, Any]] | None = None

    def _require_user_directory(self) -> Path:
        """Return the user directory or explain why Colab cannot be managed."""
        if self.user_directory is None:
            raise ColabCliError(
                "Google Colab requires a persistent ComfyUI user directory."
            )
        return self.user_directory

    def status(self, *, refresh: bool = False) -> dict[str, Any]:
        """Report installation and sign-in state without installing anything."""
        cached = self._cached_status
        if not refresh and cached is not None and time.monotonic() - cached[0] < _STATUS_CACHE_SECONDS:
            return cached[1]
        user_directory = self._require_user_directory()
        binary = find_colab_binary(user_directory)
        if binary is None:
            payload = {"installed": False, **ColabAuthStatus(connected=False).to_dict()}
        else:
            auth = self.login_manager.status(ColabCli.from_environment(binary=binary))
            payload = {"installed": True, **auth.to_dict()}
        self._cached_status = (time.monotonic(), payload)
        return payload

    def start_login(self) -> dict[str, Any]:
        """Install the CLI if needed and begin the Google sign-in."""
        user_directory = self._require_user_directory()
        cli = ensure_colab_cli(user_directory)
        ensure_colab_ssh_identity(user_directory)
        self._cached_status = None
        start = self.login_manager.start(cli)
        if start.authorization_url is not None:
            return {"installed": True, "authorization_url": start.authorization_url}
        assert start.status is not None
        return self._remember({"installed": True, **start.status.to_dict()})

    def complete_login(self, authorization_code: str) -> dict[str, Any]:
        """Finish a waiting sign-in with the code Google displayed."""
        status = self.login_manager.complete(authorization_code)
        return self._remember({"installed": True, **status.to_dict()})

    def logout(self) -> dict[str, Any]:
        """Release this ComfyUI's Colab runtimes, then clear the CLI's token.

        `colab logout` leaves runtimes running, and a signed-out CLI can no
        longer stop them, so retained runtimes would keep spending compute
        units with nothing left to reap them.
        """
        user_directory = self._require_user_directory()
        binary = find_colab_binary(user_directory)
        if binary is None:
            self.login_manager.cancel()
            return self._remember({"installed": False, **ColabAuthStatus(connected=False).to_dict()})
        cli = ColabCli.from_environment(binary=binary)
        released = self._release_runtimes(cli, user_directory)
        status = self.login_manager.logout(cli)
        return self._remember({"installed": True, **status.to_dict(), "released_runtimes": released})

    def _release_runtimes(self, cli: ColabCli, user_directory: Path) -> int:
        """Stop every managed runtime, refusing while a workflow is using one."""
        registry = ColabLeaseRegistry.for_user_directory(user_directory)
        leases = registry.load()
        busy = [lease.session_name for lease in leases if lease.active_invocations > 0]
        if busy:
            raise ColabCliError(
                "A workflow is still running on Colab runtime "
                f"{', '.join(busy)}. Sign out after it finishes."
            )
        manager = ColabLeaseManager(cli=cli, registry=registry, owner_id=self.owner_id)
        for lease in leases:
            logger.info("Stopping Colab runtime session=%s before signing out.", lease.session_name)
            manager.stop(lease.session_name)
        return len(leases)

    def _remember(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Cache one freshly observed status payload."""
        self._cached_status = (time.monotonic(), payload)
        return payload


def register_colab_routes(prompt_server: Any, ctx: RouteContext) -> None:
    """Register Colab CLI status, install-and-login, and sign-in completion routes."""
    controller = ColabAccountController(
        discover_comfyui_user_directory(ctx.settings),
        owner_id=ctx.settings.app_name,
    )

    @prompt_server.routes.post(COLAB_STATUS_ROUTE)
    async def colab_status(request: web.Request) -> web.Response:
        """Return whether the CLI is installed and signed in, without installing it."""
        refresh = request.query.get("refresh") == "1"
        return await _respond(lambda: controller.status(refresh=refresh))

    @prompt_server.routes.post(COLAB_LOGIN_START_ROUTE)
    async def colab_login_start(request: web.Request) -> web.Response:
        """Install the CLI when missing and return Google's sign-in URL."""
        del request
        return await _respond(controller.start_login)

    @prompt_server.routes.post(COLAB_LOGIN_COMPLETE_ROUTE)
    async def colab_login_complete(request: web.Request) -> web.Response:
        """Pass the pasted authorization code to the waiting CLI."""
        try:
            payload = await request.json()
            if not isinstance(payload, Mapping):
                raise TypeError("Colab sign-in completion must be a JSON object.")
            code = str(payload.get("code") or "")
        except (TypeError, json.JSONDecodeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return await _respond(lambda: controller.complete_login(code))

    @prompt_server.routes.post(COLAB_LOGIN_CANCEL_ROUTE)
    async def colab_login_cancel(request: web.Request) -> web.Response:
        """Abandon a waiting sign-in."""
        del request
        return await _respond(lambda: {"cancelled": controller.login_manager.cancel()})

    @prompt_server.routes.post(COLAB_LOGOUT_ROUTE)
    async def colab_logout(request: web.Request) -> web.Response:
        """Stop managed runtimes and sign the Colab CLI out of Google."""
        del request
        return await _respond(controller.logout)


async def _respond(operation: Callable[[], dict[str, Any]]) -> web.Response:
    """Run one blocking controller operation and map failures to JSON errors."""
    try:
        payload = await asyncio.to_thread(operation)
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    except ColabCliError as exc:
        logger.warning("Colab account operation failed: %s", exc)
        return web.json_response({"error": str(exc)}, status=502)
    return web.json_response(payload)


__all__ = [
    "COLAB_LOGIN_CANCEL_ROUTE",
    "COLAB_LOGIN_COMPLETE_ROUTE",
    "COLAB_LOGIN_START_ROUTE",
    "COLAB_LOGOUT_ROUTE",
    "COLAB_STATUS_ROUTE",
    "ColabAccountController",
    "register_colab_routes",
]
