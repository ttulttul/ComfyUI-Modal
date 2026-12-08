"""Tests for Colab CLI auto-installation, sign-in, and the account routes."""

from __future__ import annotations

import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

AUTH_URL = "https://accounts.google.com/o/oauth2/auth?client_id=test&scope=colab"
VALID_CODE = "4/0AeanS0aValidCode_123"
FAKE_COLAB_SCRIPT = f"""#!{sys.executable}
import pathlib, sys
token = pathlib.Path(__file__).with_name("token")
if sys.argv[-1] != "whoami":
    raise SystemExit(2)
if not token.exists():
    print("\\nTo authorize colab-cli, visit this URL in any browser:\\n", file=sys.stderr)
    print("  {AUTH_URL}\\n", file=sys.stderr, flush=True)
    code = input("Enter the authorization code: ").strip()
    if code != "{VALID_CODE}":
        print("oauthlib.oauth2.rfc6749.errors.InvalidGrantError: (invalid_grant) Malformed auth code.", file=sys.stderr)
        raise SystemExit(1)
    token.write_text("token")
print("Auth provider: oauth2")
print("Email:         person@example.com")
"""


def _fake_colab(directory: Path, *, signed_in: bool = False) -> Path:
    """Write an executable stand-in for `colab whoami`."""
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / "colab"
    binary.write_text(FAKE_COLAB_SCRIPT, encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    if signed_in:
        (directory / "token").write_text("token", encoding="utf-8")
    return binary


def _cli(colab_cli_module: Any, binary: Path) -> Any:
    """Return a ColabCli for one binary."""
    return colab_cli_module.ColabCli(binary=binary)


def test_login_round_trip_passes_code_to_the_waiting_cli(
    colab_cli_module: Any,
    colab_login_module: Any,
    tmp_path: Path,
) -> None:
    """Start returns Google's URL; the pasted code finishes the CLI's own flow."""
    cli = _cli(colab_cli_module, _fake_colab(tmp_path / "bin"))
    manager = colab_login_module.ColabLoginManager()

    assert manager.status(cli).connected is False
    start = manager.start(cli)
    status = manager.complete(VALID_CODE)

    assert start.authorization_url == AUTH_URL
    assert status.connected is True
    assert status.email == "person@example.com"
    assert manager.status(cli).email == "person@example.com"


def test_rejected_code_reports_the_cli_error(
    colab_cli_module: Any,
    colab_login_module: Any,
    tmp_path: Path,
) -> None:
    """A wrong code surfaces Google's rejection instead of a generic failure."""
    cli = _cli(colab_cli_module, _fake_colab(tmp_path / "bin"))
    manager = colab_login_module.ColabLoginManager()
    manager.start(cli)

    status = manager.complete("4/0AeanS0aWrongCode_999")

    assert status.connected is False
    assert "Google rejected that authorization code" in status.detail


def test_start_when_already_signed_in_needs_no_code(
    colab_cli_module: Any,
    colab_login_module: Any,
    tmp_path: Path,
) -> None:
    """With a stored token the CLI finishes immediately and reports the account."""
    cli = _cli(colab_cli_module, _fake_colab(tmp_path / "bin", signed_in=True))

    start = colab_login_module.ColabLoginManager().start(cli)

    assert start.authorization_url is None
    assert start.status.email == "person@example.com"


def test_complete_without_a_waiting_sign_in_is_rejected(
    colab_login_module: Any,
    colab_cli_module: Any,
) -> None:
    """A stale dialog cannot send a code to nothing."""
    with pytest.raises(colab_cli_module.ColabCliError, match="Click Login again"):
        colab_login_module.ColabLoginManager().complete(VALID_CODE)


def test_malformed_code_is_rejected_before_reaching_the_cli(
    colab_login_module: Any,
) -> None:
    """Pasted text with spaces or shell characters is refused outright."""
    with pytest.raises(ValueError, match="authorization code"):
        colab_login_module.ColabLoginManager().complete("not a code; rm -rf")


def test_cancel_kills_the_waiting_cli(
    colab_cli_module: Any,
    colab_login_module: Any,
    tmp_path: Path,
) -> None:
    """Cancelling the dialog leaves no orphaned sign-in process."""
    cli = _cli(colab_cli_module, _fake_colab(tmp_path / "bin"))
    manager = colab_login_module.ColabLoginManager()
    manager.start(cli)
    process = manager._pending.process

    assert manager.cancel() is True
    assert process.poll() is not None
    assert manager.cancel() is False


class _RecordingInstaller:
    """Record install commands and create the managed binary on the last step."""

    def __init__(self, binary: Path, *, fail: bool = False) -> None:
        """Remember where the install should place `colab`."""
        self.binary = binary
        self.fail = fail
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        """Record one command and simulate its effect."""
        self.commands.append(command)
        if self.fail:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="No matching distribution")
        if "install" in command:
            self.binary.parent.mkdir(parents=True, exist_ok=True)
            _fake_colab(self.binary.parent)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")


def _isolate_cli_lookup(
    colab_cli_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    home: Path,
) -> None:
    """Hide any real `colab` on this machine from binary resolution."""
    monkeypatch.setattr(colab_cli_module.shutil, "which", lambda _name: None)
    monkeypatch.setattr(colab_cli_module.Path, "home", lambda: home)
    monkeypatch.delenv("COMFY_MODAL_COLAB_CLI", raising=False)


def test_missing_cli_is_installed_into_a_private_venv_with_uv(
    colab_cli_module: Any,
    colab_cli_install_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The node installs the CLI itself, preferring uv and Python 3.12+."""
    _isolate_cli_lookup(colab_cli_module, monkeypatch, tmp_path / "home")
    monkeypatch.setattr(
        colab_cli_install_module.shutil,
        "which",
        lambda name: "/usr/bin/uv" if name == "uv" else None,
    )
    binary = colab_cli_install_module.managed_colab_binary(tmp_path)
    installer = _RecordingInstaller(binary)

    cli = colab_cli_install_module.ensure_colab_cli(tmp_path, environment={}, run=installer)
    again = colab_cli_install_module.ensure_colab_cli(tmp_path, environment={}, run=installer)

    venv = str(binary.parent.parent)
    assert installer.commands == [
        ["/usr/bin/uv", "venv", "--allow-existing", "--python", ">=3.12", venv],
        [
            "/usr/bin/uv",
            "pip",
            "install",
            "--python",
            f"{venv}/bin/python",
            "google-colab-cli>=0.8.1",
        ],
    ]
    assert cli.binary == binary.resolve()
    assert again.binary == binary.resolve()


def test_install_without_uv_uses_comfyui_python(
    colab_cli_install_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Without uv the venv comes from ComfyUI's own interpreter (3.12+ here)."""
    monkeypatch.setattr(colab_cli_install_module.shutil, "which", lambda _name: None)
    binary = colab_cli_install_module.managed_colab_binary(tmp_path)
    installer = _RecordingInstaller(binary)

    colab_cli_install_module.install_colab_cli(tmp_path, environment={}, run=installer)

    assert installer.commands[0] == [sys.executable, "-m", "venv", str(binary.parent.parent)]
    assert installer.commands[1][-1] == "google-colab-cli>=0.8.1"


def test_failed_install_reports_the_installer_output(
    colab_cli_module: Any,
    colab_cli_install_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An offline or blocked install explains what the package manager said."""
    monkeypatch.setattr(colab_cli_install_module.shutil, "which", lambda _name: None)
    installer = _RecordingInstaller(
        colab_cli_install_module.managed_colab_binary(tmp_path),
        fail=True,
    )

    with pytest.raises(colab_cli_module.ColabCliError, match="No matching distribution"):
        colab_cli_install_module.install_colab_cli(tmp_path, environment={}, run=installer)


def test_dedicated_ssh_key_is_created_only_without_a_usable_key(
    colab_cli_install_module: Any,
    tmp_path: Path,
) -> None:
    """Colab rejects RSA, so an RSA-only user gets a private ed25519 key."""
    if shutil.which("ssh-keygen") is None:
        pytest.skip("ssh-keygen is not installed")
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_rsa.pub").write_text("ssh-rsa AAAA", encoding="utf-8")

    key = colab_cli_install_module.ensure_colab_ssh_identity(tmp_path / "user", home=home)

    assert key is not None
    assert key.is_file()
    assert key.with_suffix(".pub").read_text(encoding="utf-8").startswith("ssh-ed25519 ")
    (home / ".ssh" / "id_ed25519.pub").write_text("ssh-ed25519 AAAA", encoding="utf-8")
    assert colab_cli_install_module.ensure_colab_ssh_identity(tmp_path / "user", home=home) is None


def test_account_controller_reports_install_and_sign_in_state(
    colab_cli_module: Any,
    colab_cli_install_module: Any,
    routes_colab_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Status never installs; Login installs, signs in, and refreshes the status."""
    _isolate_cli_lookup(colab_cli_module, monkeypatch, tmp_path / "home")
    binary = colab_cli_install_module.managed_colab_binary(tmp_path)
    installer = _RecordingInstaller(binary)
    monkeypatch.setattr(colab_cli_install_module.shutil, "which", lambda _name: None)
    monkeypatch.setattr(
        routes_colab_module,
        "ensure_colab_cli",
        lambda user_directory: colab_cli_install_module.ensure_colab_cli(
            user_directory,
            environment={},
            run=installer,
        ),
    )
    monkeypatch.setattr(routes_colab_module, "ensure_colab_ssh_identity", lambda _user: None)
    controller = routes_colab_module.ColabAccountController(tmp_path)

    before = controller.status()
    started = controller.start_login()
    finished = controller.complete_login(VALID_CODE)

    assert before == {"installed": False, "connected": False, "email": None, "detail": None}
    assert started == {"installed": True, "authorization_url": AUTH_URL}
    assert finished["connected"] is True
    assert controller.status()["email"] == "person@example.com"
