"""Tests for the Google Cloud Storage model cache and its Colab-backed tokens."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

PROJECT = "my-project-123"
BUCKET = "model_cache"
SHA = "a" * 64


class _Response:
    """Minimal requests.Response stand-in."""

    def __init__(self, status_code: int = 200, payload: Any = None) -> None:
        """Store the status and JSON body."""
        self.status_code = status_code
        self._payload = {} if payload is None else payload

    def json(self) -> Any:
        """Return the JSON body."""
        return self._payload


class _Session:
    """Route controller GETs and STS POSTs to canned responses."""

    def __init__(self, objects: dict[str, int] | None = None) -> None:
        """Start with an object size table keyed by object name."""
        self.objects = dict(objects or {})
        self.bucket_project = "111"
        self.project_number = "111"
        self.get_calls: list[tuple[str, dict[str, str]]] = []
        self.sts_requests: list[dict[str, Any]] = []
        self.sts_status = 200

    def get(self, url: str, **kwargs: Any) -> _Response:
        """Answer bucket, project, and object-metadata reads."""
        self.get_calls.append((url, dict(kwargs.get("headers") or {})))
        if "/o/" in url:
            name = url.rsplit("/o/", 1)[1].replace("%2F", "/")
            if name not in self.objects:
                return _Response(404, {"error": {"message": "No such object"}})
            return _Response(200, {"size": str(self.objects[name])})
        if "cloudresourcemanager" in url:
            return _Response(200, {"projectNumber": self.project_number})
        return _Response(200, {"projectNumber": self.bucket_project})

    def post(self, url: str, **kwargs: Any) -> _Response:
        """Record one token exchange and return a narrowed token."""
        assert url == "https://sts.googleapis.com/v1/token"
        self.sts_requests.append(dict(kwargs["data"]))
        return _Response(self.sts_status, {"access_token": f"narrow-{len(self.sts_requests)}"})


class _Tokens:
    """Return a fixed controller token."""

    def access_token(self) -> str:
        """Return the controller's broad token."""
        return "broad-token"


def _client(gcs_cache_module: Any, session: _Session, **overrides: Any) -> Any:
    """Return a GCS cache client over the fake session."""
    configuration = gcs_cache_module.GcsCacheConfiguration(
        project_id=PROJECT,
        bucket=BUCKET,
        **overrides,
    )
    return gcs_cache_module.GcsCacheClient(
        configuration=configuration,
        token_source=_Tokens(),
        session=session,
    )


def _boundary(sts_request: dict[str, Any]) -> dict[str, Any]:
    """Return the single access-boundary rule of one token exchange."""
    rules = json.loads(sts_request["options"])["accessBoundary"]["accessBoundaryRules"]
    assert len(rules) == 1
    return rules[0]


@pytest.mark.parametrize(
    ("field", "value"),
    [("project_id", "Bad_Project"), ("bucket", "UPPER"), ("bucket", "a..b"), ("key_prefix", "../escape")],
)
def test_configuration_rejects_invalid_identifiers(
    gcs_cache_module: Any,
    field: str,
    value: str,
) -> None:
    """Identifiers end up in URLs and IAM conditions, so they are validated strictly."""
    values = {"project_id": PROJECT, "bucket": BUCKET, field: value}
    with pytest.raises(ValueError):
        gcs_cache_module.GcsCacheConfiguration(**values)


def test_download_grant_is_limited_to_one_object_for_reading(gcs_cache_module: Any) -> None:
    """A cached object yields a URL plus a token that can read only that object."""
    key = f"comfy-modal-cache/v1/blobs/sha256/{SHA}"
    session = _Session({key: 42})
    client = _client(gcs_cache_module, session)

    request = client.download_request(SHA, 42)

    assert request.url == f"https://storage.googleapis.com/{BUCKET}/{key}"
    assert request.allowed_host == "storage.googleapis.com"
    assert request.bearer_token == "narrow-1"
    assert request.to_dict()["bearer_token"] == "narrow-1"
    assert "narrow-1" not in repr(request)
    sts_request = session.sts_requests[0]
    assert sts_request["subject_token"] == "broad-token"
    rule = _boundary(sts_request)
    assert rule["availablePermissions"] == ["inRole:roles/storage.objectViewer"]
    assert rule["availabilityCondition"]["expression"] == (
        f"resource.name == 'projects/_/buckets/{BUCKET}/objects/{key}'"
    )


def test_missing_or_wrong_size_objects_are_cache_misses(gcs_cache_module: Any) -> None:
    """Absent and corrupt objects fall back to uploading from the controller."""
    key = f"comfy-modal-cache/v1/blobs/sha256/{SHA}"
    client = _client(gcs_cache_module, _Session({key: 41}))

    assert client.download_request(SHA, 42) is None
    assert client.download_request("b" * 64, 42) is None


def test_upload_plan_is_single_request_with_a_one_object_write_grant(
    gcs_cache_module: Any,
) -> None:
    """Uploads skip cached objects and otherwise get an object-scoped writer token."""
    key = f"comfy-modal-cache/v1/blobs/sha256/{SHA}"
    session = _Session()
    client = _client(gcs_cache_module, session)

    plan = client.prepare_upload(SHA, 42)

    assert plan.mode == "single"
    assert plan.urls == (f"https://storage.googleapis.com/{BUCKET}/{key}",)
    assert plan.to_dict()["bearer_token"] == "narrow-1"
    assert _boundary(session.sts_requests[0])["availablePermissions"] == [
        "inRole:roles/storage.objectUser"
    ]
    session.objects[key] = 42
    assert client.prepare_upload(SHA, 42) is None


def test_complete_upload_verifies_the_stored_size(
    gcs_cache_module: Any,
    r2_cache_module: Any,
) -> None:
    """A truncated upload is reported instead of being trusted as a cache entry."""
    key = f"comfy-modal-cache/v1/blobs/sha256/{SHA}"
    session = _Session()
    client = _client(gcs_cache_module, session)
    plan = client.prepare_upload(SHA, 42)
    session.objects[key] = 10

    with pytest.raises(gcs_cache_module.GcsCacheError, match="expected 42"):
        client.complete_upload(plan, r2_cache_module.R2UploadResult())
    session.objects[key] = 42
    client.complete_upload(plan, r2_cache_module.R2UploadResult())


def test_bucket_must_belong_to_the_configured_project(gcs_cache_module: Any) -> None:
    """A typo'd project or someone else's bucket is caught before any transfer."""
    session = _Session()
    session.project_number = "222"
    client = _client(gcs_cache_module, session)

    with pytest.raises(gcs_cache_module.GcsCacheError, match="does not belong"):
        client.validate_bucket_access()


def test_preflight_probe_reads_an_absent_object_with_a_reader_grant(
    gcs_cache_module: Any,
) -> None:
    """The worker probe proves reachability without exposing any real object."""
    session = _Session()
    client = _client(gcs_cache_module, session)

    probe = client.worker_preflight_request()

    assert "/.worker-preflight/" in probe.url
    assert probe.to_dict()["bearer_token"] == "narrow-1"
    assert _boundary(session.sts_requests[0])["availablePermissions"] == [
        "inRole:roles/storage.objectViewer"
    ]


def test_refused_token_exchange_is_a_cache_error(gcs_cache_module: Any) -> None:
    """A refused exchange becomes a cache error the sync engine falls back from."""
    key = f"comfy-modal-cache/v1/blobs/sha256/{SHA}"
    session = _Session({key: 42})
    session.sts_status = 400
    client = _client(gcs_cache_module, session)

    with pytest.raises(gcs_cache_module.GcsCacheError, match="HTTP 400"):
        client.download_request(SHA, 42)


def _cli(colab_cli_module: Any, tmp_path: Path) -> Any:
    """Return a CLI whose script names an existing interpreter in its shebang."""
    interpreter = tmp_path / "venv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("")
    binary = interpreter.parent / "colab"
    binary.write_text(f"#!{interpreter}\nimport sys\n")
    return colab_cli_module.ColabCli(binary=binary)


def test_token_source_runs_the_cli_interpreter_and_caches_until_near_expiry(
    gcs_cache_module: Any,
    colab_cli_module: Any,
    tmp_path: Path,
) -> None:
    """Tokens come from the CLI's own interpreter and are reused until near expiry."""
    calls: list[list[str]] = []
    now = [1_000.0]

    def run(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        """Return a token that expires in one hour."""
        calls.append(argv)
        payload = {"access_token": f"token-{len(calls)}", "expiry": now[0] + 3600}
        return subprocess.CompletedProcess(argv, 0, json.dumps(payload), "")

    source = gcs_cache_module.ColabCliAccessTokenSource(
        cli=_cli(colab_cli_module, tmp_path),
        run_subprocess=run,
        clock=lambda: now[0],
    )

    assert source.access_token() == "token-1"
    assert calls[0][0] == str(tmp_path / "venv" / "bin" / "python")
    assert calls[0][1] == "-I"
    now[0] += 3000.0
    assert source.access_token() == "token-1"
    now[0] += 400.0
    assert source.access_token() == "token-2"


def test_token_source_asks_for_a_colab_login_when_signed_out(
    gcs_cache_module: Any,
    colab_cli_module: Any,
    tmp_path: Path,
) -> None:
    """A signed-out CLI produces an actionable message, never its raw output."""

    def run(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        """Fail the way the CLI does without a stored token."""
        return subprocess.CompletedProcess(argv, 1, "", "EOFError")

    source = gcs_cache_module.ColabCliAccessTokenSource(
        cli=_cli(colab_cli_module, tmp_path),
        run_subprocess=run,
    )

    with pytest.raises(gcs_cache_module.GcsCacheError, match="Click Login"):
        source.access_token()


def test_gcs_node_inputs_build_a_storage_configuration(
    remote_configuration_nodes_module: Any,
) -> None:
    """The node's widgets become a validated, credential-free configuration."""
    configuration = remote_configuration_nodes_module.gcs_storage_configuration_from_inputs(
        "12",
        {"configuration_name": "cache", "project_id": PROJECT, "bucket": BUCKET},
    )

    assert configuration.storage_provider == "google_cloud_storage"
    assert configuration.to_safe_dict()["bucket"] == BUCKET
    with pytest.raises(ValueError, match="project ID and a bucket"):
        remote_configuration_nodes_module.gcs_storage_configuration_from_inputs(
            "12",
            {"project_id": "", "bucket": ""},
        )


def _capacity(remote_configurations_module: Any) -> Any:
    """Return the capacity node every configurator needs."""
    return remote_configurations_module.ModalRemoteConfiguration(
        configuration_id="modal-node",
        display_name="modal",
        gpu_type="H200",
    )


def test_a_configurator_accepts_only_one_shared_cache(
    remote_configurations_module: Any,
) -> None:
    """R2 and GCS together would make every cache decision ambiguous."""
    gcs = remote_configurations_module.GcsStorageBackingConfiguration(
        configuration_id="1",
        display_name="gcs",
        project_id=PROJECT,
        bucket=BUCKET,
    )
    r2 = remote_configurations_module.R2StorageBackingConfiguration(
        configuration_id="2",
        display_name="r2",
        account_id="0" * 32,
        bucket="r2-bucket",
        credential_id="credential",
    )

    with pytest.raises(ValueError, match="only one shared model cache"):
        remote_configurations_module.RemoteConfigurationSet(
            (_capacity(remote_configurations_module), gcs, r2)
        )


def test_workflow_cache_uses_the_colab_sign_in(
    execution_assignment_runtime_module: Any,
    remote_configurations_module: Any,
    gcs_cache_module: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A connected GCS node resolves to a GCS client authorized by the Colab CLI."""
    colab_cli_install = __import__(
        gcs_cache_module.__name__.rsplit(".", 1)[0] + ".colab_cli_install",
        fromlist=["find_colab_binary"],
    )
    settings = __import__(
        gcs_cache_module.__name__.rsplit(".", 1)[0] + ".settings",
        fromlist=["discover_comfyui_user_directory"],
    )
    monkeypatch.setattr(settings, "discover_comfyui_user_directory", lambda _s: tmp_path)
    configuration_set = remote_configurations_module.RemoteConfigurationSet(
        (
            _capacity(remote_configurations_module),
            remote_configurations_module.GcsStorageBackingConfiguration(
                configuration_id="1",
                display_name="gcs",
                project_id=PROJECT,
                bucket=BUCKET,
            ),
        )
    )

    monkeypatch.setattr(colab_cli_install, "find_colab_binary", lambda _d: None)
    with pytest.raises(Exception, match="Colab CLI is not installed"):
        execution_assignment_runtime_module._workflow_r2_cache(configuration_set)

    monkeypatch.setattr(
        colab_cli_install,
        "find_colab_binary",
        lambda _d: tmp_path / "colab",
    )
    cache = execution_assignment_runtime_module._workflow_r2_cache(configuration_set)
    assert isinstance(cache, gcs_cache_module.GcsCacheClient)
    assert cache.display_name == "Google Cloud Storage"
    assert cache.configuration.bucket == BUCKET
