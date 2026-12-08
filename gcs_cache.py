"""Use a Google Cloud Storage bucket as the content-addressed model cache.

The controller borrows short-lived access tokens from the Colab CLI's own
Google sign-in, whose OAuth grant already includes the ``cloud-platform``
scope, so one login covers both Colab runtimes and the bucket. Workers never
receive that token. For every transfer the controller exchanges it at Google's
Security Token Service for a Credential Access Boundary token that can touch
exactly one object, and sends that token to the worker over the materializer's
protected standard input, exactly where Cloudflare R2 sends a presigned URL.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ClassVar, Protocol
from urllib.parse import quote

import requests

if __package__:
    from .colab_cli import ColabCli
    from .r2_cache import (
        R2CacheError,
        R2DownloadRequest,
        R2UploadPlan,
        R2UploadResult,
        R2WorkerPreflightRequest,
    )
else:  # pragma: no cover - direct debugging imports.
    from colab_cli import ColabCli
    from r2_cache import (
        R2CacheError,
        R2DownloadRequest,
        R2UploadPlan,
        R2UploadResult,
        R2WorkerPreflightRequest,
    )

logger = logging.getLogger(__name__)

GCS_HOST = "storage.googleapis.com"
GCS_ENDPOINT_URL = f"https://{GCS_HOST}"
GCS_JSON_API_URL = f"{GCS_ENDPOINT_URL}/storage/v1"
GOOGLE_STS_TOKEN_URL = "https://sts.googleapis.com/v1/token"
GOOGLE_PROJECTS_URL = "https://cloudresourcemanager.googleapis.com/v1/projects"
DEFAULT_GCS_KEY_PREFIX = "comfy-modal-cache/v1/blobs/sha256"
GCS_OBJECT_READER_ROLE = "roles/storage.objectViewer"
GCS_OBJECT_WRITER_ROLE = "roles/storage.objectUser"

_TOKEN_REFRESH_MARGIN_SECONDS = 5 * 60
_TOKEN_COMMAND_TIMEOUT_SECONDS = 60.0
_HTTP_TIMEOUT_SECONDS = 30.0
_PROJECT_ID_PATTERN = re.compile(r"^[a-z][a-z0-9-]{4,28}[a-z0-9]$")
_BUCKET_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_.-]{1,220}[a-z0-9]$")
_KEY_PREFIX_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9/_.-]{0,255}$")
_SHA256_PATTERN = re.compile(r"^[a-f0-9]{64}$")
_WRITE_BACK_MODES = frozenset({"async", "off"})

# Runs under the Colab CLI's own interpreter, which owns the keyring token.
_ACCESS_TOKEN_SCRIPT = """
import datetime, json, sys
import google.auth.transport.requests as transport
from colab_cli.auth import AuthProvider, get_credentials
provider = AuthProvider.ADC if sys.argv[2] == "adc" else AuthProvider.OAUTH2
credentials = get_credentials(sys.argv[1] or None, provider=provider).credentials
credentials.refresh(transport.Request())
expiry = credentials.expiry
print(json.dumps({
    "access_token": credentials.token,
    "expiry": expiry.replace(tzinfo=datetime.timezone.utc).timestamp() if expiry else None,
}))
"""


class GcsCacheError(R2CacheError):
    """Raised when the Google Cloud Storage cache cannot be used safely."""


class AccessTokenSource(Protocol):
    """Supply a current Google OAuth access token with the cloud-platform scope."""

    def access_token(self) -> str:
        """Return a token valid for at least a few more minutes."""


@dataclass(frozen=True)
class GcsCacheConfiguration:
    """Hold the validated, non-secret location of one GCS cache."""

    project_id: str
    bucket: str
    key_prefix: str = DEFAULT_GCS_KEY_PREFIX
    write_back_mode: str = "async"

    def __post_init__(self) -> None:
        """Reject identifiers that cannot be a real project, bucket, or prefix."""
        if not _PROJECT_ID_PATTERN.fullmatch(self.project_id):
            raise ValueError(
                "Google Cloud project ID must be 6-30 lowercase letters, digits, or "
                "hyphens, starting with a letter."
            )
        if not _BUCKET_PATTERN.fullmatch(self.bucket) or ".." in self.bucket:
            raise ValueError(
                "Google Cloud Storage bucket names use lowercase letters, digits, "
                "hyphens, underscores, and dots, and begin and end with a letter or digit."
            )
        if not _KEY_PREFIX_PATTERN.fullmatch(self.key_prefix) or ".." in self.key_prefix:
            raise ValueError("GCS cache key prefix contains unsupported characters.")
        if self.write_back_mode not in _WRITE_BACK_MODES:
            raise ValueError("GCS cache write-back mode must be async or off.")

    @property
    def endpoint_url(self) -> str:
        """Return the storage endpoint, which also namespaces write-back jobs."""
        return GCS_ENDPOINT_URL

    def object_key(self, sha256: str) -> str:
        """Return the content-addressed object name for one SHA-256 digest."""
        if not _SHA256_PATTERN.fullmatch(sha256):
            raise ValueError("GCS cache objects are addressed by lowercase SHA-256.")
        return f"{self.key_prefix.rstrip('/')}/{sha256}"

    def object_url(self, key: str) -> str:
        """Return the XML API URL a worker reads or writes for one object."""
        return f"{GCS_ENDPOINT_URL}/{self.bucket}/{quote(key, safe='/')}"

    def object_resource_name(self, key: str) -> str:
        """Return the IAM resource name a Credential Access Boundary matches."""
        return f"projects/_/buckets/{self.bucket}/objects/{key}"


def colab_cli_interpreter(binary: Path) -> Path:
    """Return the Python interpreter that runs the given `colab` executable."""
    try:
        first_line = binary.read_text(encoding="utf-8", errors="replace").splitlines()[0]
    except (IndexError, OSError):
        first_line = ""
    if first_line.startswith("#!"):
        interpreter = Path(first_line[2:].strip().split()[0])
        if interpreter.is_absolute() and interpreter.exists():
            return interpreter
    sibling = binary.parent / "python"
    if sibling.exists():
        return sibling
    raise GcsCacheError(
        f"Cannot find the Python interpreter behind the Colab CLI at {binary}."
    )


@dataclass
class ColabCliAccessTokenSource:
    """Borrow short-lived access tokens from the Colab CLI's keyring login."""

    cli: ColabCli
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = field(
        default=subprocess.run,
        repr=False,
    )
    clock: Callable[[], float] = time.time
    _cached: tuple[str, float] | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def access_token(self) -> str:
        """Return a cached token, refreshing it shortly before it expires."""
        with self._lock:
            if self._cached is not None:
                token, expiry = self._cached
                if expiry - self.clock() > _TOKEN_REFRESH_MARGIN_SECONDS:
                    return token
            self._cached = self._mint()
            return self._cached[0]

    def _mint(self) -> tuple[str, float]:
        """Ask the CLI's interpreter for a freshly refreshed access token."""
        argv = [
            str(colab_cli_interpreter(self.cli.binary)),
            "-I",
            "-c",
            _ACCESS_TOKEN_SCRIPT,
            str(self.cli.config_path or ""),
            self.cli.auth_mode or "oauth2",
        ]
        try:
            completed = self.run_subprocess(
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=_TOKEN_COMMAND_TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise GcsCacheError(
                f"Could not read the Google sign-in from the Colab CLI: {exc}"
            ) from exc
        if completed.returncode != 0:
            raise GcsCacheError(
                "The Colab CLI is not signed in to Google, so the Cloud Storage "
                "cache cannot be used. Click Login on the Google Colab "
                "Configuration node, then queue the workflow again."
            )
        return _parse_token_output(completed.stdout, self.clock())


def _parse_token_output(stdout: str, now: float) -> tuple[str, float]:
    """Parse the token helper's JSON without ever logging the token."""
    try:
        payload = json.loads(stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise GcsCacheError("The Colab CLI returned no Google access token.") from exc
    token = payload.get("access_token") if isinstance(payload, dict) else None
    if not isinstance(token, str) or not token:
        raise GcsCacheError("The Colab CLI returned no Google access token.")
    expiry = payload.get("expiry")
    return token, float(expiry) if isinstance(expiry, (int, float)) else now + 600.0


@dataclass
class GcsCacheClient:
    """Use one Google Cloud Storage bucket as a content-addressed backing cache."""

    display_name: ClassVar[str] = "Google Cloud Storage"

    configuration: GcsCacheConfiguration
    token_source: AccessTokenSource
    session: requests.Session = field(default_factory=requests.Session, repr=False)
    _bucket_verified: bool = field(default=False, init=False, repr=False)

    @property
    def write_back_mode(self) -> str:
        """Return idle-background async or read-only off behavior."""
        return self.configuration.write_back_mode

    def validate_bucket_access(self) -> None:
        """Verify the signed-in account can use the bucket in the configured project."""
        if self._bucket_verified:
            return
        bucket = self._controller_get(
            f"{GCS_JSON_API_URL}/b/{quote(self.configuration.bucket, safe='')}",
            params={"fields": "projectNumber"},
            action="read the bucket",
        )
        project = self._controller_get(
            f"{GOOGLE_PROJECTS_URL}/{self.configuration.project_id}",
            action="read the project",
        )
        if str(bucket.get("projectNumber")) != str(project.get("projectNumber")):
            raise GcsCacheError(
                f"Bucket {self.configuration.bucket!r} does not belong to Google "
                f"Cloud project {self.configuration.project_id!r}."
            )
        self._bucket_verified = True
        logger.info(
            "Validated Google Cloud Storage cache bucket=%s project=%s.",
            self.configuration.bucket,
            self.configuration.project_id,
        )

    def worker_preflight_request(self) -> R2WorkerPreflightRequest:
        """Return a read-only probe of an absent object a worker must see as 404."""
        self.validate_bucket_access()
        key = (
            f"{self.configuration.key_prefix.rstrip('/')}/.worker-preflight/"
            f"{secrets.token_hex(16)}"
        )
        return R2WorkerPreflightRequest(
            url=self.configuration.object_url(key),
            allowed_host=GCS_HOST,
            bearer_token=self._object_token(key, GCS_OBJECT_READER_ROLE),
        )

    def download_request(self, sha256: str, size_bytes: int) -> R2DownloadRequest | None:
        """Return a single-object read grant when the exact object is cached."""
        key = self.configuration.object_key(sha256)
        existing_size = self._object_size(key)
        if existing_size is None:
            return None
        if existing_size != size_bytes:
            logger.warning(
                "Ignoring corrupt GCS cache object key=%s size=%d expected_size=%d.",
                key,
                existing_size,
                size_bytes,
            )
            return None
        return R2DownloadRequest(
            url=self.configuration.object_url(key),
            allowed_host=GCS_HOST,
            sha256=sha256,
            size_bytes=size_bytes,
            bearer_token=self._object_token(key, GCS_OBJECT_READER_ROLE),
        )

    def prepare_upload(
        self,
        sha256: str,
        size_bytes: int,
        *,
        force: bool = False,
    ) -> R2UploadPlan | None:
        """Return a single-request, single-object write grant unless already cached."""
        key = self.configuration.object_key(sha256)
        existing_size = self._object_size(key)
        if existing_size == size_bytes and not force:
            return None
        if existing_size is not None and existing_size != size_bytes:
            logger.warning(
                "Replacing corrupt GCS cache object key=%s size=%d expected_size=%d.",
                key,
                existing_size,
                size_bytes,
            )
        return R2UploadPlan(
            key=key,
            sha256=sha256,
            size_bytes=size_bytes,
            allowed_host=GCS_HOST,
            mode="single",
            urls=(self.configuration.object_url(key),),
            bearer_token=self._object_token(key, GCS_OBJECT_WRITER_ROLE),
        )

    def complete_upload(self, plan: R2UploadPlan, result: R2UploadResult) -> None:
        """Verify that the worker's upload produced an object of the planned size."""
        if result.parts:
            raise GcsCacheError("Single-request GCS upload returned part metadata.")
        existing_size = self._object_size(plan.key)
        if existing_size != plan.size_bytes:
            raise GcsCacheError(
                f"Completed GCS cache object {plan.key!r} has size {existing_size}, "
                f"expected {plan.size_bytes}."
            )

    def abort_upload(self, plan: R2UploadPlan) -> None:
        """Do nothing: a single-request upload leaves no partial state to clean up."""

    def _object_size(self, key: str) -> int | None:
        """Return the stored object size, or None when it is absent."""
        response = self._controller_request(
            f"{GCS_JSON_API_URL}/b/{quote(self.configuration.bucket, safe='')}/o/"
            f"{quote(key, safe='')}",
            params={"fields": "size"},
            action="look up a cache object",
        )
        if response.status_code == requests.codes.not_found:
            return None
        _raise_for_controller_status(response, "look up a cache object", self.configuration)
        try:
            return int(response.json()["size"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GcsCacheError("GCS returned malformed object metadata.") from exc

    def _object_token(self, key: str, role: str) -> str:
        """Exchange the controller token for one limited to a single object."""
        boundary = {
            "accessBoundary": {
                "accessBoundaryRules": [
                    {
                        "availableResource": (
                            "//storage.googleapis.com/projects/_/buckets/"
                            f"{self.configuration.bucket}"
                        ),
                        "availablePermissions": [f"inRole:{role}"],
                        "availabilityCondition": {
                            "expression": (
                                "resource.name == "
                                f"'{self.configuration.object_resource_name(key)}'"
                            )
                        },
                    }
                ]
            }
        }
        try:
            response = self.session.post(
                GOOGLE_STS_TOKEN_URL,
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
                    "subject_token_type": "urn:ietf:params:oauth:token-type:access_token",
                    "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
                    "subject_token": self.token_source.access_token(),
                    "options": json.dumps(boundary),
                },
                timeout=_HTTP_TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            raise GcsCacheError(f"Google token exchange failed: {exc}") from exc
        if response.status_code != requests.codes.ok:
            raise GcsCacheError(
                "Google refused to issue a single-object Cloud Storage token "
                f"(HTTP {response.status_code})."
            )
        token = _json_object(response).get("access_token")
        if not isinstance(token, str) or not token:
            raise GcsCacheError("Google's token exchange returned no access token.")
        return token

    def _controller_get(
        self,
        url: str,
        *,
        action: str,
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Return one JSON document read with the controller's own token."""
        response = self._controller_request(url, params=params, action=action)
        _raise_for_controller_status(response, action, self.configuration)
        return _json_object(response)

    def _controller_request(
        self,
        url: str,
        *,
        action: str,
        params: dict[str, str] | None = None,
    ) -> requests.Response:
        """Send one authenticated controller GET and translate transport failures."""
        try:
            return self.session.get(
                url,
                params=params,
                headers={"Authorization": f"Bearer {self.token_source.access_token()}"},
                timeout=_HTTP_TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            raise GcsCacheError(f"Could not {action} in Google Cloud: {exc}") from exc


def _json_object(response: requests.Response) -> dict[str, Any]:
    """Return a response body that must be a JSON object."""
    try:
        payload = response.json()
    except ValueError as exc:
        raise GcsCacheError("Google Cloud returned a non-JSON response.") from exc
    if not isinstance(payload, dict):
        raise GcsCacheError("Google Cloud returned an unexpected response.")
    return payload


def _raise_for_controller_status(
    response: requests.Response,
    action: str,
    configuration: GcsCacheConfiguration,
) -> None:
    """Raise an actionable error for a failed controller request."""
    status = response.status_code
    if status < 400:
        return
    if status == requests.codes.not_found:
        raise GcsCacheError(
            f"Could not {action}: bucket {configuration.bucket!r} or project "
            f"{configuration.project_id!r} does not exist. Create the bucket with "
            f"`gcloud storage buckets create gs://{configuration.bucket} "
            f"--project {configuration.project_id} --location US`."
        )
    if status in {requests.codes.unauthorized, requests.codes.forbidden}:
        raise GcsCacheError(
            f"Could not {action}: the Google account signed in to Colab has no "
            f"access to bucket {configuration.bucket!r} in project "
            f"{configuration.project_id!r} (HTTP {status})."
        )
    raise GcsCacheError(f"Could not {action}: Google Cloud returned HTTP {status}.")


__all__ = [
    "AccessTokenSource",
    "ColabCliAccessTokenSource",
    "DEFAULT_GCS_KEY_PREFIX",
    "GCS_HOST",
    "GcsCacheClient",
    "GcsCacheConfiguration",
    "GcsCacheError",
    "colab_cli_interpreter",
]
