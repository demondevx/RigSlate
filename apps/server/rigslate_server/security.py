"""Security boundaries, path containment, URL allowlists, and weight validation."""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from rigslate_server.errors import ModelIntegrityError, PathSecurityError

ALLOWED_WEIGHT_EXTENSIONS: frozenset[str] = frozenset({".safetensors", ".gguf", ".onnx"})
FORBIDDEN_WEIGHT_EXTENSIONS: frozenset[str] = frozenset(
    {".ckpt", ".pt", ".pth", ".bin", ".pkl", ".pickle"}
)
ALLOWED_DOWNLOAD_HOSTS: frozenset[str] = frozenset(
    {
        "huggingface.co",
        "hf.co",
        "cdn-lfs.huggingface.co",
        "cdn-lfs-us-1.huggingface.co",
        "cdn-lfs-eu-1.huggingface.co",
    }
)

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_STATE_CHANGING_METHODS: frozenset[str] = frozenset({"POST", "PATCH", "PUT", "DELETE"})
_SAFE_FILENAME_CHAR_RE = re.compile(r"[^A-Za-z0-9._-]")
_SAFE_EXT_CHAR_RE = re.compile(r"[^A-Za-z0-9]")
_SLUG_SEPARATOR_RE = re.compile(r"[^a-z0-9]+")
_LOOPBACK_ORIGIN_RE = re.compile(
    r"http://(?:127\.0\.0\.1|localhost|\[::1\])(?::([1-9][0-9]{0,4}))?",
    re.ASCII | re.IGNORECASE,
)
_HOSTNAME_LABEL_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", re.ASCII)
_CONTROL_OR_WHITESPACE_RE = re.compile(r"[\x00-\x20\x7f]")
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_MAX_FILENAME_LENGTH = 255
_MAX_SLUG_LENGTH = 64


def assert_within_root(candidate: Path, root: Path) -> Path:
    """Resolve both paths and raise PathSecurityError if candidate escapes root."""
    if "\x00" in str(candidate) or "\x00" in str(root):
        raise PathSecurityError(
            "Path contains an illegal NUL byte.",
            diagnostic_detail="Rejected path containing NUL byte.",
        )
    try:
        resolved_root = root.resolve(strict=False)
        resolved_candidate = candidate.resolve(strict=False)
    except (OSError, ValueError) as exc:
        raise PathSecurityError(
            "Path could not be resolved safely.",
            diagnostic_detail=str(exc),
        ) from exc

    if not resolved_candidate.is_relative_to(resolved_root):
        raise PathSecurityError(
            "Requested path escapes the configured storage root.",
            diagnostic_detail=f"{resolved_candidate} is outside {resolved_root}",
        )
    return resolved_candidate


def sanitize_filename(name: str) -> str:
    """Validate and sanitize a single filename while preserving its extension."""
    if not name or "\x00" in name or "/" in name or "\\" in name or ".." in name:
        raise PathSecurityError(
            "Filename must be non-empty and must not contain path separators or traversal.",
            diagnostic_detail=f"Rejected filename: {name!r}",
        )

    cleaned = name.strip()
    if not cleaned or cleaned in {".", ".."} or cleaned.startswith(".") or cleaned.endswith("."):
        raise PathSecurityError(
            "Filename is empty or uses forbidden dot boundaries.",
            diagnostic_detail=f"Rejected filename: {name!r}",
        )

    parsed = Path(cleaned)
    raw_stem = parsed.stem
    raw_suffix = parsed.suffix

    normalized_stem = re.sub(r" +", "_", raw_stem.strip())
    safe_stem = _SAFE_FILENAME_CHAR_RE.sub("", normalized_stem)
    if not safe_stem or safe_stem.startswith(".") or safe_stem.endswith(".") or ".." in safe_stem:
        raise PathSecurityError(
            "Filename contains no valid stem characters after sanitization.",
            diagnostic_detail=f"Rejected filename stem from: {name!r}",
        )

    safe_suffix = ""
    if raw_suffix:
        ext_body = _SAFE_EXT_CHAR_RE.sub("", raw_suffix[1:])
        if not ext_body:
            raise PathSecurityError(
                "Filename extension contains no valid characters.",
                diagnostic_detail=f"Rejected filename extension from: {name!r}",
            )
        safe_suffix = f".{ext_body}"

    if len(safe_suffix) >= _MAX_FILENAME_LENGTH:
        raise PathSecurityError(
            "Filename extension exceeds maximum allowed length.",
            diagnostic_detail=f"Extension length {len(safe_suffix)} exceeds limit.",
        )

    max_stem_len = _MAX_FILENAME_LENGTH - len(safe_suffix)
    if len(safe_stem) > max_stem_len:
        safe_stem = safe_stem[:max_stem_len].rstrip(".")
        if not safe_stem:
            raise PathSecurityError(
                "Filename stem became empty after length enforcement.",
                diagnostic_detail=f"Rejected filename: {name!r}",
            )

    if safe_stem.split(".")[0].upper() in _WINDOWS_RESERVED_NAMES:
        raise PathSecurityError(
            "Filename uses a reserved operating system device name.",
            diagnostic_detail=f"Rejected reserved device name: {safe_stem!r}",
        )

    sanitized = f"{safe_stem}{safe_suffix}"
    if ".." in sanitized:
        raise PathSecurityError(
            "Sanitized filename contains forbidden traversal sequence.",
            diagnostic_detail=f"Rejected sanitized filename: {sanitized!r}",
        )
    return sanitized


def slugify_project_name(name: str) -> str:
    """Convert a project name into a lowercase ASCII slug bounded to 64 chars."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    slug = _SLUG_SEPARATOR_RE.sub("-", ascii_name.lower()).strip("-")
    slug = slug[:_MAX_SLUG_LENGTH].rstrip("-")
    return slug or "project"


def validate_weight_filename(filename: str) -> str:
    """Reject traversal and pickle-based weights; require .safetensors, .gguf, or .onnx."""
    if not filename or not filename.strip():
        raise PathSecurityError(
            "Weight filename cannot be empty.",
            diagnostic_detail="Empty weight filename rejected.",
        )
    if (
        "\x00" in filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or _CONTROL_OR_WHITESPACE_RE.search(filename.strip()) is not None
    ):
        raise PathSecurityError(
            "Weight filename must not contain path separators, whitespace, or traversal.",
            diagnostic_detail=f"Rejected weight filename: {filename!r}",
        )

    cleaned = filename.strip()
    if cleaned.startswith(".") or cleaned.endswith("."):
        raise PathSecurityError(
            "Weight filename must not start or end with a dot.",
            diagnostic_detail=f"Rejected weight filename: {filename!r}",
        )

    suffix = Path(cleaned).suffix.lower()
    if suffix in FORBIDDEN_WEIGHT_EXTENSIONS:
        raise ModelIntegrityError(
            f"Pickle-based weight format '{suffix}' is rejected for local safety. "
            "Use .safetensors, .gguf, or .onnx weights only.",
            error_code="UNSAFE_WEIGHT_FORMAT",
            primary_action="Choose SafeTensors, GGUF, or ONNX Weights",
            diagnostic_detail=f"Blocked forbidden weight extension {suffix!r} on {cleaned!r}",
        )

    if suffix not in ALLOWED_WEIGHT_EXTENSIONS:
        raise ModelIntegrityError(
            f"Unsupported weight extension '{suffix or 'none'}'. "
            "Only .safetensors, .gguf, and .onnx weights are permitted.",
            error_code="UNSAFE_WEIGHT_FORMAT",
            primary_action="Choose SafeTensors, GGUF, or ONNX Weights",
            diagnostic_detail=f"Rejected non-allowlisted extension {suffix!r} on {cleaned!r}",
        )

    return cleaned


def _parse_ip_address(hostname: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(hostname)
    except ValueError:
        return None


def _is_valid_hostname(hostname: str) -> bool:
    if not hostname or len(hostname) > 253 or hostname.startswith(".") or hostname.endswith("."):
        return False
    labels = hostname.split(".")
    return all(_HOSTNAME_LABEL_RE.fullmatch(label) is not None for label in labels)


def validate_download_url(url: str) -> str:
    """Allow only HTTPS URLs targeting allowlisted model download hosts."""
    raw = url.strip()
    if not raw or "\\" in raw or _CONTROL_OR_WHITESPACE_RE.search(raw) is not None:
        raise PathSecurityError(
            "Download URL is empty or contains invalid characters.",
            diagnostic_detail=f"Rejected download URL: {url!r}",
        )

    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError as exc:
        raise PathSecurityError(
            "Download URL is malformed.",
            diagnostic_detail=str(exc),
        ) from exc

    if parsed.scheme.lower() != "https":
        raise PathSecurityError(
            "Model downloads must use the https scheme.",
            diagnostic_detail=f"Rejected scheme {parsed.scheme!r} on download URL.",
        )

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise PathSecurityError(
            "Download URLs must not contain embedded credentials.",
            diagnostic_detail="Credentials rejected in download URL.",
        )

    if port not in (None, 443):
        raise PathSecurityError(
            "Download URL must use the standard HTTPS port.",
            diagnostic_detail=f"Rejected non-standard port {port} on download URL.",
        )

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise PathSecurityError(
            "Download URL must include a valid hostname.",
            diagnostic_detail=f"Missing hostname in download URL: {raw!r}",
        )

    if _parse_ip_address(hostname) is not None:
        raise PathSecurityError(
            "IP literal hosts are blocked for model downloads.",
            diagnostic_detail=f"Rejected IP literal host {hostname!r}.",
        )

    if hostname not in ALLOWED_DOWNLOAD_HOSTS:
        raise PathSecurityError(
            f"Download host '{hostname}' is not in the allowed model host list.",
            diagnostic_detail=f"Host {hostname!r} not in ALLOWED_DOWNLOAD_HOSTS.",
        )

    return raw


def validate_engine_url(url: str, *, allow_lan: bool = False) -> str:
    """Validate an inference engine HTTP/HTTPS URL, restricting to loopback by default."""
    raw = url.strip()
    if not raw or "\\" in raw or _CONTROL_OR_WHITESPACE_RE.search(raw) is not None:
        raise PathSecurityError(
            "Engine URL is empty or contains invalid characters.",
            diagnostic_detail=f"Rejected engine URL: {url!r}",
        )

    try:
        parsed = urlsplit(raw)
        port = parsed.port
    except ValueError as exc:
        raise PathSecurityError(
            "Engine URL is malformed.",
            diagnostic_detail=str(exc),
        ) from exc

    if parsed.scheme.lower() not in {"http", "https"}:
        raise PathSecurityError(
            "Engine URL must use http or https.",
            diagnostic_detail=f"Rejected scheme {parsed.scheme!r} on engine URL.",
        )

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise PathSecurityError(
            "Engine URL must not contain embedded credentials.",
            diagnostic_detail="Credentials rejected in engine URL.",
        )

    if port is not None and port == 0:
        raise PathSecurityError(
            "Engine URL port must be between 1 and 65535.",
            diagnostic_detail="Rejected port 0 on engine URL.",
        )

    if parsed.query or parsed.fragment:
        raise PathSecurityError(
            "Engine URL must not include query parameters or fragments.",
            diagnostic_detail=f"Rejected query/fragment on engine URL: {raw!r}",
        )

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise PathSecurityError(
            "Engine URL must include a valid hostname.",
            diagnostic_detail=f"Missing hostname in engine URL: {raw!r}",
        )

    if not allow_lan:
        if hostname not in _LOOPBACK_HOSTS:
            raise PathSecurityError(
                "Engine URL must target a loopback host (127.0.0.1, localhost, or ::1) "
                "unless LAN engine access is enabled.",
                diagnostic_detail=f"Rejected non-loopback engine host {hostname!r}.",
            )
        return raw.rstrip("/")

    ip_addr = _parse_ip_address(hostname)
    if ip_addr is not None:
        if ip_addr.is_unspecified or ip_addr.is_multicast or ip_addr.is_link_local:
            raise PathSecurityError(
                f"Engine IP host '{hostname}' is not permitted.",
                diagnostic_detail=f"Rejected unsafe engine IP {hostname!r}.",
            )
    elif not _is_valid_hostname(hostname):
        raise PathSecurityError(
            f"Engine host '{hostname}' is not a valid hostname.",
            diagnostic_detail=f"Rejected malformed engine hostname {hostname!r}.",
        )

    return raw.rstrip("/")


def is_allowed_loopback_origin(origin: str) -> bool:
    """Return True only for bare HTTP loopback origins with an optional valid port."""
    match = _LOOPBACK_ORIGIN_RE.fullmatch(origin)
    if match is None:
        return False
    port_str = match.group(1)
    return port_str is None or int(port_str) <= 65535


class SameOriginMiddleware(BaseHTTPMiddleware):
    """Block cross-origin state-changing requests and attach baseline security headers."""

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        origin = request.headers.get("origin")
        if (
            request.method.upper() in _STATE_CHANGING_METHODS
            and origin is not None
            and not is_allowed_loopback_origin(origin)
        ):
            response: Response = JSONResponse(
                status_code=403,
                content={
                    "error_code": "ORIGIN_FORBIDDEN",
                    "message": (
                        "Cross-origin state-changing requests are blocked on the local "
                        "RigSlate server."
                    ),
                    "primary_action": "Open RigSlate from http://127.0.0.1 or http://localhost",
                },
            )
        else:
            response = await call_next(request)

        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response
