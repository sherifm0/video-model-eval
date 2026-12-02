"""Shared HTTP / URL request utilities for video-model-eval scripts.

Centralizes stdlib urllib JSON requests, multipart form encoding, server
health checks and readiness polling, async job polling, and atomic binary
downloads so scripts never duplicate HTTP boilerplate.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable


def http_json(
    method: str,
    url: str,
    *,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> tuple[int, Any]:
    """Send an HTTP request and decode a JSON (or raw text) response body."""
    req = urllib.request.Request(
        url, data=data, method=method, headers=headers or {}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            code = resp.getcode()
            return code, json.loads(raw.decode("utf-8")) if raw else {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body}
        return exc.code, parsed


def multipart_form(fields: dict[str, str]) -> tuple[bytes, str]:
    """Encode string fields as a multipart/form-data payload + Content-Type."""
    boundary = f"----evalBoundary{int(time.time() * 1000)}"
    parts: list[bytes] = []
    for key, val in fields.items():
        parts.append(f"--{boundary}\r\n".encode())
        parts.append(
            f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode()
        )
        parts.append(f"{val}\r\n".encode())
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def post_multipart_json(
    url: str,
    fields: dict[str, str],
    *,
    timeout: float = 60.0,
) -> tuple[int, Any]:
    """POST multipart/form-data fields and return (status_code, json_payload)."""
    body, content_type = multipart_form(fields)
    return http_json(
        "POST",
        url,
        data=body,
        headers={"Content-Type": content_type},
        timeout=timeout,
    )


def health_ok(
    base_url: str,
    *,
    path: str = "/health",
    timeout: float = 5.0,
) -> bool:
    """Return True when GET {base_url}{path} returns HTTP 200 with ready=true."""
    url = f"{base_url.rstrip('/')}{path}"
    try:
        code, payload = http_json("GET", url, timeout=timeout)
        return (
            code == 200
            and isinstance(payload, dict)
            and bool(payload.get("ready"))
        )
    except Exception:
        return False


def wait_for_health(
    base_url: str,
    *,
    timeout_s: float,
    poll_interval_s: float = 2.0,
    path: str = "/health",
    request_timeout: float = 5.0,
    on_poll: Callable[[], None] | None = None,
) -> bool:
    """Poll health_ok until ready or timeout_s elapses.

    If provided, on_poll() is called on each iteration before checking health
    (for example to fail fast if a child server process exited).
    """
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if on_poll is not None:
            on_poll()
        if health_ok(base_url, path=path, timeout=request_timeout):
            return True
        time.sleep(poll_interval_s)
    return False


def poll_json_until(
    url: str,
    *,
    terminal_statuses: tuple[str, ...] = (
        "completed",
        "failed",
        "error",
        "cancelled",
    ),
    timeout_s: float,
    poll_interval_s: float = 2.0,
    request_timeout: float = 30.0,
    status_key: str = "status",
) -> dict[str, Any]:
    """Poll a JSON job URL until status_key hits a terminal value or timeout."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        code, payload = http_json("GET", url, timeout=request_timeout)
        if code != 200 or not isinstance(payload, dict):
            raise RuntimeError(f"GET {url} -> {code}: {payload}")
        status = str(payload.get(status_key, "")).lower()
        if status in terminal_statuses:
            return payload
        time.sleep(poll_interval_s)
    raise TimeoutError(f"{url} timed out after {timeout_s}s")


def download_file(
    url: str,
    dest: Path,
    *,
    timeout: float = 120.0,
) -> None:
    """Download a binary response from url to dest atomically via .partial."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    tmp = dest.with_suffix(dest.suffix + ".partial")
    tmp.write_bytes(data)
    tmp.replace(dest)
