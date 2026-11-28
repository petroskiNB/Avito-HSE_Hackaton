"""Authenticated uploads and status reads for the official contest API."""

import json
from pathlib import Path
import re
from uuid import UUID

from qwen_baseline import authorization, http_request


API = "https://hack-contest.hse-hack-club.ru/api/v1"
UPLOAD_LIMIT = 15 * 1024 * 1024
REQUEST_TIMEOUT = 30


def _read_response(path: str, *, method: str, headers: dict[str, str], body: bytes | None) -> dict:
    try:
        code, payload = http_request(
            API + path, method=method, headers=headers, body=body, timeout=REQUEST_TIMEOUT,
        )
    except (OSError, ValueError):
        raise RuntimeError("Could not complete the request to the contest API.") from None

    if not 200 <= code < 300:
        detail = {
            401: " The team key was rejected.",
            413: " The request exceeds the platform's upload limit.",
            429: " The platform is rate-limiting requests.",
        }.get(code, "")
        raise RuntimeError(f"Contest API returned HTTP {code}.{detail}")

    try:
        result = json.loads(payload)
    except ValueError:
        raise RuntimeError("Contest API returned a response that is not valid JSON.") from None
    if not isinstance(result, dict):
        raise RuntimeError("Contest API returned an unexpected response format.")
    return result


def submit(archive: Path, api_key: str, idempotency_key: str) -> dict:
    headers = {"Authorization": authorization(api_key)}
    if not re.fullmatch(r"[!-~]+", idempotency_key):
        raise RuntimeError("The idempotency key must be a nonempty ASCII identifier.")
    if not re.fullmatch(r"[ -~]+", archive.name):
        raise RuntimeError("Use an ASCII filename for the submission archive.")
    try:
        with archive.open("rb") as stream:
            payload = stream.read(UPLOAD_LIMIT + 1)
    except OSError:
        raise RuntimeError("Could not read the submission archive.") from None
    if len(payload) > UPLOAD_LIMIT:
        raise RuntimeError("Submission archive exceeds 15 MiB.")

    headers.update({
        "Content-Type": "application/octet-stream",
        "X-Filename": archive.name,
        "Idempotency-Key": idempotency_key,
    })
    return _read_response("/submissions", method="POST", headers=headers, body=payload)


def status(submission_id: str, api_key: str) -> dict:
    try:
        is_uuid = str(UUID(submission_id)) == submission_id.lower()
    except ValueError:
        is_uuid = False
    if not is_uuid and not re.fullmatch(r"sub_[A-Za-z0-9]+", submission_id):
        raise RuntimeError("Invalid submission ID. Use the UUID returned by the platform.")
    return _read_response(
        f"/submissions/{submission_id}", method="GET", headers={"Authorization": authorization(api_key)}, body=None,
    )
