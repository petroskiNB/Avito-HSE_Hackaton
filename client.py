"""Submit a countertest ZIP to the contest API and retrieve its verdicts.

The harness imports submit() and status(). Both also have command-line
entry points for inspecting a saved archive or an existing submission.
"""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from uuid import NAMESPACE_URL, UUID, uuid5

from qwen_baseline import authorization, get_api_key, http_request


API = "https://hack-contest.hse-hack-club.ru/api/v1"
UPLOAD_LIMIT = 15 * 1024 * 1024
REQUEST_TIMEOUT = 30.0


def _read_response(path: str, *, method: str, headers: dict[str, str], body: bytes | None,
                   timeout: float) -> dict:
    if not isfinite(timeout) or timeout <= 0:
        raise RuntimeError("Contest API request time budget is exhausted.")
    try:
        code, payload = http_request(API + path, method=method, headers=headers, body=body, timeout=timeout)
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


def submit(archive: Path, api_key: str, idempotency_key: str | None = None, *,
           timeout: float = REQUEST_TIMEOUT) -> dict:
    """Upload one archive and return the API response containing its submission ID."""
    headers = {"Authorization": authorization(api_key)}
    if idempotency_key is not None and not re.fullmatch(r"[!-~]+", idempotency_key):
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

    if idempotency_key is None:
        digest = sha256(payload).hexdigest()
        idempotency_key = str(uuid5(NAMESPACE_URL, f"{API}/submissions/{digest}"))
    headers.update({
        "Content-Type": "application/octet-stream",
        "X-Filename": archive.name,
        "Idempotency-Key": idempotency_key,
    })
    return _read_response("/submissions", method="POST", headers=headers, body=payload, timeout=timeout)


def status(submission_id: str, api_key: str, *, timeout: float = REQUEST_TIMEOUT) -> dict:
    """Fetch the verdict payload for an existing submission."""
    try:
        is_uuid = str(UUID(submission_id)) == submission_id.lower()
    except ValueError:
        is_uuid = False
    if not is_uuid and not re.fullmatch(r"sub_[A-Za-z0-9]+", submission_id):
        raise RuntimeError("Invalid submission ID. Use the UUID returned by the platform.")
    return _read_response(
        f"/submissions/{submission_id}", method="GET", headers={"Authorization": authorization(api_key)}, body=None,
        timeout=timeout,
    )


def submission_record(response: dict) -> dict:
    record = response.get("submission")
    return record if isinstance(record, dict) else response


def submission_identifier(response: dict) -> str | None:
    record = submission_record(response)
    for field in ("submission_id", "id"):
        value = record.get(field) or response.get(field)
        if isinstance(value, str) and value:
            return value
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    upload = commands.add_parser("submit", help="Upload a saved ZIP.")
    upload.add_argument("archive", type=Path)
    check = commands.add_parser("status", help="Fetch the verdicts for a submission ID.")
    check.add_argument("submission_id")
    args = parser.parse_args()
    try:
        key = get_api_key()
        response = submit(args.archive, key) if args.action == "submit" else status(args.submission_id, key)
    except (EOFError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(response, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
