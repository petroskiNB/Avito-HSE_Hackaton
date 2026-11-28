"""Ask Qwen once for knapsack inputs, check them locally, and package the findings."""

import argparse
from getpass import GetPassWarning, getpass
import json
import os
from pathlib import Path
import re
import socket
import ssl
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import warnings
from zipfile import BadZipFile

from local_judge import Task, check_inputs, load_task, write_countertests
from pilot_knapsack import LOCAL_TIMEOUT, TASK_ID, brute_force


ENDPOINT = "https://hack-contest.hse-hack-club.ru/v1/chat/completions"
MODEL = "Qwen/Qwen3-Coder-Next"
MAX_TESTS = 12
MAX_TOKENS = 2048


def describe_network_error(error: URLError | TimeoutError) -> str:
    reason = error.reason if isinstance(error, URLError) else error
    if isinstance(reason, socket.gaierror):
        return f"DNS lookup failed for the API host or configured proxy (code {reason.errno})."
    if isinstance(reason, ssl.SSLCertVerificationError):
        return f"TLS certificate verification failed (code {reason.verify_code})."
    if isinstance(reason, ssl.SSLError):
        return f"TLS handshake failed ({reason.reason or 'unknown TLS error'})."
    if isinstance(reason, TimeoutError):
        return "Timed out waiting for the contest API."

    tunnel = re.search(r"Tunnel connection failed: (\d{3})", str(reason))
    if tunnel:
        return f"The configured HTTPS proxy refused the connection (HTTP {tunnel[1]})."
    if isinstance(reason, OSError) and reason.errno is not None:
        return f"Connection failed ({type(reason).__name__}, code {reason.errno})."
    return f"Could not reach the contest API ({type(reason).__name__})."


def request_with_windows_curl(curl: Path, url: str, method: str, data: bytes | None,
                              headers: dict[str, str], timeout: int):
    # Put only the request body on disk. Pass Authorization through the pipe.
    header_data = "".join(f"{name}: {value}\n" for name, value in headers.items()).encode("ascii")
    environment = os.environ.copy()
    environment.pop("TEAM_API_KEY", None)
    environment.pop("HACK_TOKEN", None)
    with TemporaryDirectory(prefix="contest-api-") as directory:
        command = [
            str(curl), "--disable", "--silent", "--show-error", "--proto", "=https",
            "--connect-timeout", "12", "--max-time", str(timeout),
            "--header", "@-", "--request", method,
        ]
        if data is not None:
            body = Path(directory) / "request.body"
            body.write_bytes(data)
            command.extend(("--data-binary", f"@{body}"))
        command.extend(("--write-out", r"\n%{http_code}", url))
        try:
            result = subprocess.run(
                command, input=header_data, capture_output=True, env=environment,
                timeout=timeout + 5, check=False,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError("Timed out waiting for the contest API.") from None

    if result.returncode != 0:
        failures = {
            5: "DNS lookup failed for the configured proxy.",
            6: "DNS lookup failed for the API host.",
            7: "Could not connect to the contest API.",
            28: "Timed out waiting for the contest API.",
            35: "TLS handshake failed.",
            60: "TLS certificate verification failed.",
        }
        raise RuntimeError(failures.get(result.returncode, f"Windows curl failed (code {result.returncode})."))
    response, separator, status = result.stdout.rpartition(b"\n")
    if not separator or not re.fullmatch(rb"[1-5][0-9]{2}", status):
        raise RuntimeError("Windows curl returned no HTTP status.")
    return int(status), response


def http_request(url: str, *, method: str, headers: dict[str, str], body: bytes | None, timeout: int):
    if any("\r" in value or "\n" in value for value in headers.values()):
        raise RuntimeError("HTTP headers must be single-line values.")
    if sys.platform == "win32":
        curl = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "curl.exe"
        if curl.is_file():
            return request_with_windows_curl(curl, url, method, body, headers, timeout)

    request = Request(url, data=body, method=method)
    for name, value in headers.items():
        request.add_unredirected_header(name, value)
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except HTTPError as error:
        with error:
            return error.code, error.read()
    except (URLError, TimeoutError) as error:
        raise RuntimeError(describe_network_error(error)) from None


def authorization(api_key: str) -> str:
    if not re.fullmatch(r"[!-~]+", api_key):
        raise RuntimeError("Paste the team API key as a single line without spaces.")
    return f"Bearer {api_key}"


def post_json(data: bytes, timeout: int, api_key: str | None = None):
    headers = {"Content-Type": "application/json"}
    if api_key is not None:
        headers["Authorization"] = authorization(api_key)
    return http_request(ENDPOINT, method="POST", headers=headers, body=data, timeout=timeout)


def diagnose_api() -> None:
    status, _ = post_json(b"{}", timeout=12)
    print(f"The API endpoint returned HTTP {status} without an API key.")


def request_payload(task: Task):
    prompt = f"""Find counterexamples for this algorithmic programming task. Compare the reference and all candidate solutions. Aim to make each candidate produce a wrong answer on at least one valid input. A test is tried on all candidates.

Return a JSON object with one key, "tests", whose value is an array of at most {MAX_TESTS} strings. Each string must be an entire valid stdin input, including the line breaks. Prefer small, distinct examples within the constraints. Return only the JSON object, with no code or explanation.

Statement:
{task.statement}
"""
    for source in (task.reference, *task.targets):
        prompt += f"\n--- {source.name} ---\n{source.read_text(encoding='utf-8-sig')}\n"
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
    }


def get_api_key():
    api_key = os.environ.pop("TEAM_API_KEY", "").strip()
    cli_token = os.environ.pop("HACK_TOKEN", "").strip()
    if api_key or cli_token:
        return api_key or cli_token
    if not sys.stdin.isatty():
        raise RuntimeError("Run in a terminal for hidden input, or set TEAM_API_KEY.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", GetPassWarning)
            api_key = getpass("Team API key (hidden): ").strip()
    except GetPassWarning:
        raise RuntimeError("Hidden input is unavailable. Set TEAM_API_KEY.") from None
    if not api_key:
        raise RuntimeError("Team API key is empty.")
    return api_key


def ask_qwen(payload, api_key: str):
    started = perf_counter()
    status, response = post_json(json.dumps(payload).encode("utf-8"), timeout=120, api_key=api_key)
    if not 200 <= status < 300:
        raise RuntimeError(f"Contest API returned HTTP {status}.")

    result = json.loads(response)
    try:
        choice = result["choices"][0]
        reply = choice["message"]["content"]
    except (IndexError, KeyError, TypeError):
        raise RuntimeError("Unexpected response from the contest API.") from None
    if not isinstance(reply, str) or not reply.strip():
        raise RuntimeError("Qwen returned no input proposals.")
    return reply, {
        "source": MODEL,
        "usage": result.get("usage"),
        "finish_reason": choice.get("finish_reason"),
        "seconds": round(perf_counter() - started, 3),
    }


def _recover_truncated_tests(content: str) -> list[str]:
    content = re.sub(r"\A```(?:json)?[ \t]*\r?\n", "", content, flags=re.IGNORECASE)
    start = re.match(r'[ \t\r\n]*\{[ \t\r\n]*"tests"[ \t\r\n]*:[ \t\r\n]*\[', content)
    if start is None:
        return []

    whitespace = " \t\r\n"
    remaining = content[start.end():].lstrip(whitespace)
    decoder = json.JSONDecoder()
    tests = []
    while remaining.startswith('"'):
        try:
            value, end = decoder.raw_decode(remaining)
        except json.JSONDecodeError:
            break
        remaining = remaining[end:].lstrip(whitespace)
        if not remaining.startswith((",", "]")):
            break
        tests.append(value)
        if remaining.startswith("]"):
            break
        remaining = remaining[1:].lstrip(whitespace)
    return tests


def parse_reply(reply: str, *, finish_reason: str | None = None):
    content = reply.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", content, re.DOTALL | re.IGNORECASE)
    if fence:
        content = fence[1]
    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        if finish_reason != "length":
            raise
        tests = _recover_truncated_tests(content)
        if not tests:
            raise ValueError("Qwen reached the token limit before providing a complete test input.") from None
    else:
        if not isinstance(result, dict) or not isinstance(result.get("tests"), list):
            raise ValueError('Expected a JSON object with a "tests" array.')
        tests = result["tests"]
    if len(tests) > MAX_TESTS:
        raise ValueError(f"Expected at most {MAX_TESTS} inputs from Qwen.")
    return tests


def validated_case(value):
    if not isinstance(value, str) or len(value) > 4096:
        return None
    lines = value.strip().splitlines()
    if len(lines) != 3:
        return None
    rows = [line.split() for line in lines]
    if len(rows[0]) != 2 or any(not re.fullmatch(r"[0-9]{1,5}", token) for row in rows for token in row):
        return None
    (count, capacity), weights, values = [tuple(map(int, row)) for row in rows]
    if not (1 <= count <= 100 and 1 <= capacity <= 10000):
        return None
    if len(weights) != count or len(values) != count:
        return None
    if any(not 1 <= number <= 100 for number in (*weights, *values)):
        return None

    normalized = [f"{count} {capacity}", " ".join(map(str, weights)), " ".join(map(str, values))]
    data = ("\n".join(normalized) + "\n").encode("ascii")
    independent = brute_force(capacity, tuple(zip(weights, values))) if count <= 12 else None
    return data, independent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("problems.zip"))
    parser.add_argument("--output", type=Path, default=Path("knapsack-qwen.zip"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--response", type=Path, help="Check a saved model reply without an API call.")
    mode.add_argument("--diagnose", action="store_true", help="Check API connectivity without a key.")
    args = parser.parse_args()

    if args.diagnose:
        try:
            diagnose_api()
        except (OSError, RuntimeError) as error:
            parser.exit(1, f"{error}\n")
        return

    try:
        if args.output.exists():
            raise FileExistsError(f"Output already exists: {args.output}")
        if not args.output.parent.is_dir():
            raise FileNotFoundError(f"Output directory does not exist: {args.output.parent}")

        with TemporaryDirectory(prefix="countertest-qwen-") as directory:
            workdir = Path(directory).resolve()
            task = load_task(args.archive, TASK_ID, workdir)
            if args.response:
                reply = args.response.read_text(encoding="utf-8-sig")
                model_stats = {"source": "saved_response"}
            else:
                api_key = get_api_key()
                print(f"Requesting one completion from {MODEL}...", file=sys.stderr, flush=True)
                reply, model_stats = ask_qwen(request_payload(task), api_key)

            proposals = parse_reply(reply, finish_reason=model_stats.get("finish_reason"))
            inputs = {}
            invalid = 0
            for proposal in proposals:
                case = validated_case(proposal)
                if case is None:
                    invalid += 1
                    continue
                data, independent = case
                inputs[data] = independent

            tested, findings, remaining = check_inputs(task, workdir, inputs.items(), LOCAL_TIMEOUT)

        if findings:
            write_countertests(args.output, findings)
    except (OSError, ValueError, KeyError, RuntimeError, BadZipFile, EOFError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"{error}\n")

    report = {
        "model": model_stats,
        "proposals": len(proposals),
        "invalid_inputs": invalid,
        "duplicate_inputs": len(proposals) - invalid - len(inputs),
        "inputs_checked": tested,
        "findings": {filename: evidence for filename, (_, evidence) in sorted(findings.items())},
        "remaining": remaining,
        "archive": str(args.output) if findings else None,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
