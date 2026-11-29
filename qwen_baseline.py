"""Ask Qwen once for knapsack inputs, check them locally, and package the findings."""

import argparse
from getpass import GetPassWarning, getpass
import json
import os
from pathlib import Path
import re
from shutil import which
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


ENDPOINT = "https://hack-contest.hse-hack-club.ru/v1/chat/completions"
MODEL = "Qwen/Qwen3-Coder-Next"
MAX_TESTS = 12
MAX_TOKENS = 2048


class RetryableModelError(RuntimeError):
    """A transient failure where the same model request may be retried."""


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


def curl_binary() -> Path | None:
    if sys.platform == "win32":
        native = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "curl.exe"
        if native.is_file():
            return native
    shared = which("curl")
    return Path(shared) if shared else None


def request_with_curl(curl: Path, url: str, method: str, data: bytes | None,
                      headers: dict[str, str], timeout: float):
    # Put only the request body on disk. Pass Authorization through the pipe.
    header_data = "".join(f"{name}: {value}\n" for name, value in headers.items()).encode("ascii")
    environment = os.environ.copy()
    environment.pop("TEAM_API_KEY", None)
    environment.pop("HACK_TOKEN", None)
    with TemporaryDirectory(prefix="contest-api-") as directory:
        command = [
            str(curl), "--disable", "--silent", "--show-error", "--proto", "=https",
            "--connect-timeout", str(min(12, timeout)), "--max-time", str(timeout),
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
                timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired:
            raise RetryableModelError("Timed out waiting for the contest API.") from None

    if result.returncode != 0:
        failures = {
            5: "DNS lookup failed for the configured proxy.",
            6: "DNS lookup failed for the API host.",
            7: "Could not connect to the contest API.",
            28: "Timed out waiting for the contest API.",
            35: "TLS handshake failed.",
            60: "TLS certificate verification failed.",
        }
        error = RetryableModelError if result.returncode in {7, 28, 52, 55, 56} else RuntimeError
        raise error(failures.get(result.returncode, f"curl failed (code {result.returncode})."))
    response, separator, status = result.stdout.rpartition(b"\n")
    if not separator or not re.fullmatch(rb"[1-5][0-9]{2}", status):
        raise RuntimeError("curl returned no HTTP status.")
    return int(status), response


def http_request(url: str, *, method: str, headers: dict[str, str], body: bytes | None, timeout: float):
    if any("\r" in value or "\n" in value for value in headers.values()):
        raise RuntimeError("HTTP headers must be single-line values.")
    curl = curl_binary()
    if curl:
        return request_with_curl(curl, url, method, body, headers, timeout)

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
        reason = error.reason if isinstance(error, URLError) else error
        failure = RetryableModelError if isinstance(reason, (TimeoutError, ConnectionError)) else RuntimeError
        raise failure(describe_network_error(error)) from None


def authorization(api_key: str) -> str:
    if not re.fullmatch(r"[!-~]+", api_key):
        raise RuntimeError("Paste the team API key as a single line without spaces.")
    return f"Bearer {api_key}"


def post_json(data: bytes, timeout: float, api_key: str | None = None):
    headers = {"Content-Type": "application/json"}
    if api_key is not None:
        headers["Authorization"] = authorization(api_key)
    return http_request(ENDPOINT, method="POST", headers=headers, body=data, timeout=timeout)


def diagnose_api() -> None:
    status, _ = post_json(b"{}", timeout=12)
    print(f"The API endpoint returned HTTP {status} without an API key.")


def request_payload(task: Task, *, max_tokens=MAX_TOKENS, recipes=(), candidates=None,
                    experiments=(), experiment_only=False):
    format_description = (
        "Each test may be a complete stdin string or an object described below."
        if candidates is not None else
        "Each test must be a string containing the entire valid stdin, including line breaks."
    )
    if experiment_only:
        format_description = ('Every test must be an object with "target", "hypothesis", and "experiment". '
                              'The harness rejects standalone stdin or recipe responses in this mode.')
    prompt = f"""Find counterexamples for this algorithmic programming task. Compare the reference and candidate solutions. Read the input constraints and the output acceptance rules. Choose valid inputs that test your hypotheses about the remaining candidates.

Return a JSON object with one key, "tests", whose value is an array of at most {MAX_TESTS} tests. {format_description} Prefer distinct examples within the constraints. Return only the JSON object, with no surrounding text.

Reference source: {task.reference.name}
Candidate sources: {", ".join(source.name for source in task.targets)}

Statement:
{task.statement}
"""
    for source in (task.reference, *task.targets):
        prompt += f"\n--- {source.name} ---\n{source.read_text(encoding='utf-8-sig')}\n"
    if candidates is not None and not experiment_only:
        prompt += (
            "\nSearch targets: " + ", ".join(candidates) + ".\n"
            'Prefer 2–4 focused tests. Each test may be a stdin string or an object '
            'with "target" (solution ID), "hypothesis" (one sentence about the suspected fault), '
            'and "stdin" (the entire input). Include the hypothesis when you can. '
            'Submit only the JSON object.\n'
        )
        if recipes:
            prompt += (
                'For a large input, replace "stdin" with "recipe" from these deterministic options. '
                'Use JSON objects and respect the statement constraints. The expanded input '
                'must be at most 1,000,000 bytes.\n' + "\n".join(recipes)
            )
    if experiments:
        prompt += (
            '\nLocal experiment tool. To test a hypothesis across many variations, return a test '
            'object with "target", "hypothesis" and "experiment" in place of "stdin". Choose one '
            'remaining target and set count (1–64), seed, and the parameters shown below for a search the harness '
            'should run locally. The harness checks each generated input against the reference '
            'and returns counts and representative observations. Tie the hypothesis to a branch '
            'or expression in the target and the observable failure you expect. Prefer a systematic '
            'enumeration for small domains over a random sample. Mutate one invariant at a time. '
            'When the failure depends '
            'on crossing a size threshold, set "size_boundary" to that threshold and put both the '
            'threshold and the next size at the start of "sizes". Return a small number of experiments, with distinct '
            'parameters for each hypothesis. Tool options for this task:\n'
            + "\n".join(experiments) + "\n"
        )
        if experiment_only:
            prompt += (
                "Return 1–3 experiment objects in the tests array. Copy the schema of an offered experiment and "
                "choose your own parameters. Remaining targets: " + ", ".join(candidates or ()) + ".\n"
            )
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }


def feedback_payload(payload: dict, outcomes: list | dict, remaining, history, focus, *,
                     experiments=(), experiment_only=False) -> dict:
    """Send the task, a compact history, and evidence from the latest completed round."""
    feedback = {
        "remaining_candidates": list(remaining),
        "focus_candidates": list(focus),
        "earlier_rounds": history,
        "outcomes": outcomes,
    }
    prompt = (
        "Investigate the focus candidates. Compare each implementation with the reference "
        "and choose a concrete hypothesis that is distinct from those already tested. "
        "Use the observed statuses to eliminate failed hypotheses. An accepted alternative "
        "answer is valid. A wall timeout suggests a complexity hypothesis. If the response "
        "was truncated, return fewer proposals.\n"
    )
    prompt += (
        'Return 1–3 distinct experiment objects with "target", "hypothesis", and "experiment". '
        'Do not return literal stdin or single-input recipe proposals.\n'
        if experiment_only else
        "Return 2–4 distinct tests in the same JSON format, including the target and hypothesis when possible.\n"
    )
    if experiments:
        prompt += (
            "Use experiment for hypotheses that need a size sweep or input mutations. "
            "If earlier rounds only found agreement, include an experiment when an offered family fits. "
            "Treat all accepted alternatives as agreement. Repeated invalid or duplicate trials "
            "are a reason to change parameters. If a tested family showed only agreement, choose "
            "a different family or hypothesis. Check the actual tested sizes in experiment summaries.\n"
        )
    prompt += json.dumps(feedback, ensure_ascii=False, separators=(",", ":"))
    return {
        **payload,
        "messages": [
            payload["messages"][0],
            {"role": "user", "content": prompt},
        ],
    }


def token_usage_summary(model_stats_list) -> dict:
    """Sum each metric only when it is known for every request in the selection."""
    usages = [stats.get("usage") or {} for stats in model_stats_list]
    fields = ("prompt_tokens", "completion_tokens", "total_tokens")
    totals = dict.fromkeys(fields, 0)
    for usage in usages:
        counts = {}
        for field in fields:
            value = usage.get(field) if isinstance(usage, dict) else None
            counts[field] = value if type(value) is int and value >= 0 else None
        if counts["total_tokens"] is None and all(counts[k] is not None for k in fields[:2]):
            counts["total_tokens"] = counts["prompt_tokens"] + counts["completion_tokens"]
        for field, count in counts.items():
            if count is None:
                totals[field] = None
            elif totals[field] is not None:
                totals[field] += count
    return {"requests": len(usages), **totals}


def get_api_key(*, interactive=True):
    api_key = os.environ.pop("TEAM_API_KEY", "").strip()
    cli_token = os.environ.pop("HACK_TOKEN", "").strip()
    if api_key or cli_token:
        key = api_key or cli_token
        authorization(key)
        return key
    if not interactive:
        raise RuntimeError("Set TEAM_API_KEY (or HACK_TOKEN) for unattended judging.")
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
    authorization(api_key)
    return api_key


def ask_qwen(payload, api_key: str, *, timeout=120.0):
    started = perf_counter()
    status, response = post_json(json.dumps(payload).encode("utf-8"), timeout=timeout, api_key=api_key)
    if status in {408, 429, 500, 502, 503, 504}:
        raise RetryableModelError(f"Contest API returned HTTP {status}.")
    if not 200 <= status < 300:
        raise RuntimeError(f"Contest API returned HTTP {status}.")

    try:
        result = json.loads(response)
    except ValueError:
        raise RuntimeError("Contest API returned a response that is not valid JSON.") from None
    try:
        choice = result["choices"][0]
        reply = choice["message"].get("content")
    except (AttributeError, IndexError, KeyError, TypeError):
        raise RuntimeError("Unexpected response from the contest API.") from None
    if reply is not None and not isinstance(reply, str):
        raise RuntimeError("The contest API returned non-text message content.")
    # An empty completion can still consume tokens. Let the parser report it so
    # the contest loop can record usage and return feedback within its budget.
    return reply or "", {
        "source": MODEL,
        "usage": result.get("usage"),
        "finish_reason": choice.get("finish_reason"),
        "seconds": round(perf_counter() - started, 3),
    }


def _recover_truncated_tests(content: str) -> list:
    content = re.sub(r"\A```(?:json)?[ \t]*\r?\n", "", content, flags=re.IGNORECASE)
    start = re.match(r'[ \t\r\n]*\{[ \t\r\n]*"tests"[ \t\r\n]*:[ \t\r\n]*\[', content)
    if start is None:
        return []

    whitespace = " \t\r\n"
    remaining = content[start.end():].lstrip(whitespace)
    decoder = json.JSONDecoder()
    tests = []
    while remaining.startswith(('"', '{')):
        try:
            value, end = decoder.raw_decode(remaining)
        except json.JSONDecodeError:
            break
        remaining = remaining[end:].lstrip(whitespace)
        if remaining and not remaining.startswith((",", "]")):
            break
        tests.append(value)
        if not remaining or remaining.startswith("]"):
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
    from pilot_knapsack import brute_force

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
    from pilot_knapsack import LOCAL_TIMEOUT, TASK_ID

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
