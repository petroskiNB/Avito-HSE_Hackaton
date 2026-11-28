"""Run one Qwen request per contest task and optionally submit the verified ZIP."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import NAMESPACE_URL, uuid5
from zipfile import BadZipFile

import contest_submission
from local_judge import check_inputs, load_task, write_countertests
from public_search import CHECKERS, LOCAL_TIMEOUTS, TASKS
from qwen_baseline import ask_qwen, get_api_key, parse_reply, request_payload
import qwen_numeric_inputs
import qwen_structured_inputs


STRUCTURED_TASKS = {3, 7, 8, 10}
TERMINAL_STATES = {
    "done", "finished", "completed", "checked", "graded", "failed", "error",
    "rejected", "canceled", "cancelled",
}


def save_report(path: Path, report: dict) -> None:
    with TemporaryDirectory(dir=path.parent, prefix="qwen-report-") as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


def check_proposals(task_id, task, workdir, reply, cxx):
    proposals = parse_reply(reply)
    normalizer = qwen_structured_inputs if task_id in STRUCTURED_TASKS else qwen_numeric_inputs
    unique = {}
    invalid = 0
    for proposal in proposals:
        data = normalizer.normalize(task_id, proposal)
        if data is None:
            invalid += 1
        else:
            unique[data] = None

    timeouts = {}
    compile_errors = {}
    reference_failures = []
    tested, findings, remaining = check_inputs(
        task, workdir, unique.items(), LOCAL_TIMEOUTS.get(task_id, 2.0), cxx=cxx,
        checker=CHECKERS.get(task_id), timeouts=timeouts, compile_errors=compile_errors,
        reference_failures=reference_failures,
    )
    details = {
        "proposals": len(proposals),
        "invalid_inputs": invalid,
        "duplicate_inputs": len(proposals) - invalid - len(unique),
        "inputs_checked": tested,
        "found": {name: evidence for name, (_, evidence) in findings.items()},
        "remaining": remaining,
        "local_timeouts": sorted(timeouts.keys() & set(remaining)),
        "compile_errors": compile_errors,
        "reference_failures": reference_failures,
    }
    return details, findings


def cleanup_task_directory(directory: TemporaryDirectory) -> str | None:
    # Windows can briefly hold an executable open after a timed-out run.
    last_error = None
    for delay in (0, 0.1, 0.2, 0.4, 0.8):
        if delay:
            sleep(delay)
        try:
            directory.cleanup()
        except PermissionError as error:
            last_error = str(error)
        except OSError as error:
            return str(error)
        else:
            return None
    return last_error


def run_batch(args, api_key: str, report_path: Path) -> dict:
    report = {"tasks_requested": list(dict.fromkeys(args.tasks)), "tasks": {}, "verified": 0}
    all_findings = {}
    for task_id in report["tasks_requested"]:
        print(f"Task {task_id}: requesting Qwen and checking its inputs...", file=sys.stderr, flush=True)
        entry = {}
        stage = "load"
        directory = None
        try:
            directory = TemporaryDirectory(prefix=f"qwen-task-{task_id}-")
            workdir = Path(directory.name).resolve()
            task = load_task(args.archive, task_id, workdir)
            payload = request_payload(task)
            payload["messages"][0]["content"] += (
                "\nKeep the proposed inputs compact enough to fit JSON. "
                "Aim for a different failure per input. Use at most 1000 vertices for graph cases."
            )
            stage = "model"
            reply, entry["model"] = ask_qwen(payload, api_key)
            stage = "local_check"
            details, findings = check_proposals(task_id, task, workdir, reply, args.cxx)
            entry.update(details)
            all_findings.update(findings)
        except (OSError, KeyError, ValueError, RuntimeError, BadZipFile, subprocess.TimeoutExpired) as error:
            entry["error"] = str(error)
            entry["stage"] = stage
        finally:
            if directory is not None:
                warning = cleanup_task_directory(directory)
                if warning is not None:
                    entry["cleanup_warning"] = warning
        report["tasks"][str(task_id)] = entry
        report["verified"] = len(all_findings)
        save_report(report_path, report)
        if "error" in entry:
            print(f"Task {task_id}: {entry['error']}", file=sys.stderr, flush=True)
        else:
            print(f"Task {task_id}: {len(entry['found'])} locally confirmed.", file=sys.stderr, flush=True)
        if "cleanup_warning" in entry:
            print(f"Task {task_id}: temporary directory cleanup warning: {entry['cleanup_warning']}",
                  file=sys.stderr, flush=True)

    if all_findings:
        write_countertests(args.output, all_findings)
        report["archive"] = str(args.output)
    save_report(report_path, report)
    return report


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


def upload_and_wait(output: Path, api_key: str, report: dict, report_path: Path) -> None:
    submission = report.setdefault("submission", {})
    submission_id = submission.get("id")
    if not submission_id:
        digest = sha256(output.read_bytes()).hexdigest()
        idempotency_key = str(uuid5(NAMESPACE_URL, f"{contest_submission.API}/submissions/{digest}"))
        response = contest_submission.submit(output, api_key, idempotency_key)
        submission["response"] = response
        submission_id = submission_identifier(response)
        submission["id"] = submission_id
        save_report(report_path, report)
        if not submission_id:
            raise RuntimeError("Upload returned no recognizable submission ID. See the report for the response.")

    print(f"Submission ID: {submission_id}", file=sys.stderr, flush=True)
    deadline = monotonic() + 300
    last_phase = None
    while monotonic() < deadline:
        response = contest_submission.status(submission_id, api_key)
        record = submission_record(response)
        submission["status"] = response
        save_report(report_path, report)
        phase = str(record.get("status") or record.get("state") or "unknown").lower()
        if phase != last_phase:
            print(f"Platform status: {phase}", file=sys.stderr, flush=True)
            last_phase = phase
        if phase in TERMINAL_STATES or record.get("finished_at") or record.get("completed_at"):
            return
        sleep(4)
    print("The platform has the archive. Resume checking with --upload-only.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("problems.zip"))
    parser.add_argument("--output", type=Path, default=Path("qwen-contest.zip"))
    parser.add_argument("--tasks", type=int, choices=TASKS, nargs="+", default=list(TASKS))
    parser.add_argument("--cxx", default="g++")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true", help="Upload the ZIP and check its official status.")
    mode.add_argument("--upload-only", action="store_true", help="Resume upload or status checks for a saved ZIP.")
    args = parser.parse_args()
    report_path = args.output.with_suffix(".report.json")

    if args.upload_only:
        if not args.output.is_file() or not report_path.is_file():
            parser.exit(1, "The ZIP and its report are required to resume upload.\n")
    else:
        if args.output.exists() or report_path.exists():
            parser.exit(1, "Run already exists. Use another --output or resume with --upload-only.\n")
        if not args.archive.is_file() or not args.output.parent.is_dir():
            parser.exit(1, "Check the problems archive and output directory.\n")

    try:
        api_key = get_api_key()
        if args.upload_only:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        else:
            report = run_batch(args, api_key, report_path)
        if (args.submit or args.upload_only) and report.get("archive"):
            try:
                upload_and_wait(args.output, api_key, report, report_path)
            except (OSError, ValueError, RuntimeError) as error:
                report.setdefault("submission", {})["error"] = str(error)
                save_report(report_path, report)
                raise
        print(json.dumps({
            "verified": report["verified"],
            "archive": report.get("archive"),
            "report": str(report_path),
            "submission": report.get("submission"),
        }, ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError, EOFError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
