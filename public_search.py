"""Search the public contest problems sequentially using reproducible input families."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile

from local_judge import check_inputs, load_task, write_countertests
import public_checkers
import public_inputs


TASKS = {
    1: public_inputs.ambulance,
    2: public_inputs.euclid,
    3: public_inputs.file_manager,
    4: public_inputs.knapsack,
    5: public_inputs.cash_desks,
    6: public_inputs.internet,
    7: public_inputs.tournament,
    8: public_inputs.graph,
    9: public_inputs.fibonacci,
    10: public_inputs.polygon,
}
CHECKERS = {3: public_checkers.file_manager, 7: public_checkers.tournament}
# Local wall-clock timeouts are diagnostic. Give Python precomputation time to
# finish on Windows so we can distinguish a parser error from a local timeout.
LOCAL_TIMEOUTS = {9: 6.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("problems.zip"))
    parser.add_argument("--output", type=Path, default=Path("public-countertests.zip"))
    parser.add_argument("--tasks", type=int, choices=TASKS, nargs="+", default=list(TASKS))
    parser.add_argument("--cxx", default="g++", help="Path to a C++17 compiler.")
    args = parser.parse_args()

    if args.output.exists():
        parser.exit(1, f"Output already exists: {args.output}\n")
    if not args.archive.is_file() or not args.output.parent.is_dir():
        parser.exit(1, "Check the archive path and the output directory.\n")

    all_findings = {}
    task_reports = {}
    for task_id in dict.fromkeys(args.tasks):
        print(f"Checking task {task_id}...", file=sys.stderr, flush=True)
        started = perf_counter()
        try:
            with TemporaryDirectory(prefix=f"contest-{task_id}-") as directory:
                workdir = Path(directory).resolve()
                task = load_task(args.archive, task_id, workdir)
                timeouts = {}
                compile_errors = {}
                tested, findings, remaining = check_inputs(
                    task, workdir, TASKS[task_id](), LOCAL_TIMEOUTS.get(task_id, 2.0), cxx=args.cxx,
                    checker=CHECKERS.get(task_id), timeouts=timeouts, compile_errors=compile_errors,
                )
        except (OSError, KeyError, ValueError, RuntimeError, BadZipFile, subprocess.TimeoutExpired) as error:
            task_reports[task_id] = {"error": str(error)}
            continue

        all_findings.update(findings)
        task_reports[task_id] = {
            "inputs_checked": tested,
            "found": sorted(findings),
            "remaining": remaining,
            "local_timeout_candidates": [name for name in remaining if name in timeouts],
            "compile_errors": compile_errors,
            "seconds": round(perf_counter() - started, 3),
        }

    if all_findings:
        write_countertests(args.output, all_findings)
    print(json.dumps({
        "verified": len(all_findings),
        "tasks": task_reports,
        "archive": str(args.output) if all_findings else None,
    }, indent=2))
    if any("error" in report or report["compile_errors"] for report in task_reports.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
