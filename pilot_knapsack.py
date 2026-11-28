"""Find locally verified counterexamples for task 4 with small exhaustive inputs."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from local_judge import check_inputs, load_task, write_countertests


TASK_ID = 4
LOCAL_TIMEOUT = 2.0


def cases():
    items = tuple(product(range(1, 4), repeat=2))
    for count in (1, 2):
        for capacity in range(1, 4):
            for selection in product(items, repeat=count):
                weights, values = zip(*selection)
                lines = [
                    f"{count} {capacity}",
                    " ".join(map(str, weights)),
                    " ".join(map(str, values)),
                ]
                yield ("\n".join(lines) + "\n").encode("ascii"), capacity, selection


def brute_force(capacity, items):
    best = 0
    for count in range(1, len(items) + 1):
        for subset in combinations(items, count):
            if sum(weight for weight, _ in subset) <= capacity:
                best = max(best, sum(value for _, value in subset))
    return str(best).encode("ascii")


def search(archive: Path):
    with TemporaryDirectory(prefix="countertest-") as directory:
        workdir = Path(directory).resolve()
        task = load_task(archive, TASK_ID, workdir)
        inputs = ((data, brute_force(capacity, items)) for data, capacity, items in cases())
        return check_inputs(task, workdir, inputs, LOCAL_TIMEOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("problems.zip"))
    parser.add_argument("--output", type=Path, default=Path("knapsack-pilot.zip"))
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(f"Output already exists: {args.output}")
        tested, findings, remaining = search(args.archive)
        if findings:
            write_countertests(args.output, findings)
    except (OSError, KeyError, ValueError, RuntimeError, BadZipFile, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"{error}\n")

    report = {
        "inputs_checked": tested,
        "findings": {filename: evidence for filename, (_, evidence) in sorted(findings.items())},
        "remaining": remaining,
        "archive": str(args.output) if findings else None,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
