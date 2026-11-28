"""Generate and measure one local worst-case input per remaining slow solution."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from string import ascii_lowercase
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from local_judge import check_inputs, load_task, write_countertests
from public_checkers import file_manager
from public_inputs import encode, graph_case


def cases():
    yield 2, "2-5", b"1000000000\n1000000000\n", b"1000000000", None, 2.0

    suffixes = product(ascii_lowercase, repeat=3)
    names = [("a" * 1997 + "".join(next(suffixes)),) for _ in range(1000)]
    targets = (500, 1000, 250, 750, 1, 501, 998, 2, 777, 123)
    yield 3, "3-2", encode(((1000,), *names, (len(targets),), targets)), None, file_manager, 0.5

    n = 50_000
    data, answer = graph_case(n, [(node, node + 1) for node in range(1, n)], 1, n)
    yield 8, "8-4", data, answer, None, 2.0

    layers = [(2 * layer, 2 * layer + 1) for layer in range(1, 21)]
    finish = layers[-1][-1] + 1
    edges = [(1, node) for node in layers[0]]
    for left, right in zip(layers, layers[1:]):
        edges.extend(product(left, right))
    edges.extend((node, finish) for node in layers[-1])
    # The reverse search inspects these same-layer edges on every revisit, but never enqueues them.
    edges.extend([(2, 3)] * 50_000)
    data, answer = graph_case(finish, edges, 1, finish)
    yield 8, "8-5", data, answer, None, 2.0

    # A one-digit query maximizes I/O calls under the one-million-byte input limit.
    queries = 499_996
    data = f"{queries}\n".encode("ascii") + b"1\n" * queries
    yield 9, "9-3", data, b"Yes\n" * queries, None, 2.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("problems.zip"))
    parser.add_argument("--output", type=Path, default=Path("contest-timeout-candidates.zip"))
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    if args.output.exists():
        parser.exit(1, f"Output already exists: {args.output}\n")
    if not args.archive.is_file() or not args.output.parent.is_dir():
        parser.exit(1, "Check the archive path and the output directory.\n")

    report = {}
    candidates = {}
    for task_id, target, data, answer, checker, timeout in cases():
        print(f"Stress testing {target}...", file=sys.stderr, flush=True)
        try:
            with TemporaryDirectory(prefix=f"stress-{task_id}-") as directory:
                workdir = Path(directory).resolve()
                task = load_task(args.archive, task_id, workdir)
                task = replace(task, targets=tuple(path for path in task.targets if path.stem == target))
                if len(task.targets) != 1:
                    raise RuntimeError(f"Missing solution {target}")
                timeouts = {}
                _, findings, _ = check_inputs(
                    task, workdir, [(data, answer)], timeout, cxx=args.cxx, checker=checker, timeouts=timeouts,
                    reference_timeout=6.0,
                )
        except (OSError, KeyError, RuntimeError, BadZipFile, subprocess.TimeoutExpired) as error:
            report[target] = {"error": str(error)}
            continue

        name = f"{target}.in"
        if name in findings:
            candidates[name] = findings[name]
            report[target] = findings[name][1]["status"]
        elif target in timeouts:
            candidates[name] = (data, {})
            report[target] = "local_timeout"
        else:
            report[target] = "matched"

    if candidates:
        write_countertests(args.output, candidates)
    print(json.dumps({"results": report, "archive": str(args.output) if candidates else None}, indent=2))


if __name__ == "__main__":
    main()
