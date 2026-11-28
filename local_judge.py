"""Run reviewed contest solutions sequentially against local inputs."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile


@dataclass(frozen=True)
class Task:
    statement: str
    reference: Path
    targets: tuple[Path, ...]


@dataclass(frozen=True)
class Run:
    stdout: bytes
    stderr: bytes
    returncode: int | None
    seconds: float


def load_task(archive: Path, task_id: int, workdir: Path) -> Task:
    """Materialize only the recognized source files for one contest task."""
    source_name = re.compile(rf"{task_id}/({task_id}-(correct|[1-9]\d*)\.(py|cpp))")
    with ZipFile(archive) as bundle:
        statement = bundle.read(f"{task_id}/statement.md").decode("utf-8-sig")
        matches = [source_name.fullmatch(name) for name in bundle.namelist()]
        sources = {}
        for match in matches:
            if match is None:
                continue
            filename, role, _ = match.groups()
            if role in sources:
                raise ValueError(f"Task {task_id} has multiple sources for {role}")
            source = workdir / filename
            source.write_bytes(bundle.read(match[0]))
            sources[role] = source

    reference = sources.pop("correct", None)
    if reference is None or not sources:
        raise ValueError(f"Task {task_id} needs a reference and at least one target")
    targets = tuple(sources[role] for role in sorted(sources, key=int))
    return Task(statement, reference, targets)


def prepare(source: Path, cxx: str = "g++") -> tuple[str, ...]:
    if source.suffix == ".py":
        return sys.executable, "-I", "-B", str(source)
    if source.suffix != ".cpp":
        raise ValueError(f"Unsupported source: {source}")

    binary = source.with_suffix(".exe")
    if Path(cxx).stem.lower() == "cl":
        command = [cxx, "/nologo", "/std:c++17", "/O2", "/EHsc", f"/Fe{binary}", str(source)]
    else:
        command = [cxx, "-std=c++17", "-O2", str(source), "-o", str(binary)]
    result = subprocess.run(
        command,
        cwd=source.parent,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if result.returncode != 0:
        message = (result.stdout + result.stderr).decode(errors="replace").strip()
        raise RuntimeError(f"Compilation failed for {source.name}:\n{message}")
    return (str(binary),)


def run(command: tuple[str, ...], data: bytes, workdir: Path, timeout: float) -> Run:
    environment = os.environ.copy()
    environment.pop("TEAM_API_KEY", None)
    environment.pop("HACK_TOKEN", None)
    started = perf_counter()
    try:
        result = subprocess.run(
            command,
            input=data,
            capture_output=True,
            cwd=workdir,
            env=environment,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        return Run(error.stdout or b"", error.stderr or b"", None, perf_counter() - started)
    return Run(result.stdout, result.stderr, result.returncode, perf_counter() - started)


def check_inputs(
    task: Task,
    workdir: Path,
    inputs: Iterable[tuple[bytes, bytes | None]],
    timeout: float,
    *,
    cxx: str = "g++",
    checker: Callable[[bytes, bytes, bytes], bool] | None = None,
    timeouts: dict[str, bytes] | None = None,
    compile_errors: dict[str, str] | None = None,
    reference_timeout: float | None = None,
    reference_failures: list[str] | None = None,
):
    """Compare answers with a checker or as tokens for tasks with unique outputs."""
    reference = prepare(task.reference, cxx)
    remaining = {}
    for path in task.targets:
        try:
            remaining[path.stem] = prepare(path, cxx)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            if compile_errors is None:
                raise
            compile_errors[path.stem] = str(error)
    findings = {}
    tested = 0
    for data, independent in inputs:
        tested += 1
        official = run(reference, data, workdir, reference_timeout if reference_timeout is not None else timeout)
        expected = official.stdout.split()
        if official.returncode != 0:
            failure = f"Reference failed on input {tested} (exit={official.returncode})"
        elif independent is not None and expected != independent.split():
            failure = f"Reference disagrees with the independent answer on input {tested}"
        elif checker is not None and not checker(data, official.stdout, official.stdout):
            failure = f"Reference output failed the checker on input {tested}"
        else:
            failure = None
        if failure:
            if reference_failures is None:
                raise RuntimeError(failure)
            reference_failures.append(failure)
            continue

        for name, command in list(remaining.items()):
            result = run(command, data, workdir, timeout)
            if result.returncode is None:
                if timeouts is not None:
                    timeouts.setdefault(name, data)
                continue
            if result.returncode == 0:
                matches = checker(data, official.stdout, result.stdout) if checker else result.stdout.split() == expected
                if matches:
                    continue

            findings[f"{name}.in"] = (data, {
                "status": "runtime_error" if result.returncode else "wrong_answer",
                "expected": official.stdout.decode("utf-8", errors="replace").strip(),
                "stdout": result.stdout.decode("utf-8", errors="replace").strip(),
                "returncode": result.returncode,
            })
            del remaining[name]

        if not remaining:
            break

    return tested, findings, sorted(remaining.keys() | (compile_errors or {}).keys())


def write_countertests(output: Path, findings):
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for filename, (data, _) in sorted(findings.items()):
            archive.writestr(filename, data)
