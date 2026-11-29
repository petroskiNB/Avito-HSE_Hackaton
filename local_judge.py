"""Run reviewed contest solutions sequentially against local inputs."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryFile
from time import monotonic, perf_counter
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


@dataclass(frozen=True)
class Task:
    statement: str
    reference: Path
    targets: tuple[Path, ...]
    public_task_id: int | None = None
    validator: Path | None = None
    checker: Path | None = None


@dataclass(frozen=True)
class Run:
    stdout: bytes
    stderr: bytes
    returncode: int | None
    seconds: float


class TaskDeadlineExceeded(TimeoutError):
    """An absolute limit cut off local work before its own timeout."""


def bounded_timeout(timeout: float, deadline: float | None) -> float:
    if deadline is None:
        return timeout
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TaskDeadlineExceeded("Task wall-clock budget expired.")
    return min(timeout, remaining)


# Hashes of the original statement.md bytes in the public release. Keeping these
# here allows a renamed/repacked ZIP or a subset to retain its reviewed rules.
_PUBLIC_STATEMENTS = {
    1: "a29657f6dacb5d3a33e0d3cdc45bf3ebd2ea1e4c17375d4288c34a0f0afc50cb",
    2: "0b6786afc24eba52caaf4cb1970e7133ef9731e1a25ed6a134c376ea7669a72a",
    3: "fc74c187321bb4ebe91324e5f650bf33ccdbec73249db4f8e274c69e5d916396",
    4: "4516173f6115730d9943110547894b76ed39b67169a07d46e36704842a328f11",
    5: "1d4ea6ac4bd0dd10ae12e80413e56e6a79421ff725bb7316502305412915e81c",
    6: "839bacea006efc303b4ebca9d9c09fa57e57d9182bd83e59a9a0c4894fdb5142",
    7: "407c28e1120bdf51209fc2ed821aa1c3a0a5f3458999b40de63bb82b40133cfb",
    8: "5945485e9df3258d5c97aef9327a3e80060e313297b5d578c28e34a42d198296",
    9: "23b1a75f01a5f5d825094d316bcd6d153cf7d2675167880ecc35a391520c9eb7",
    10: "92b77944172a90c6df1f66d722d87701148ce5be2aa2547ba0c1c0837d3eb317",
}


def discover_tasks(archive: Path) -> tuple[int, ...]:
    """Discover numbered task directories without consulting a contest-specific list."""
    with ZipFile(archive) as bundle:
        task_ids = set()
        for name in bundle.namelist():
            match = re.fullmatch(r"([1-9][0-9]*)/statement\.md", name)
            if match:
                task_ids.add(int(match[1]))
    if not task_ids:
        raise ValueError("Archive contains no numbered task directories with statement.md")
    return tuple(sorted(task_ids))


def pack_task_directory(source: Path, output: Path) -> Path:
    """Normalize an extracted task or directory of numbered tasks to the ZIP layout."""
    if (source / "statement.md").is_file():
        task_ids = {match[1] for path in source.iterdir()
                    if (match := re.fullmatch(r"([1-9][0-9]*)-correct\.(?:py|cpp)", path.name))}
        if len(task_ids) != 1:
            raise ValueError("A single task directory needs one numbered reference, e.g. 7-correct.py.")
        tasks = [(task_ids.pop(), source)]
    else:
        tasks = [(path.name, path) for path in sorted(source.iterdir())
                 if path.is_dir() and not path.is_symlink() and re.fullmatch(r"[1-9][0-9]*", path.name)]

    with ZipFile(output, "x") as archive:
        root_header = source / "testlib.h"
        if root_header.is_file() and not root_header.is_symlink():
            archive.writestr(ZipInfo("testlib.h"), root_header.read_bytes())
        for task_id, folder in tasks:
            allowed = re.compile(
                rf"statement\.md|testlib\.h|{task_id}-(?:correct|[1-9][0-9]*)\.(?:py|cpp)"
                rf"|(?:{task_id}-)?(?:validator|checker)\.(?:py|cpp)"
            )
            for path in sorted(folder.iterdir()):
                if path.is_file() and not path.is_symlink() and allowed.fullmatch(path.name):
                    archive.writestr(ZipInfo(f"{task_id}/{path.name}"), path.read_bytes())
    return output


def load_task(archive: Path, task_id: int, workdir: Path) -> Task:
    """Extract a task and optional organizer tools from the numbered ZIP layout."""
    source_name = re.compile(rf"{task_id}/({task_id}-(correct|[1-9][0-9]*)\.(?:py|cpp))")
    tool_name = re.compile(rf"{task_id}/(?:{task_id}-)?(validator|checker)\.(py|cpp)")
    statement_name = f"{task_id}/statement.md"
    workdir = workdir.resolve()
    with ZipFile(archive) as bundle:
        names = bundle.namelist()
        if names.count(statement_name) != 1:
            raise ValueError(f"Task {task_id} needs exactly one statement.md")
        raw_statement = bundle.read(statement_name)
        statement = raw_statement.decode("utf-8-sig")
        sources = {}
        for info in bundle.infolist():
            if match := source_name.fullmatch(info.filename):
                filename, role = match.groups()
            elif match := tool_name.fullmatch(info.filename):
                role, extension = match.groups()
                filename = f"{role}.{extension}"
            else:
                continue
            if role in sources:
                raise ValueError(f"Task {task_id} has multiple sources for {role}")
            source = workdir / filename
            source.write_bytes(bundle.read(info))
            sources[role] = source

        validator = sources.pop("validator", None)
        checker = sources.pop("checker", None)
        if any(path and path.suffix == ".cpp" for path in (validator, checker)):
            for header in (f"{task_id}/testlib.h", "testlib.h"):
                if names.count(header) > 1:
                    raise ValueError(f"Archive contains duplicate {header}")
                if header in names:
                    (workdir / "testlib.h").write_bytes(bundle.read(header))
                    break

    reference = sources.pop("correct", None)
    if reference is None or not sources:
        raise ValueError(f"Task {task_id} needs a reference and at least one target")
    targets = tuple(sources[role] for role in sorted(sources, key=int))
    public_id = task_id if sha256(raw_statement).hexdigest() == _PUBLIC_STATEMENTS.get(task_id) else None
    return Task(statement, reference, targets, public_id, validator, checker)


def prepare(source: Path, cxx: str = "g++", *, standard: str = "c++17",
            deadline: float | None = None, judge_python: str | None = None) -> tuple[str, ...]:
    bounded_timeout(60, deadline)
    if source.suffix == ".py":
        if judge_python is not None:
            return judge_python, "-B", str(source)
        return sys.executable, "-I", "-B", str(source)
    if source.suffix != ".cpp":
        raise ValueError(f"Unsupported source: {source}")

    binary = source.with_suffix(".exe")
    if Path(cxx).stem.lower() == "cl":
        msvc_standard = standard.replace("gnu++", "c++")
        command = [cxx, "/nologo", f"/std:{msvc_standard}", "/O2", "/EHsc", f"/Fe{binary}", str(source)]
    else:
        flags = ["-pipe", "-fmax-errors=3"] if judge_python is not None else []
        command = [cxx, f"-std={standard}", "-O2", *flags, str(source), "-o", str(binary)]
    result = run_captured(command, None, source.parent, 60, deadline)
    if result.returncode != 0:
        message = (result.stdout + result.stderr).decode(errors="replace").strip()
        raise RuntimeError(f"Compilation failed for {source.name}:\n{message}")
    return (str(binary),)


def solution_environment():
    environment = os.environ.copy()
    environment.pop("TEAM_API_KEY", None)
    environment.pop("HACK_TOKEN", None)
    environment.update(PYTHONINTMAXSTRDIGITS="0", LANG="C.UTF-8")
    return environment


def run_captured(command, data, workdir, timeout, deadline):
    environment = solution_environment()
    # Windows subprocess.run waits for inherited output pipes to close after killing
    # the direct child. Real files keep that wait bounded even for compiler drivers.
    if os.name == "nt" and deadline is not None:
        with TemporaryFile() as stdin, TemporaryFile() as stdout, TemporaryFile() as stderr:
            if data is not None:
                stdin.write(data)
                stdin.seek(0)
            effective = bounded_timeout(timeout, deadline)
            try:
                result = subprocess.run(
                    command, stdin=stdin, stdout=stdout, stderr=stderr, cwd=workdir,
                    env=environment, timeout=effective, check=False,
                )
            except subprocess.TimeoutExpired as error:
                if effective < timeout:
                    raise TaskDeadlineExceeded("Task wall-clock budget expired.") from error
                stdout.seek(0)
                stderr.seek(0)
                raise subprocess.TimeoutExpired(command, effective, stdout.read(), stderr.read()) from error
            stdout.seek(0)
            stderr.seek(0)
            return subprocess.CompletedProcess(command, result.returncode, stdout.read(), stderr.read())
    effective = bounded_timeout(timeout, deadline)
    try:
        return subprocess.run(
            command, input=data, capture_output=True, cwd=workdir, env=environment,
            timeout=effective, check=False,
        )
    except subprocess.TimeoutExpired as error:
        if effective < timeout:
            raise TaskDeadlineExceeded("Task wall-clock budget expired.") from error
        raise


def run(command: tuple[str, ...], data: bytes, workdir: Path, timeout: float, *,
        deadline: float | None = None) -> Run:
    started = perf_counter()
    try:
        result = run_captured(command, data, workdir, timeout, deadline)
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
