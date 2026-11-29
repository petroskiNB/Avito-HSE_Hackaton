"""Measure local child-process CPU time in the sequential contest runner."""

import os
import subprocess
from tempfile import TemporaryFile
from time import monotonic

from local_judge import TaskDeadlineExceeded, bounded_timeout, solution_environment


def cpu_seconds(command, data, workdir, timeout, *, deadline=None):
    if os.name == "nt":
        return windows_cpu_seconds(command, data, workdir, timeout, deadline=deadline)

    import resource

    def child_cpu():
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        return usage.ru_utime + usage.ru_stime

    before = child_cpu()
    effective = bounded_timeout(timeout, deadline)
    try:
        subprocess.run(command, input=data, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       cwd=workdir, env=solution_environment(), timeout=effective, check=False)
    except subprocess.TimeoutExpired as error:
        if effective < timeout:
            raise TaskDeadlineExceeded("Task wall-clock budget expired.") from error
    return child_cpu() - before


def windows_cpu_seconds(command, data, workdir, timeout, *, deadline=None):
    import ctypes
    from ctypes import wintypes

    get_times = ctypes.WinDLL("kernel32", use_last_error=True).GetProcessTimes
    get_times.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    get_times.restype = wintypes.BOOL
    with TemporaryFile() as stdin:
        stdin.write(data)
        stdin.seek(0)
        effective = bounded_timeout(timeout, deadline)
        started = monotonic()
        with subprocess.Popen(command, stdin=stdin, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              cwd=workdir, env=solution_environment()) as child:
            try:
                child.wait(timeout=max(0, effective - (monotonic() - started)))
            except subprocess.TimeoutExpired as error:
                child.kill()
                child.wait()
                if effective < timeout:
                    raise TaskDeadlineExceeded("Task wall-clock budget expired.") from error
            times = [wintypes.FILETIME() for _ in range(4)]
            if not get_times(int(child._handle), *(ctypes.byref(time) for time in times)):
                raise ctypes.WinError(ctypes.get_last_error())
    return sum((time.dwHighDateTime << 32) | time.dwLowDateTime for time in times[-2:]) / 10_000_000
