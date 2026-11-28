"""Validate and normalize compact model proposals for numeric contest tasks."""

import re


MAX_INPUT_LENGTH = 16_000
MAX_NATURAL = 10**9
ALLOWED_INPUT = re.compile(r"[0-9+\- \t\r\n]+")
SIGNED_DECIMAL = re.compile(r"[+-]?[0-9]{1,5000}")


def _bounded_numbers(tokens: list[str]) -> list[int] | None:
    digits = [token.lstrip("0") or "0" for token in tokens]
    # Never convert arbitrary-length model output to an integer.
    if any(len(number) > 10 or not number.isdecimal() for number in digits):
        return None
    return [int(number) for number in digits]


def _matches(row: list[int], count: int, upper: int, lower: int = 1) -> bool:
    return len(row) == count and all(lower <= number <= upper for number in row)


def _valid_layout(task_id: int, rows: list[list[int]]) -> bool:
    if task_id == 1:
        return len(rows) == 1 and _matches(rows[0], 5, 10**6)
    if task_id == 2:
        return len(rows) == 2 and all(_matches(row, 1, MAX_NATURAL) for row in rows)
    if task_id == 4:
        if len(rows) != 3 or len(rows[0]) != 2:
            return False
        count, capacity = rows[0]
        return (
            1 <= count <= 100
            and 1 <= capacity <= 10_000
            and all(_matches(row, count, 100) for row in rows[1:])
        )
    if task_id == 5:
        if not _matches(rows[0], 1, 1_000) or len(rows) != rows[0][0] + 1:
            return False
        return all(
            len(row) == 4 and all(0 <= value <= limit for value, limit in zip(row, (23, 59, 23, 59)))
            for row in rows[1:]
        )
    if task_id == 6:
        return (
            len(rows) == 2
            and _matches(rows[0], 1, MAX_NATURAL)
            and _matches(rows[1], 31, MAX_NATURAL)
        )
    return False


def _normalize_fibonacci(rows: list[list[str]]) -> bytes | None:
    count_row = _bounded_numbers(rows[0])
    if count_row is None or not _matches(count_row, 1, 10**6) or len(rows) != count_row[0] + 1:
        return None

    lines = [str(count_row[0])]
    for row in rows[1:]:
        if len(row) != 1 or not SIGNED_DECIMAL.fullmatch(row[0]):
            return None
        token = row[0]
        digits = token.lstrip("+-").lstrip("0") or "0"
        sign = "-" if token.startswith("-") and digits != "0" else ""
        lines.append(sign + digits)
    return ("\n".join(lines) + "\n").encode("ascii")


def normalize(task_id: int, value: object) -> bytes | None:
    """Return canonical stdin bytes if a compact proposal satisfies the task's input format."""
    if not isinstance(value, str) or len(value) > MAX_INPUT_LENGTH or not ALLOWED_INPUT.fullmatch(value):
        return None
    rows = [line.split() for line in value.strip().splitlines()]
    if not rows or any(not row for row in rows):
        return None
    if task_id == 9:
        return _normalize_fibonacci(rows)

    numbers = []
    for row in rows:
        parsed = _bounded_numbers(row)
        if parsed is None:
            return None
        numbers.append(parsed)
    if not _valid_layout(task_id, numbers):
        return None
    return ("\n".join(" ".join(map(str, row)) for row in numbers) + "\n").encode("ascii")
