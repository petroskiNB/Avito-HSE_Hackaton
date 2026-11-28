"""Validate compact model-generated stdin for the structured public tasks."""

import re

from public_inputs import edge_distances, encode


MAX_INPUT_LENGTH = 16_000
MAX_GRAPH_VERTICES = 1000
INTEGER = re.compile(r"[+-]?[0-9]+")
FILE_NAME = re.compile(r"[a-z]{1,2000}")


def normalize(task_id: int, value: object) -> bytes | None:
    if not isinstance(value, str) or not value.isascii() or len(value) > MAX_INPUT_LENGTH:
        return None
    tokens = value.split()
    if task_id == 3:
        return _file_manager(tokens)

    validator = {7: _tournament, 8: _graph, 10: _polygon}.get(task_id)
    if validator is None:
        return None
    values = _integers(tokens)
    return validator(values) if values else None


def _integers(tokens: list[str]) -> list[int] | None:
    if any(INTEGER.fullmatch(token) is None for token in tokens):
        return None
    try:
        return list(map(int, tokens))
    except ValueError:
        return None


def _file_manager(tokens: list[str]) -> bytes | None:
    first = _integers(tokens[:1])
    if not first:
        return None
    n = first[0]
    if not 1 <= n <= 1000 or len(tokens) < n + 3:
        return None

    names = tokens[1:n + 1]
    if len(set(names)) != n or any(FILE_NAME.fullmatch(name) is None for name in names):
        return None
    queries = _integers(tokens[n + 1:])
    if not queries:
        return None
    count, *targets = queries
    if not 1 <= count <= 10 or len(targets) != count or any(not 1 <= t <= n for t in targets):
        return None
    return encode(((n,), *((name,) for name in names), (count,), targets))


def _tournament(values: list[int]) -> bytes | None:
    n, *scores = values
    if not 1 <= n <= 100 or len(scores) != n:
        return None
    if any(not 0 <= score <= 2 * (n - 1) for score in scores):
        return None
    if any(left < right for left, right in zip(scores, scores[1:])):
        return None

    # Assign each of the two points from every match to one endpoint. Integral
    # flow exists iff every subset can absorb the points from its internal
    # matches, and the totals agree. The smallest k scores test each size k.
    total = 0
    for k, score in enumerate(reversed(scores), 1):
        total += score
        if total < k * (k - 1):
            return None
    if total != n * (n - 1):
        return None
    return encode(((n,), scores))


def _graph(values: list[int]) -> bytes | None:
    if len(values) < 2:
        return None
    n, m = values[:2]
    if not 2 <= n <= MAX_GRAPH_VERTICES or not 1 <= m <= 100_000 or len(values) != 4 + 2 * m:
        return None

    pairs = list(zip(values[2::2], values[3::2], strict=True))
    if any(a == b or not 1 <= a <= n or not 1 <= b <= n for a, b in pairs):
        return None
    edges, endpoints = pairs[:-1], pairs[-1]
    adjacency = [[] for _ in range(n + 1)]
    for a, b in edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    if -1 in edge_distances(adjacency, 1)[1:]:
        return None
    return encode(((n, m), *edges, endpoints))


def _polygon(values: list[int]) -> bytes | None:
    if len(values) < 3:
        return None
    n, x, y = values[:3]
    if not 1 <= n <= 90_000 or len(values) != 3 + 2 * n:
        return None
    if any(abs(coordinate) > 10_000 for coordinate in values[1:]):
        return None

    vertices = list(zip(values[3::2], values[4::2], strict=True))
    if len(set(vertices)) != n or (n >= 3 and not _simple(vertices)):
        return None
    return encode(((n, x, y), *vertices))


def _cross(a: tuple[int, int], b: tuple[int, int], c: tuple[int, int]) -> int:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _simple(vertices: list[tuple[int, int]]) -> bool:
    edges = []
    n = len(vertices)
    for index, current in enumerate(vertices):
        previous = vertices[index - 1]
        following = vertices[(index + 1) % n]
        if _cross(previous, current, following) == 0:
            dot = ((previous[0] - current[0]) * (following[0] - current[0])
                   + (previous[1] - current[1]) * (following[1] - current[1]))
            if dot > 0:
                return False

        xmin, xmax = sorted((current[0], following[0]))
        ymin, ymax = sorted((current[1], following[1]))
        edges.append((xmin, xmax, ymin, ymax, index, current, following))

    edges.sort()
    for first, (_, xmax, ymin, ymax, index, a, b) in enumerate(edges):
        for second in range(first + 1, n):
            other_xmin, _, other_ymin, other_ymax, other_index, c, d = edges[second]
            if other_xmin > xmax:
                break
            if other_ymin > ymax or other_ymax < ymin or abs(index - other_index) in (1, n - 1):
                continue
            if _cross(a, b, c) * _cross(a, b, d) <= 0 and _cross(c, d, a) * _cross(c, d, b) <= 0:
                return False
    return True
