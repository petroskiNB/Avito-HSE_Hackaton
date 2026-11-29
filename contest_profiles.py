"""Reviewed local rules keyed by statement content. None of these generate inputs."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from heapq import heappop, heappush
import math
import re


@dataclass(frozen=True)
class Profile:
    name: str
    normalize: Callable[[str], bytes]
    accepts: Callable[[bytes, bytes, bytes], bool]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(token):
    require(re.fullmatch(rb"[+-]?[0-9]+", token), "Expected a decimal integer.")
    return int(token)


def text_rows(text):
    return [line.split() for line in text.encode("ascii").splitlines()]


def encode_rows(rows):
    return "".join(" ".join(map(str, row)) + "\n" for row in rows).encode("ascii")


def sorting(text):
    rows = text_rows(text)
    require(rows and len(rows[0]) == 1, "The first line must contain N.")
    n = integer(rows[0][0])
    if n == 0 and len(rows) == 1:
        rows.append([])
    require(0 <= n <= 10**6 and len(rows) == 2 and len(rows[1]) == n,
            "Expected 0 <= N <= 10^6 and exactly N integers on the second line.")
    values = list(map(integer, rows[1]))
    require(all(abs(a) <= 10**9 for a in values), "Array values must be in [-10^9, 10^9].")
    return encode_rows(([n], values))


def towers(text):
    rows = text_rows(text)
    require(rows and len(rows[0]) == 1, "The first line must contain N.")
    n = integer(rows[0][0])
    require(3 <= n <= 1200 and len(rows) == n + 1, "Expected 3..1200 towers and N coordinate rows.")
    points = [tuple(map(integer, row)) for row in rows[1:]]
    require(all(len(p) == 2 and all(abs(x) <= 10**4 for x in p) for p in points),
            "Each tower must have two coordinates in [-10000, 10000].")
    require(len(set(points)) == n, "All tower positions must be distinct.")
    return encode_rows(([n], *points))


def radio_answer(data, reference, output):
    tokens = output.split()
    rows = data.splitlines()
    n = int(rows[0])
    if len(tokens) != n + 1:
        return False
    try:
        radius = float(tokens[0])
        colors = list(map(integer, tokens[1:]))
        optimal = float(reference.split()[0])
    except (ValueError, IndexError, OverflowError):
        return False
    # The reference binary searches to within 1e-9. Allow that uncertainty
    # in the radius comparison as well as the 1e-6 allowed by the statement.
    if not math.isfinite(radius) or radius < 0 or abs(radius - optimal) > 1e-6 + 1.1e-9:
        return False
    if any(c not in (1, 2) for c in colors):
        return False
    points = [tuple(map(int, row.split())) for row in rows[1:]]
    threshold_squared = max(0, 2 * radius - 2e-6 - 1e-11) ** 2
    for i, (x, y) in enumerate(points):
        for j in range(i):
            if colors[i] == colors[j]:
                xj, yj = points[j]
                if (x - xj)**2 + (y - yj)**2 < threshold_squared:
                    return False
    return True


def tree(text):
    tokens = text.encode("ascii").split()
    require(tokens, "Expected the number of vertices.")
    n = integer(tokens[0])
    if n == 0:
        require(len(tokens) == 1, "An empty tree has no additional fields.")
        return b"0\n"
    require(1 <= n <= 100_000 and len(tokens) == 2 + 5 * n,
            "Expected N, a root, and N vertex descriptions with five fields each.")
    root = integer(tokens[1])
    require(1 <= root <= n, "Root index must be in [1, N].")
    rows = [[n], [root]]
    children = {}
    incoming = set()
    for i in range(2, len(tokens), 5):
        number, key = map(integer, tokens[i:i + 2])
        require(1 <= number <= n and number not in children, "Each vertex needs a distinct ID in [1, N].")
        require(tokens[i + 4] in (b"R", b"B"), "Vertex colors must be R or B.")
        children[number] = []
        row = [number, key]
        for token in tokens[i + 2:i + 4]:
            if token == b"null":
                row.append("null")
                continue
            child = integer(token)
            require(1 <= child <= n and child not in incoming and child != root,
                    "Each non-root child must have exactly one parent.")
            children[number].append(child)
            incoming.add(child)
            row.append(child)
        rows.append([*row, tokens[i + 4].decode()])
    visited = set()
    stack = [root]
    while stack:
        node = stack.pop()
        visited.add(node)
        stack.extend(children[node])
    require(len(visited) == n, "All vertices must belong to one rooted binary tree.")
    return encode_rows(rows)


def blocks(text):
    tokens = text.encode("ascii").split()
    require(len(tokens) >= 3, "Expected N, W and L.")
    n, w, length = map(integer, tokens[:3])
    require(1 <= n <= 10**5 and 1 <= w <= 10**4 and 1 <= length <= 10**4 and len(tokens) == 3 + 6 * n,
            "Check N, W, L and provide six coordinates per block.")
    boxes = [tuple(map(integer, tokens[i:i + 6])) for i in range(3, len(tokens), 6)]
    for x, y, z, xx, yy, zz in boxes:
        require(0 <= x < xx <= w and 0 <= y < yy <= length and 0 <= z < zz <= 10**9,
                "Each block must have ordered corners within the specified bounds.")
    endings = []
    active = set()
    for i in sorted(range(n), key=lambda index: boxes[index][2]):
        x, y, z, xx, yy, zz = boxes[i]
        while endings and endings[0][0] <= z:
            _, finished = heappop(endings)
            active.remove(finished)
        for j in active:
            a, b, _, aa, bb, _ = boxes[j]
            require(xx <= a or aa <= x or yy <= b or bb <= y,
                    "Block interiors must be disjoint.")
        heappush(endings, (zz, i))
        active.add(i)
    return encode_rows(([n, w, length], *boxes))


def roof_answer(data, reference, output):
    expected, tokens = reference.upper().split(), output.upper().split()
    if not tokens or not expected:
        return False
    if expected[0] == b"NO":
        return tokens == [b"NO"]
    if tokens[0] != b"YES" or len(tokens) < 3:
        return False
    try:
        size = integer(tokens[1])
        ids = set(map(integer, tokens[2:]))
        optimal = integer(expected[1])
    except (IndexError, ValueError):
        return False
    rows = data.splitlines()
    n, w, length = map(int, rows[0].split())
    if not (size == optimal == len(tokens) - 2 == len(ids)) or min(ids) < 1 or max(ids) > n:
        return False
    boxes = [tuple(map(int, rows[i].split())) for i in ids]
    return (max(b[2] for b in boxes) < min(b[5] for b in boxes)
            and sum((b[3] - b[0]) * (b[4] - b[1]) for b in boxes) == w * length)


def segments(text):
    rows = text_rows(text)
    require(rows and len(rows[0]) == 1, "The first line must contain the number of arrays.")
    t = integer(rows[0][0])
    require(1 <= t <= 10**4 and len(rows) == 1 + 2 * t, "Each of the t arrays needs two lines.")
    result = [[t]]
    total = 0
    for index in range(1, len(rows), 2):
        require(len(rows[index]) == 1, "Each array length needs its own line.")
        n = integer(rows[index][0])
        require(2 <= n <= 200_000 and len(rows[index + 1]) == n, "Check the array length and element count.")
        values = list(map(integer, rows[index + 1]))
        require(all(0 <= v < 2**18 for v in values), "Array values must be in [0, 2^18).")
        result.extend(([n], values))
        total += n
    require(total <= 200_000, "Combined array lengths exceed 200000.")
    return encode_rows(result)


def integer_answer(_data, reference, output):
    try:
        return list(map(integer, reference.split())) == list(map(integer, output.split()))
    except ValueError:
        return False


def yes_no_answer(_data, reference, output):
    expected = reference.split()
    return expected in ([b"YES"], [b"NO"]) and output.upper().split() == expected


PROFILES = {
    "49d9a501086fda5a58434cbcdf000dd63706af1fba155a0eba836d10417358b2": Profile("merge sort", sorting, integer_answer),
    "8b0c8ca6e10ded6961cfd2687ba9208fd0377e9c89f75c10bdad0027c71247d4": Profile("radio towers", towers, radio_answer),
    "5ac39081bc12fc3c40a35b4eb548f675302ce313f7e6140e65b707fd9ae8e771": Profile("red-black tree", tree, yes_no_answer),
    "acd20c3f333873fddae98913149528190e039a9bf8f4ebb2bd016bbeb5965010": Profile("construction blocks", blocks, roof_answer),
    "85ade94d5fcb9872c113e582de552ab625be59924e664f7725310556a6c3d54e": Profile("interesting segments", segments, integer_answer),
}


def statement_profile(statement):
    digest = sha256(statement.replace("\r\n", "\n").encode("utf-8")).hexdigest()
    return PROFILES.get(digest)
