"""Deterministic input families and independent checks for the public tasks."""

from collections import deque
from itertools import combinations, product
from math import gcd
from random import Random

from pilot_knapsack import brute_force, cases as knapsack_cases


def encode(rows) -> bytes:
    return ("\n".join(" ".join(map(str, row)) for row in rows) + "\n").encode("ascii")


def ambulance_answer(k1, floors, k2, entrance, floor):
    valid = []
    if floor <= floors:
        for per_floor in range(1, max(k1, k2) + 1):
            location = (k2 - 1) // per_floor
            if divmod(location, floors) == (entrance - 1, floor - 1):
                valid.append(divmod((k1 - 1) // per_floor, floors))
    if not valid:
        return b"-1 -1"
    entrances, levels = map(set, zip(*valid))
    return encode(((next(iter(entrances)) + 1 if len(entrances) == 1 else 0,
                    next(iter(levels)) + 1 if len(levels) == 1 else 0),))


def ambulance():
    examples = [(89, 20, 41, 1, 11), (11, 1, 1, 1, 1), (3, 2, 2, 2, 1)]
    boundaries = [(3, 1, 3, 1, 3), (302, 3, 301, 1, 1), (1, 2, 1, 1, 1)]
    for values in (*examples, *boundaries, *product(range(1, 4), repeat=5)):
        yield encode((values,)), ambulance_answer(*values)


def euclid():
    pairs = [
        (12, 14), (1, 1), (3, 6), (18, 48), (48, 18), (50_000, 50_001),
        (999_999_937, 999_999_929), (999_999_937, 999_999_937),
    ]
    for a, b in pairs:
        yield encode(((a,), (b,))), str(gcd(a, b)).encode("ascii")


def file_manager():
    examples = [
        (("a",), (1,)), (("a", "ab"), (2, 1, 1)),
        (tuple("abcdef"), (4, 3, 1, 6)),
        (("a", "ab", "b", "bb", "ba", "ac", "x", "abc"), (7, 1, 5, 2, 4, 4, 6)),
        (("aaapcc", "ca", "cb", "cc", "cd", "ce", "bkxacc", "cf", "cg", "ch", "ci", "cj"), (7,)),
    ]
    rng = Random(3)
    names = ["".join(chars) for width in (1, 2, 3) for chars in product("abcd", repeat=width)]
    for _ in range(45):
        n = rng.randint(4, 30)
        examples.append((rng.sample(names, n), tuple(rng.randint(1, n) for _ in range(8))))
    for files, targets in examples:
        yield encode(((len(files),), *((name,) for name in files), (len(targets),), targets)), None


def knapsack():
    for data, capacity, items in knapsack_cases():
        yield data, brute_force(capacity, items)


def cash_desks():
    schedules = [
        ((0, 0),), ((61, 60),), ((60, 61),), ((1380, 60),),
        ((60, 1380), (1320, 120), (1260, 180)),
        ((60, 1380), (1320, 120), (1260, 90)),
    ]
    intervals = tuple(product((0, 1, 59, 60, 61, 1439), repeat=2))
    for schedule in (*schedules, *((interval,) for interval in intervals), *product(intervals, repeat=2)):
        rows = [(len(schedule),)]
        available = set(range(24 * 60))
        for start, end in schedule:
            rows.append((*divmod(start, 60), *divmod(end, 60)))
            duration = (end - start) % 1440 or 1440
            available.intersection_update((start + delta) % 1440 for delta in range(duration))
        yield encode(rows), str(len(available)).encode("ascii")


def internet_answer(need, durations):
    dp = [0] * (need + 1)
    for seconds in range(1, need + 1):
        dp[seconds] = min(
            dp[max(0, seconds - duration)] + (1 << index)
            for index, duration in enumerate(durations)
        )
    return str(dp[-1]).encode("ascii")


def internet():
    rng = Random(6)
    profiles = [
        (11, (1, 1, 10)), (1, (1, 1, 1)), (5, (3, 7, 16)),
        (31, (1, 1, 10, 21)), (13, (3, 8, 15, 19)),
        (186, (186, 160, 62)), (297, (58, 125, 200, 85, 78, 126)),
    ]
    for _ in range(80):
        profiles.append((rng.randint(1, 200), tuple(rng.randint(1, 50) for _ in range(7))))
    for need, head in profiles:
        durations = head + (1,) * (31 - len(head))
        yield encode(((need,), durations)), internet_answer(need, durations)


def tournament_score(size, games, results):
    points = [0] * size
    for (a, b), score in zip(games, results, strict=True):
        points[a] += score
        points[b] += 2 - score
    return tuple(sorted(points, reverse=True))


def tournament():
    for n in range(1, 5):
        games = tuple(combinations(range(n), 2))
        scores = dict.fromkeys(
            tournament_score(n, games, results) for results in product(range(3), repeat=len(games))
        )
        for points in scores:
            yield encode(((n,), points)), None

    for group_size in (3, 4, 5):
        n = 2 * group_size
        games = tuple(combinations(range(n), 2))
        results = (2 if a < group_size <= b and b != a + group_size else 1 for a, b in games)
        yield encode(((n,), tournament_score(n, games, results))), None

    rng = Random(7)
    for n in (5, 9, 30, 100):
        games = tuple(combinations(range(n), 2))
        for outcome in (0, 1, 2):
            results = rng.choices((0, 1, 2), weights=[5 if score == outcome else 1 for score in range(3)],
                                  k=len(games))
            yield encode(((n,), tournament_score(n, games, results))), None


def edge_distances(adjacency, start):
    dist = [-1] * len(adjacency)
    dist[start] = 0
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for neighbor in adjacency[node]:
            if dist[neighbor] == -1:
                dist[neighbor] = dist[node] + 1
                queue.append(neighbor)
    return dist


def graph_case(n, edges, start, end):
    adjacency = [[] for _ in range(n + 1)]
    for a, b in edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    dist_s = edge_distances(adjacency, start)
    dist_t = edge_distances(adjacency, end)
    target = dist_s[end] - 1
    redundant = sum(dist_s[a] + dist_t[b] != target and dist_s[b] + dist_t[a] != target for a, b in edges)
    return encode(((n, len(edges)), *edges, (start, end))), str(redundant).encode("ascii")


def graph():
    yield graph_case(2, [(1, 2), (2, 1)], 1, 2)
    yield graph_case(4, [(1, 2), (1, 3), (2, 3), (2, 4), (3, 4)], 1, 4)
    yield graph_case(5, [(1, 2), (2, 3), (3, 4), (3, 5), (4, 5), (4, 5)], 2, 1)
    yield graph_case(5, [(1, 2), (2, 3), (2, 4), (3, 5), (4, 5)], 1, 5)

    rng = Random(8)
    for _ in range(40):
        n = rng.randint(3, 15)
        edges = [(node, rng.randint(1, node - 1)) for node in range(2, n + 1)]
        edges.extend(tuple(rng.sample(range(1, n + 1), 2)) for _ in range(rng.randint(0, 2 * n)))
        rng.shuffle(edges)
        yield graph_case(n, edges, *rng.sample(range(1, n + 1), 2))
    yield graph_case(3, [(1, 2)] * 10_050 + [(2, 3)], 1, 3)


def fibonacci():
    a, b = 1, 1
    for _ in range(10_200):
        a, b = b, a + b

    ordinary = [
        ((1, 2, 3, 4, 5, 6, 7, 8), (1, 1, 1, 0, 1, 0, 0, 1)),
        ((0, -1, -2), (0, 0, 0)),
        ((a, a - 1, a + 1), (1, 0, 0)),
    ]
    for numbers, flags in ordinary:
        data = encode(((len(numbers),), *((number,) for number in numbers)))
        yield data, b"\n".join(b"Yes" if flag else b"No" for flag in flags)
    # Construct this decimal as text, beyond Python's default conversion cap.
    yield b"1\n-" + b"9" * 4_401 + b"\n", b"No"


def polygon_answer(vertices, x, y):
    winding = 0
    for (ax, ay), (bx, by) in zip(vertices, vertices[1:] + vertices[:1]):
        side = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        if side == 0 and min(ax, bx) <= x <= max(ax, bx) and min(ay, by) <= y <= max(ay, by):
            return b"YES"
        if ay <= y < by and side > 0:
            winding += 1
        if by <= y < ay and side < 0:
            winding -= 1
    return b"YES" if winding else b"NO"


def polygon():
    shapes = (
        ((0, 0), (4, 2), (2, 5)),
        ((0, 0), (6, 0), (6, 3), (3, 3), (3, 6), (0, 6)),
        ((0, 0), (6, 0), (6, 6), (4, 6), (4, 2), (2, 2), (2, 6), (0, 6)),
        ((-8, -2), (-2, -8), (7, -3), (5, 6), (-4, 8)),
    )
    for vertices in shapes:
        points = (*vertices, (-1, 1), (1, 1), (3, 1), (4, 4), (1, 5), (3, 5), (6, 1))
        for order in (vertices, vertices[::-1]):
            for x, y in points:
                yield encode(((len(order), x, y), *order)), polygon_answer(order, x, y)
