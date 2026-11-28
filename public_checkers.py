"""Check tasks that accept multiple distinct correct outputs."""


def tournament(data: bytes, _reference: bytes, candidate: bytes) -> bool:
    n, *scores = map(int, data.split())
    try:
        points = list(map(int, candidate.split()))
    except ValueError:
        return False
    if len(points) != n * n or any(value not in (0, 1, 2) for value in points):
        return False
    for row in range(n):
        if points[row * n + row] or sum(points[row * n:(row + 1) * n]) != scores[row]:
            return False
        if any(points[row * n + col] + points[col * n + row] != 2 for col in range(row)):
            return False
    return True


def file_manager(data: bytes, reference: bytes, candidate: bytes) -> bool:
    tokens = data.split()
    n = int(tokens[0])
    files = tokens[1:n + 1]
    targets = [int(value) - 1 for value in tokens[n + 2:]]
    optimal = route_costs(reference, files, targets)
    return optimal is not None and route_costs(candidate, files, targets) == optimal


def route_costs(output: bytes, files: list[bytes], targets: list[int]) -> list[int] | None:
    tokens = output.split()
    costs = []
    index, current = 0, 0
    for target in targets:
        try:
            cost = int(tokens[index])
        except (IndexError, ValueError):
            return None
        index += 1
        stop = index + cost
        if cost < 0 or stop > len(tokens):
            return None
        costs.append(cost)
        while index < stop:
            key = tokens[index]
            index += 1
            if key == b"down":
                current = (current + 1) % len(files)
            elif key == b"up":
                current = (current - 1) % len(files)
            elif key == b"Alt":
                start = index
                while index < stop and len(tokens[index]) == 1 and b"a" <= tokens[index] <= b"z":
                    index += 1
                if start == index:
                    return None
                prefix = b"".join(tokens[start:index])
                for shift in range(len(files)):
                    next_file = (current + shift) % len(files)
                    if files[next_file].startswith(prefix):
                        current = next_file
                        break
            else:
                return None
        if current != target:
            return None
    return costs if index == len(tokens) else None
