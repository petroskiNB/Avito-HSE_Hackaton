"""Bounded input families. The model supplies the parameters and the hypothesis."""

from itertools import chain, cycle, islice
from math import prod
from random import Random
import re

from contest_profiles import encode_rows


MAX_VARIATIONS = 64
MAX_EXPERIMENT_BYTES = 2_500_000
TEMPLATE_SCHEMA = (
    '{"kind":"template","count":16,"seed":0,"mode":"grid","stdin":"...{{x}}...{{y}}...",'
    '"variables":{"x":[0,1,2],"y":[7,8]}}. Build the full stdin yourself with named integer placeholders '
    'and matching domains of integers or short strings. Grid enumerates distinct combinations in the listed order. '
    'Random samples combinations without replacement using seed.'
)
REPEAT_SCHEMA = (
    '{"kind":"repeat_template","count":2,"sizes":[5,6],"prefix":"{{n}}\\n","row":"{{v}}",'
    '"separator":"space","suffix":"\\n","start":1,"step":1}. Build stdin as prefix + repeated rows + suffix. '
    '{{n}} is the requested number of rows, {{i}} is a 1-based row index, {{v}} is start + step * (i - 1). '
    'Optional "values":[1,2] makes {{v}} cycle through the list instead. '
    'Use sizes 0..200000, separator space or newline. The input must fit within 2500000 bytes.'
)
SCHEMAS = {
    "radio towers": (
        '{"kind":"points","count":16,"seed":0,"sizes":[3,20,120],"spread":1000,"shape":"grid"}. '
        'Shapes: grid, line, random. Sizes 3..1200, spread 1..10000. Optional "shuffle":true.',
        '{"kind":"point_mutations","count":16,"seed":0,"points":[[0,0],[0,1],[1,0]],"jitter":2}. '
        'Mutate model-supplied points independently by up to jitter on both axes, then shuffle.',
        '{"kind":"point_symmetries","count":16,"seed":0,"points":[[0,0],[0,1],[1,0]]}. '
        'Keep every pairwise distance while changing reflection, rotation, translation and input order.',
        '{"kind":"point_scales","count":3,"points":[[-1,-1],[0,0],[1,1]],"scales":[1,5000,10000]}. '
        'Multiply all distances by the listed integer factors and center the coordinates within bounds.',
    ),
    "red-black tree": (
        '{"kind":"trees","count":16,"seed":0,"sizes":[3,15,100],"shape":"complete",'
        '"keys":"ordered","colors":"alternating","shuffle":true}. Shapes: complete, left, right, random. '
        'Keys: ordered, reverse, equal, random. Colors: alternating, black, random. Sizes 1..20000.',
        '{"kind":"rb_mutations","count":12,"seed":0,"heights":[3,5],"mutations":'
        '["none","root_color","duplicate_key","ancestor_order","black_height","red_red"]}. '
        'Build a correct red-black tree with height 1..14, then violate exactly one named invariant '
        'or emit an unchanged control. Heights must allow every requested mutation. '
        'Optional "shuffle":true changes vertex IDs and row order.',
    ),
    "construction blocks": (
        '{"kind":"layers","count":16,"seed":0,"sizes":[2,8,32],"width":100,"length":100,'
        '"layers":3,"offset":2,"holes":0}. Tile each layer with vertical strips. Each strip starts at '
        'a random altitude in 0..offset relative to its layer, and independently omit up to holes strips per layer. '
        'Sizes 1..200, width >= max(size), width/length 1..10000, layers 1..8, offset 0..100, holes 0..10.',
        '{"kind":"grid_layers","count":16,"seed":0,"width":12,"length":12,"x_parts":[1,2,3],'
        '"y_parts":[1,2,3],"layers":3,"thickness":2,"gap":0,"jitter":0,"holes":1}. '
        'Build independent rectangular partitions in each layer, omitting up to holes tiles per layer. '
        'Use gap=0 and jitter=0 for coincident end/start heights, or jitter to vary events within each layer. '
        'x_parts/y_parts 1..16, layers 1..8, at most 320 tiles across all layers.',
        '{"kind":"stacked_blocks","count":2,"sizes":[50000,100000],"order":"descending"}. '
        'Stack 1..100000 unit blocks at consecutive heights. Orders: ascending, descending, shuffle.',
    ),
    "interesting segments": (
        '{"kind":"arrays","count":16,"seed":0,"sizes":[4,20,200],"alphabet":[0,1,3,7],'
        '"mode":"random","cases":4}. Modes: random, repeat, runs, sorted, reverse. '
        'Use alphabet of 1..128 integers in 0..262143, or omit alphabet and use "bits":1..18 '
        'to sample the full bit width. Sizes 2..200000, cases 1..64, combined length <=200000.',
        '{"kind":"exhaustive_arrays","count":16,"lengths":[2,3,4],"alphabet":[0,1,3,7],'
        '"batch_size":128,"offset":0}. Enumerate arrays in lexicographic order within each listed length. '
        'Lengths 2..12, alphabet 1..8 values, batch_size 1..1024. To continue a sweep set offset '
        'to the number of cases already tried. The search length is count batches or the end of the space.',
        '{"kind":"segment_stress","count":2,"sizes":[7501,7502],"mode":"distant_witness"}. '
        'distant_witness needs the whole array for the optimum. decreasing_pivots tests unbalanced '
        'maximum splits with optional "pivots":510 and "padding":"varied" or "zero". '
        'sparse_maximum tests masked XOR searches with many relevant prefixes and few selected bits. '
        'Sizes 6..200000. For decreasing_pivots allow one separator per pair and at least one padding value.',
    ),
}


def experiment_options(profile, *, template=False):
    options = SCHEMAS.get(profile, ())
    return (*options, TEMPLATE_SCHEMA, REPEAT_SCHEMA) if template else options


def number(spec, key, low, high, default=None):
    value = spec.get(key, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{key} must be an integer in [{low}, {high}].")
    return value


def numbers(values, name, count, low, high):
    if (not isinstance(values, list) or not 1 <= len(values) <= count
            or any(type(value) is not int or not low <= value <= high for value in values)):
        raise ValueError(f"{name} must have 1..{count} integers in [{low}, {high}].")
    return values


def option(spec, key, choices, default):
    value = spec.get(key, default)
    if value not in choices:
        raise ValueError(f"{key} must be one of {', '.join(choices)}.")
    return value


def flag(spec, key, default):
    value = spec.get(key, default)
    if type(value) is not bool:
        raise ValueError(f"{key} must be true or false.")
    return value


def points_factory(spec):
    if spec["kind"] in {"point_mutations", "point_symmetries", "point_scales"}:
        base = spec.get("points")
        if not isinstance(base, list) or not 3 <= len(base) <= 1200:
            raise ValueError("points must contain 3..1200 coordinate pairs.")
        for pair in base:
            if len(numbers(pair, "point", 2, -10000, 10000)) != 2:
                raise ValueError("Each point must have exactly two coordinates.")
        if len({tuple(pair) for pair in base}) != len(base):
            raise ValueError("The base points must be distinct.")
        if spec["kind"] == "point_scales":
            scales = numbers(spec.get("scales"), "scales", 32, 1, 20000)
            xs, ys = zip(*base, strict=True)
            spans = max(xs) - min(xs), max(ys) - min(ys)
            if max(spans) * max(scales) > 20000:
                raise ValueError("The scaled points must fit within [-10000, 10000] on both axes.")

            def make_scale(i, _rng):
                factor = scales[i % len(scales)]
                dx, dy = (-(span * factor // 2) for span in spans)
                points = [((x - min_x) * factor + dx, (y - min_y) * factor + dy) for x, y in base]
                return encode_rows(([len(points)], *points))

            min_x, min_y = min(xs), min(ys)
            return make_scale
        if spec["kind"] == "point_symmetries":
            def make_symmetry(_i, rng):
                swap = rng.choice((True, False))
                sign_x, sign_y = rng.choices((-1, 1), k=2)
                if swap:
                    rotated = [(sign_x * y, sign_y * x) for x, y in base]
                else:
                    rotated = [(sign_x * x, sign_y * y) for x, y in base]
                xs, ys = zip(*rotated, strict=True)
                dx = rng.randint(-10000 - min(xs), 10000 - max(xs))
                dy = rng.randint(-10000 - min(ys), 10000 - max(ys))
                points = [(x + dx, y + dy) for x, y in rotated]
                rng.shuffle(points)
                return encode_rows(([len(points)], *points))
            return make_symmetry
        jitter = number(spec, "jitter", 0, 2000, 1)

        def make(_i, rng):
            points = [(max(-10000, min(10000, x + rng.randint(-jitter, jitter))),
                       max(-10000, min(10000, y + rng.randint(-jitter, jitter)))) for x, y in base]
            # Leave collisions to the input validator so the agent sees which trial was rejected.
            rng.shuffle(points)
            return encode_rows(([len(points)], *points))
        return make

    sizes = numbers(spec.get("sizes"), "sizes", 32, 3, 1200)
    spread = number(spec, "spread", 1, 10000, 100)
    shape = option(spec, "shape", ("grid", "line", "random"), "random")
    shuffle = flag(spec, "shuffle", True)
    width = 2 * spread + 1
    if max(sizes) > (width if shape == "line" else width**2):
        raise ValueError("Too many points for the requested spread.")

    def make(i, rng):
        n = sizes[i % len(sizes)]
        if shape == "line":
            points = [(x, 0) for x in sorted(rng.sample(range(-spread, spread + 1), n))]
        elif shape == "grid":
            side = 1
            while side * side < n:
                side += 1
            step = max(1, (2 * spread) // (side - 1))
            points = [(-spread + j % side * step, -spread + j // side * step) for j in range(n)]
        else:
            points = [(j % width - spread, j // width - spread)
                      for j in rng.sample(range(width**2), n)]
        if shuffle:
            rng.shuffle(points)
        return encode_rows(([n], *points))
    return make


def trees_factory(spec):
    sizes = numbers(spec.get("sizes"), "sizes", 32, 1, 20_000)
    shape = option(spec, "shape", ("complete", "left", "right", "random"), "complete")
    keys = option(spec, "keys", ("ordered", "reverse", "equal", "random"), "ordered")
    colors = option(spec, "colors", ("alternating", "black", "random"), "alternating")
    shuffle = flag(spec, "shuffle", True)

    def make(i, rng):
        n = sizes[i % len(sizes)]
        children = [[0, 0] for _ in range(n + 1)]
        depth = [0] * (n + 1)
        vacant = [(1, 0), (1, 1)]
        for child in range(2, n + 1):
            if shape == "random":
                slot = rng.randrange(len(vacant))
                parent, side = vacant[slot]
                vacant[slot] = vacant[-1]
                vacant.pop()
                vacant.extend(((child, 0), (child, 1)))
            elif shape == "complete":
                parent, side = divmod(child, 2)
            else:
                parent, side = child - 1, int(shape == "right")
            children[parent][side] = child
            depth[child] = depth[parent] + 1
        values = [0] * (n + 1)
        stack, node, rank = [], 1, 0
        while stack or node:
            while node:
                stack.append(node)
                node = children[node][0]
            node = stack.pop()
            rank += 1
            values[node] = {"ordered": rank, "reverse": -rank, "equal": 0}.get(keys, 0)
            if keys == "random":
                values[node] = rng.randint(-n, n)
            node = children[node][1]
        ids = list(range(1, n + 1))
        if shuffle:
            rng.shuffle(ids)
        rows = [(node, values[node], *(child or "null" for child in children[node]),
                 rng.choice("BR") if colors == "random" else
                 ("R" if colors == "alternating" and depth[node] % 2 else "B")) for node in ids]
        return encode_rows(([n, 1], *rows))
    return make


def layers_factory(spec):
    sizes = numbers(spec.get("sizes"), "sizes", 32, 1, 200)
    width = number(spec, "width", max(sizes), 10000, max(sizes))
    length = number(spec, "length", 1, 10000, 10)
    layers = number(spec, "layers", 1, 8, 2)
    offset = number(spec, "offset", 0, 100, 1)
    holes = number(spec, "holes", 0, 10, 0)

    def make(i, rng):
        n = sizes[i % len(sizes)]
        boxes = []
        for layer in range(layers):
            edges = [0, *sorted(rng.sample(range(1, width), n - 1)), width]
            gaps = set(rng.sample(range(n), rng.randint(0, min(holes, n - 1))))
            for j in range(n):
                if j not in gaps:
                    height = layer * (2 * offset + 2) + rng.randint(0, offset)
                    boxes.append((edges[j], 0, height, edges[j + 1], length, height + offset + 1))
        rng.shuffle(boxes)
        return encode_rows(([len(boxes), width, length], *boxes))
    return make


def grid_layers_factory(spec):
    x_parts = numbers(spec.get("x_parts"), "x_parts", 16, 1, 16)
    y_parts = numbers(spec.get("y_parts"), "y_parts", 16, 1, 16)
    width = number(spec, "width", max(x_parts), 10_000, max(x_parts))
    length = number(spec, "length", max(y_parts), 10_000, max(y_parts))
    layers = number(spec, "layers", 1, 8, 2)
    thickness = number(spec, "thickness", 1, 10_000, 1)
    gap = number(spec, "gap", 0, 1000, 0)
    jitter = number(spec, "jitter", 0, 1000, 0)
    holes = number(spec, "holes", 0, 10, 0)
    if max(x_parts) * max(y_parts) * layers > 320:
        raise ValueError("A grid_layers input may contain at most 320 tiles.")

    def make(i, rng):
        nx = x_parts[i % len(x_parts)]
        ny = y_parts[(i // len(x_parts)) % len(y_parts)]
        boxes = []
        for layer in range(layers):
            xs = [0, *sorted(rng.sample(range(1, width), nx - 1)), width]
            ys = [0, *sorted(rng.sample(range(1, length), ny - 1)), length]
            missing = set(rng.sample(range(nx * ny), rng.randint(0, min(holes, nx * ny - 1))))
            for cell in range(nx * ny):
                if cell in missing:
                    continue
                x, y = divmod(cell, ny)
                z = layer * (thickness + jitter + gap) + rng.randint(0, jitter)
                boxes.append((xs[x], ys[y], z, xs[x + 1], ys[y + 1], z + thickness))
        rng.shuffle(boxes)
        return encode_rows(([len(boxes), width, length], *boxes))
    return make


def stacked_blocks_factory(spec):
    sizes = numbers(spec.get("sizes"), "sizes", 32, 1, 100_000)
    order = option(spec, "order", ("ascending", "descending", "shuffle"), "descending")

    def make(i, rng):
        n = sizes[i % len(sizes)]
        heights = list(range(n))
        if order == "descending":
            heights.reverse()
        elif order == "shuffle":
            rng.shuffle(heights)
        boxes = ((0, 0, z, 1, 1, z + 1) for z in heights)
        return encode_rows(chain(([n, 1, 1],), boxes))

    return make


RB_MUTATION_HEIGHTS = {
    "none": 1, "root_color": 1, "duplicate_key": 2,
    "ancestor_order": 3, "black_height": 2, "red_red": 3,
}


def rb_mutations_factory(spec):
    heights = numbers(spec.get("heights"), "heights", 14, 1, 14)
    mutations = spec.get("mutations")
    if (not isinstance(mutations, list) or not 1 <= len(mutations) <= len(RB_MUTATION_HEIGHTS)
            or any(not isinstance(m, str) or m not in RB_MUTATION_HEIGHTS for m in mutations)):
        raise ValueError("mutations must be a nonempty list selected from " + ", ".join(RB_MUTATION_HEIGHTS))
    if min(heights) < max(RB_MUTATION_HEIGHTS[m] for m in mutations):
        raise ValueError("Every height must be large enough for every requested mutation.")
    shuffle = flag(spec, "shuffle", True)
    combinations = [(height, mutation) for height in heights for mutation in mutations]

    def make(i, rng):
        height, mutation = combinations[i % len(combinations)]
        n = (1 << height) - 1
        # In-order rank of each heap-indexed node, with gaps to mutate a key
        # without ever changing the shape. All original keys are even.
        keys = [0] * (n + 1)
        for node in range(1, n + 1):
            depth = node.bit_length() - 1
            position = node - (1 << depth)
            keys[node] = (2 * position + 1) << (height - depth)
        red = set()
        if mutation == "root_color":
            red.add(1)
        elif mutation == "duplicate_key":
            node = rng.randint(2, n)
            keys[node] = keys[node // 2]
        elif mutation == "ancestor_order":
            node = 2
            while 2 * node + 1 <= n:
                node = 2 * node + 1
            keys[node] = keys[1] + 1
        elif mutation == "black_height":
            red.add(rng.randint(1 << (height - 1), n))
        elif mutation == "red_red":
            # Every root-to-leaf path still has the same black count.
            red.update(range(2, 8))

        ids = list(range(1, n + 1))
        order = ids.copy()
        if shuffle:
            rng.shuffle(ids)
            rng.shuffle(order)
        ids.insert(0, 0)
        rows = [(ids[node], keys[node], ids[2 * node] if 2 * node <= n else "null",
                 ids[2 * node + 1] if 2 * node + 1 <= n else "null",
                 "R" if node in red else "B") for node in order]
        return encode_rows(([n, ids[1]], *rows))
    return make


def arrays_factory(spec):
    sizes = numbers(spec.get("sizes"), "sizes", 32, 2, 200_000)
    cases = number(spec, "cases", 1, 64, 1)
    if max(sizes) * cases > 200_000:
        raise ValueError("Combined array length exceeds 200000.")
    alphabet = spec.get("alphabet")
    values = (numbers(alphabet, "alphabet", 128, 0, 262143) if alphabet is not None
              else range(1 << number(spec, "bits", 1, 18, 18)))
    mode = option(spec, "mode", ("random", "repeat", "runs", "sorted", "reverse"), "random")

    def make(i, rng):
        n = sizes[i % len(sizes)]
        rows = [[cases]]
        for _ in range(cases):
            if mode == "repeat":
                array = islice(cycle(rng.sample(values, min(len(values), 32, n))), n)
            elif mode == "runs":
                run_width = rng.randint(1, max(1, n // 2))
                runs = rng.choices(values, k=(n + run_width - 1) // run_width)
                array = (runs[j // run_width] for j in range(n))
            else:
                array = rng.choices(values, k=n)
                if mode != "random":
                    array.sort(reverse=mode == "reverse")
            rows.extend(([n], array))
        return encode_rows(rows)
    return make


def decreasing_pivot_array(n, pivots, padding, rng):
    common = (1 << 9) - 1
    payload_bits = 9
    groups = (pivots + 1) // 2
    array = []
    for group in range(groups):
        # Two adjacent pivots can reuse a complementary pair of prefix states.
        # Every interval joining those states has length one.
        rank = pivots - 1 - 2 * group
        array.append((common << payload_bits) | rank)
        prefix = group ^ common
        if rank > 0:
            array.append((common << payload_bits) | (rank - 1))
            prefix = group
        array.append((prefix ^ (group + 1)) << payload_bits)
    if padding == "zero":
        array.extend([0] * (n - len(array)))
    else:
        prefix = groups
        for _ in range(n - len(array)):
            next_prefix = rng.randrange(groups, 256)
            array.append(((prefix ^ next_prefix) << payload_bits) | rng.randrange(1 << payload_bits))
            prefix = next_prefix
    return array


def segment_stress_factory(spec):
    sizes = numbers(spec.get("sizes"), "sizes", 32, 6, 200_000)
    mode = option(spec, "mode", ("distant_witness", "decreasing_pivots", "sparse_maximum"), "distant_witness")
    if mode == "decreasing_pivots":
        pivots = number(spec, "pivots", 1, 510, 510)
        padding = option(spec, "padding", ("zero", "varied"), "varied")
        min_size = pivots + (pivots + 1) // 2 + 1
        if min(sizes) < min_size:
            raise ValueError(f"Each size must be at least {min_size} for {pivots} pivots.")

    def make(i, rng):
        n = sizes[i % len(sizes)]
        if mode == "distant_witness":
            array = [3, 1, *([0] * (n - 3)), 1]
        elif mode == "decreasing_pivots":
            array = decreasing_pivot_array(n, pivots, padding, rng)
        else:
            left = n // 2 - 2
            right = n - left - 3
            # Only the central maximum has bit 17. Its neighbors force every
            # eligible interval to lose at least one of its two low bits.
            array = [rng.randrange(1 << 15) << 2 for _ in range(left)]
            array.extend((3, (1 << 17) | 3, 1))
            array.extend(rng.randrange(1 << 15) << 2 for _ in range(right))
        return encode_rows(([1], [n], array))

    return make


FACTORIES = {
    ("radio towers", "points"): points_factory,
    ("radio towers", "point_mutations"): points_factory,
    ("radio towers", "point_symmetries"): points_factory,
    ("radio towers", "point_scales"): points_factory,
    ("red-black tree", "trees"): trees_factory,
    ("red-black tree", "rb_mutations"): rb_mutations_factory,
    ("construction blocks", "layers"): layers_factory,
    ("construction blocks", "grid_layers"): grid_layers_factory,
    ("construction blocks", "stacked_blocks"): stacked_blocks_factory,
    ("interesting segments", "arrays"): arrays_factory,
    ("interesting segments", "segment_stress"): segment_stress_factory,
}


def exhaustive_arrays(spec, count):
    lengths = tuple(dict.fromkeys(numbers(spec.get("lengths"), "lengths", 11, 2, 12)))
    alphabet = sorted(set(numbers(spec.get("alphabet"), "alphabet", 8, 0, 262143)))
    batch_size = number(spec, "batch_size", 1, 1024, 128)
    radix = len(alphabet)
    domain_sizes = [radix ** length for length in lengths]
    total = sum(domain_sizes)
    offset = number(spec, "offset", 0, total - 1, 0)
    count = min(count, (total - offset + batch_size - 1) // batch_size)

    def ordered_arrays():
        first = offset
        for length, domain in zip(lengths, domain_sizes, strict=True):
            if first >= domain:
                first -= domain
                continue
            for index in range(first, domain):
                values = [0] * length
                for place in range(length - 1, -1, -1):
                    index, digit = divmod(index, radix)
                    values[place] = alphabet[digit]
                yield values
            first = 0

    def generate():
        arrays = ordered_arrays()
        for variation in range(1, count + 1):
            batch = list(islice(arrays, batch_size))
            rows = [[len(batch)]]
            for values in batch:
                rows.extend(([len(values)], values))
            yield variation, encode_rows(rows).decode("ascii")

    return count, generate()


def split_experiment_input(profile, spec, stdin):
    """Extract single-case inputs from a canonical multi-case array input."""
    if profile != "interesting segments" or spec.get("kind") not in {"arrays", "exhaustive_arrays"}:
        return ()
    rows = stdin.splitlines()
    if len(rows) < 5 or not rows[0].isdigit():
        return ()
    count = int(rows[0])
    if count < 2 or len(rows) != 2 * count + 1:
        return ()
    return tuple(f"1\n{rows[i]}\n{rows[i + 1]}\n" for i in range(1, len(rows), 2))


PLACEHOLDER = re.compile(r"\{\{([a-z][a-z0-9_]{0,15})\}\}")


def template_factory(spec, count, seed):
    template, variables = spec.get("stdin"), spec.get("variables")
    if not isinstance(template, str) or len(template) > 16_000:
        raise ValueError("Template stdin must be a string with at most 16000 characters.")
    names = list(dict.fromkeys(PLACEHOLDER.findall(template)))
    if not isinstance(variables, dict) or not 1 <= len(names) <= 8 or set(names) != set(variables):
        raise ValueError("Template variables must exactly match the 1..8 named placeholders.")
    domains = [literal_domain(variables[name], name) for name in names]
    combinations = prod(map(len, domains))
    count = min(count, combinations)
    mode = option(spec, "mode", ("grid", "random"), "grid")
    indices = range(count) if mode == "grid" else Random(seed).sample(range(combinations), count)

    def generate():
        for variation, index in enumerate(indices, 1):
            selected = {}
            for name, values in reversed(list(zip(names, domains, strict=True))):
                index, digit = divmod(index, len(values))
                selected[name] = values[digit]
            yield variation, PLACEHOLDER.sub(lambda match: selected[match[1]], template)

    return count, generate()


def literal_domain(values, name):
    if not isinstance(values, list) or not 1 <= len(values) <= 32:
        raise ValueError(f"{name} must have 1..32 integer or string values.")
    for value in values:
        if type(value) is int and -(10**12) <= value <= 10**12:
            continue
        if isinstance(value, str) and len(value) <= 128 and not any(c in value for c in "\r\n\0"):
            continue
        raise ValueError(f"{name} contains an invalid integer or string value.")
    return tuple(dict.fromkeys(map(str, values)))


def repeat_template(spec, count, sizes):
    prefix, row, suffix = spec.get("prefix", "{{n}}\n"), spec.get("row"), spec.get("suffix", "")
    for name, text, maximum in (("prefix", prefix, 4096), ("row", row, 160), ("suffix", suffix, 4096)):
        if not isinstance(text, str) or len(text) > maximum:
            raise ValueError(f"{name} must be a string of at most {maximum} characters.")
        if set(PLACEHOLDER.findall(text)) - ({"n", "i", "v"} if name == "row" else {"n"}):
            raise ValueError(f"{name} contains an unsupported placeholder.")
    separator = " " if option(spec, "separator", ("space", "newline"), "newline") == "space" else "\n"
    start = number(spec, "start", -(10**12), 10**12, 0)
    step = number(spec, "step", -(10**12), 10**12, 1)
    values = numbers(spec["values"], "values", 128, -(10**12), 10**12) if "values" in spec else None

    def replace(text, mapping):
        return PLACEHOLDER.sub(lambda match: mapping[match[1]], text)

    for n in sizes:
        maximum_value = max(values, key=lambda v: len(str(v))) if values else max(
            (start, start + step * max(0, n - 1)), key=lambda v: len(str(v)))
        biggest_row = replace(row, {"n": str(n), "i": str(n), "v": str(maximum_value)})
        edge_bytes = len(replace(prefix + suffix, {"n": str(n)}).encode("utf-8", errors="replace"))
        row_bytes = len(biggest_row.encode("utf-8", errors="replace"))
        if edge_bytes + n * row_bytes + max(0, n - 1) > MAX_EXPERIMENT_BYTES:
            raise ValueError("A repeated template input exceeds 1000000 bytes.")

    def generate():
        for variation, n in enumerate(sizes[:count], 1):
            rows = (
                replace(row, {"n": str(n), "i": str(index + 1),
                              "v": str(values[index % len(values)] if values else start + step * index)})
                for index in range(n)
            )
            edges = {"n": str(n)}
            yield variation, replace(prefix, edges) + separator.join(rows) + replace(suffix, edges)

    return min(count, len(sizes)), generate()


SIZED_KINDS = {"points", "trees", "layers", "stacked_blocks", "arrays", "segment_stress", "repeat_template"}


def check_size_boundary(spec, count, sizes):
    if "size_boundary" in spec:
        boundary = number(spec, "size_boundary", 0, 200_000)
        if not {boundary, boundary + 1}.issubset(sizes[:count]):
            raise ValueError("A size-boundary experiment must include size_boundary and size_boundary + 1 "
                             "in the attempted sizes.")


def expand_experiment(profile, spec, *, template=False):
    if not isinstance(spec, dict) or not isinstance(spec.get("kind"), str):
        raise ValueError("Experiment must be an object with a string kind.")
    count = number(spec, "count", 1, MAX_VARIATIONS, 16)
    seed = number(spec, "seed", 0, 2**32 - 1, 0)
    if "size_boundary" in spec and spec["kind"] not in SIZED_KINDS:
        raise ValueError("A size boundary requires a family with a sizes parameter.")
    if spec["kind"] == "exhaustive_arrays" and profile == "interesting segments":
        return exhaustive_arrays(spec, count)
    if spec["kind"] == "template" and template:
        return template_factory(spec, count, seed)
    if spec["kind"] == "repeat_template" and template:
        sizes = numbers(spec.get("sizes"), "sizes", 32, 0, 200_000)
        check_size_boundary(spec, count, sizes)
        return repeat_template(spec, count, sizes)
    factory = FACTORIES.get((profile, spec["kind"]))
    if factory is None:
        raise ValueError("That experiment kind is unavailable for this task.")
    make = factory(spec)
    if spec["kind"] in SIZED_KINDS:
        check_size_boundary(spec, count, spec["sizes"])

    def generate():
        rng = Random(seed)
        for i in range(count):
            yield i + 1, make(i, rng).decode("ascii")

    return count, generate()
