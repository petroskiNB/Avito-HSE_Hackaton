"""Bounded, deterministic input templates for reviewed statement profiles."""

from itertools import cycle, islice


MAX_RECIPE_BYTES = 1_000_000
ARRAY_PROFILES = {
    "merge sort": (0, 100_000, -(10**9), 10**9),
    "interesting segments": (2, 100_000, 0, 2**18 - 1),
}


def recipe_options(profile):
    if profile in ARRAY_PROFILES:
        minimum, maximum, low, high = ARRAY_PROFILES[profile]
        return (f'{{"kind":"array","n":{maximum},"pattern":[0,1]}} repeats pattern to length n. '
                f'n must be in [{minimum}, {maximum}], pattern length in [1, 256], '
                f'values in [{low}, {high}]. For interesting segments this creates one case.',)
    if profile == "red-black tree":
        return ('{"kind":"chain","n":10000,"side":"left","colors":"BR"} creates a rooted chain '
                'with valid BST order, root 1 and a repeating color string. n is 1..20000, '
                'side is left or right, colors contains 1..16 characters B or R.',)
    return ()


def expand_recipe(profile, recipe):
    if not isinstance(recipe, dict):
        raise ValueError("Recipe must be a JSON object.")
    n = recipe.get("n")
    if recipe.get("kind") == "array" and profile in ARRAY_PROFILES:
        minimum, maximum, low, high = ARRAY_PROFILES[profile]
        pattern = recipe.get("pattern")
        if (type(n) is not int or not minimum <= n <= maximum or not isinstance(pattern, list)
                or not 1 <= len(pattern) <= 256
                or any(type(v) is not int or not low <= v <= high for v in pattern)):
            raise ValueError("Array recipe parameters are outside the permitted ranges.")
        prefix = "1\n" if profile == "interesting segments" else ""
        return f"{prefix}{n}\n" + " ".join(islice(cycle(map(str, pattern)), n)) + "\n"
    if recipe.get("kind") == "chain" and profile == "red-black tree":
        side, colors = recipe.get("side"), recipe.get("colors")
        if (type(n) is not int or not 1 <= n <= 20_000 or side not in ("left", "right")
                or not isinstance(colors, str) or not 1 <= len(colors) <= 16 or set(colors) - {"B", "R"}):
            raise ValueError("Chain recipe parameters are outside the permitted ranges.")
        rows = [f"{n} 1\n"]
        for i, color in enumerate(islice(cycle(colors), n), 1):
            child = str(i + 1) if i < n else "null"
            left, right = (child, "null") if side == "left" else ("null", child)
            key = n - i if side == "left" else i
            rows.append(f"{i} {key} {left} {right} {color}\n")
        return "".join(rows)
    raise ValueError("This recipe is unavailable for the task.")
