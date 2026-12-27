import os
import sys
sys.setrecursionlimit(10000)


def solve_one(universe_size, masks):
    full = (1 << universe_size) - 1
    covered_by_any = 0
    for mask in masks:
        covered_by_any |= mask
    if covered_by_any != full:
        return -1

    sets = [m for m in set(masks) if m]

    # Element dominance: if every subset covering element a also covers
    # element b, then b is covered whenever a is, so b can be dropped.
    coverers = [0] * universe_size
    for index, mask in enumerate(sets):
        rest = mask
        while rest:
            low = rest & -rest
            coverers[low.bit_length() - 1] |= 1 << index
            rest ^= low
    keep = full
    for b in range(universe_size):
        for a in range(universe_size):
            if a != b and not coverers[a] & ~coverers[b] and (
                    coverers[a] != coverers[b] or a < b):
                keep &= ~(1 << b)
                break
    sets = [m & keep for m in sets]
    full = keep

    # Subset dominance: a subset contained in another is never useful.
    sets.sort(key=int.bit_count, reverse=True)
    kept = []
    for mask in sets:
        if mask and not any(mask | other == other for other in kept):
            kept.append(mask)
    sets = kept

    covering = [[] for _ in range(universe_size)]
    for index, mask in enumerate(sets):
        rest = mask
        while rest:
            low = rest & -rest
            covering[low.bit_length() - 1].append(mask)
            rest ^= low
    neighbourhood = []
    for options in covering:
        union = 0
        for mask in options:
            union |= mask
        neighbourhood.append(union)

    # Dual weights: nonnegative element weights whose sum over any one
    # subset is at most SCALE. Then any cover of the uncovered elements
    # needs at least (their total weight) / SCALE subsets, a bound that
    # stays valid as subsets are chosen. Greedy dual ascent under a few
    # element orders, keeping the heaviest result.
    scale = 1 << 20
    elements = [e for e in range(universe_size) if full >> e & 1]
    set_index = {mask: i for i, mask in enumerate(sets)}
    covering_index = [[set_index[m] for m in covering[e]]
                      for e in range(universe_size)]
    orders = [
        sorted(elements, key=lambda e: len(covering[e])),
        sorted(elements, key=lambda e: -len(covering[e])),
        elements,
        elements[::-1],
    ]
    weights = [0] * universe_size
    for order in orders:
        slack = [scale] * len(sets)
        trial = [0] * universe_size
        for element in order:
            delta = min(slack[i] for i in covering_index[element])
            if delta:
                trial[element] = delta
                for i in covering_index[element]:
                    slack[i] -= delta
        if sum(trial) > sum(weights):
            weights = trial

    def weight_of(mask):
        total = 0
        while mask:
            low = mask & -mask
            total += weights[low.bit_length() - 1]
            mask ^= low
        return total

    def packing_bound(uncovered):
        # Elements no two of which share a subset each need their own
        # subset in any cover.
        bound = 0
        rest = uncovered
        while rest:
            low = rest & -rest
            bound += 1
            rest &= ~neighbourhood[low.bit_length() - 1]
        return bound

    # Greedy cover: an upper bound on the answer.
    uncovered = full
    upper = 0
    while uncovered:
        pick = max(sets, key=lambda m: (m & uncovered).bit_count())
        uncovered &= ~pick
        upper += 1

    failed = {}

    # Branch on a rarely covered element: few subsets can cover it, so
    # the search tree stays narrow. The bit-count bound (each subset
    # covers at most `largest` new elements) prunes the rest.
    by_degree = sorted(elements, key=lambda e: len(covering[e]))

    def can_cover(uncovered, depth_left):
        if not uncovered:
            return True
        if depth_left == 0 or uncovered.bit_count() > depth_left * largest:
            return False
        if failed.get(uncovered, -1) >= depth_left:
            return False
        for element in by_degree:
            if uncovered >> element & 1:
                break
        for mask in covering[element]:
            if can_cover(uncovered & ~mask, depth_left - 1):
                return True
        if failed.get(uncovered, -1) < depth_left:
            failed[uncovered] = depth_left
        return False

    largest = max(m.bit_count() for m in sets)
    total_weight = weight_of(full)
    lower = max(packing_bound(full),
                -(-total_weight // scale),
                -(-full.bit_count() // largest))
    for answer in range(lower, upper + 1):
        if can_cover(full, answer):
            return answer
    return upper


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(input_dir)[0]
    with open(os.path.join(input_dir, name), "rb") as handle:
        numbers = iter(map(int, handle.read().split()))
    answers = []
    for _ in range(next(numbers)):
        universe_size = next(numbers)
        subset_count = next(numbers)
        masks = []
        for _ in range(subset_count):
            mask = 0
            for _ in range(next(numbers)):
                mask |= 1 << next(numbers)
            masks.append(mask)
        answers.append(str(solve_one(universe_size, masks)))
    output_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(output_dir, output_name), "w") as handle:
        handle.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
