"""Replay the source/target index draws and RGB flips used in the Galway trials."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SOURCE_COUNT = 3176
TARGET_COUNT = 91
METHODS = ("cyclegan", "cut", "fastcut", "mango", "cyclegan-turbo")
PHASES = {
    "cycle_initial_10k": (20261114, 10000, "8429d99167dff30b863aa679360505d2936ffb57149e4c7b25d17f93652bb224"),
    "cycle_extension_10k": (20261206, 10000, "ea6adca87925a6ed11c3553651d1f3fedbbf51fd57dabda2c3dff1f030626fa8"),
    "cycle_extension_20k": (20261207, 10000, "ce5778b2131655a987503ee5d05a983fa2dfd320ecf46b52e03c3b01ccecf607"),
    "cut_family_initial_20k": (20261206, 20000, "f2710336ac4ee5d1fb430ffa9c94a4f2068a6057bf31c9d87ca482290e25f8b8"),
}


def schedule_digest(schedule):
    """Return the digest written in the historical run plans.

    The historical helper hashed the hexadecimal digest of compact, sorted JSON.
    """
    encoded = json.dumps(schedule, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(hashlib.sha256(encoded).hexdigest().encode("ascii")).hexdigest()


def phase_schedule(name):
    seed, steps, expected = PHASES[name]
    rng = np.random.default_rng(seed)

    def shuffled_indices(count):
        blocks = [rng.permutation(count) for _ in range((steps + count - 1) // count)]
        return np.concatenate(blocks)[:steps]

    synthetic = shuffled_indices(SOURCE_COUNT)
    real = shuffled_indices(TARGET_COUNT)
    flips = rng.integers(0, 2, size=(steps, 4))
    result = [
        dict(a=int(a), b=int(b), flip_a_h=bool(ah), flip_a_v=bool(av),
             flip_b_h=bool(bh), flip_b_v=bool(bv))
        for a, b, (ah, av, bh, bv) in zip(synthetic, real, flips)
    ]
    actual = schedule_digest(result)
    if actual != expected:
        raise ValueError(f"{name} produced {actual}, expected {expected}")
    return result


def retained_schedule(method):
    """Return zero-based cohort indices in the order retained in the report."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if method == "cyclegan-turbo":
        return phase_schedule("cut_family_initial_20k")[:250]
    if method == "cyclegan":
        prefix = phase_schedule("cycle_initial_10k") + phase_schedule("cycle_extension_10k")
    else:
        prefix = phase_schedule("cut_family_initial_20k")
    return prefix + phase_schedule("cycle_extension_20k")[:5000]


def stage_turbo_schedule(schedule):
    """Remap full-cohort indices into the first-visit order of the Turbo cache."""
    indices = {key: list(dict.fromkeys(row[key] for row in schedule)) for key in ("a", "b")}
    remap = {key: {original: i for i, original in enumerate(order)} for key, order in indices.items()}
    return [dict(row, a=remap["a"][row["a"]], b=remap["b"][row["b"]]) for row in schedule], indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--turbo-cache-order", action="store_true",
                        help="Emit the remapped Turbo rows and both index maps")
    args = parser.parse_args()
    if args.turbo_cache_order and args.method != "cyclegan-turbo":
        parser.error("--turbo-cache-order requires cyclegan-turbo")
    schedule = retained_schedule(args.method)
    result = schedule
    if args.turbo_cache_order:
        remapped, indices = stage_turbo_schedule(schedule)
        result = {"schedule": remapped, "source_indices": indices["a"], "target_indices": indices["b"]}
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(f"{args.method}: {len(schedule):,} retained update draws")


if __name__ == "__main__":
    main()
