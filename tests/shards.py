"""CI shards: ``AUTOBAYES_SHARD="k/n"`` keeps the k-th of n slices of the selected tests (tests/conftest.py).

A file's tests stay in one slice, except the oracle baseline's, which stay together per case (its module fixture is
built once per case). Slices are balanced on the seconds each group took on GitHub's runners
(``shard_durations.json``, refreshed with ``tools/shard_durations.py``). A group not measured yet weighs its test count
times the measured seconds per test. Every job computes the same split from the same selection.
"""
from __future__ import annotations

import json
from pathlib import Path

DURATIONS = Path(__file__).with_name("shard_durations.json")
SHARD_BY_CASE = frozenset({"tests/oracle/test_baseline.py"})


def shard_key(nodeid: str, case: str | None) -> str:
    path = nodeid.split("::")[0]
    return f"{path}[{case}]" if path in SHARD_BY_CASE and case is not None else path


def load_durations(path: Path = DURATIONS) -> tuple[dict[str, float], float]:
    """The measured seconds per key and the measured seconds per test, or nothing when the file is absent."""
    if not path.is_file():
        return {}, 1.0
    data = json.loads(path.read_text())
    return {k: float(v) for k, v in data["seconds"].items()}, float(data["seconds_per_test"])


def shard_weights(sizes: dict[str, int], seconds: dict[str, float], per_test: float) -> dict[str, float]:
    return {key: seconds.get(key, count * per_test) for key, count in sizes.items()}


def assign_shards(weights: dict[str, float], n: int) -> dict[str, int]:
    """Each key's slice, 0-based: the heaviest groups first, each to the least loaded slice, ties to the lowest index."""
    loads, owner = [0.0] * n, {}
    for key in sorted(weights, key=lambda k: (-weights[k], k)):
        slot = min(range(n), key=lambda s: (loads[s], s))
        owner[key] = slot
        loads[slot] += weights[key]
    return owner
