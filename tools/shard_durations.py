"""Refresh tests/shard_durations.json from the junit reports of a CI run, so the shards stay balanced.

    python tools/shard_durations.py junit-fast-*.xml

The reports are the ``fast-evidence-*`` artifacts of the fast checks workflow, one per shard.
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tests.shards import DURATIONS, shard_key   # noqa: E402


def main(paths: list[str]) -> None:
    if not paths:
        sys.exit(__doc__)
    seconds, tests = Counter(), 0
    for path in paths:
        for case in ET.parse(path).getroot().iter("testcase"):
            parts = case.get("classname", "").split(".")
            if parts and parts[-1][:1].isupper():                # a test class: drop it to reach the module
                parts = parts[:-1]
            name = case.get("name", "")
            param = re.search(r"\[(.*)\]$", name)
            key = shard_key("/".join(parts) + ".py::" + name, param.group(1) if param else None)
            seconds[key] += float(case.get("time", 0))
            tests += 1
    DURATIONS.write_text(json.dumps({
        "measured": f"GitHub ubuntu-latest, fast suite, {date.today().isoformat()}",
        "seconds_per_test": round(sum(seconds.values()) / tests, 3),
        "seconds": {key: round(value, 1) for key, value in sorted(seconds.items())},
    }, indent=1) + "\n")
    print(f"{len(seconds)} groups, {tests} tests, {sum(seconds.values()) / 60:.1f} minutes -> {DURATIONS}")


if __name__ == "__main__":
    main(sys.argv[1:])
