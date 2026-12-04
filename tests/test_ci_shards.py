"""CI shards (``AUTOBAYES_SHARD="k/n"``, tests/conftest.py): every selected test runs in exactly one shard, every job
computes the same split, and an oracle case's tests stay together."""
import os
import subprocess
import sys

from tests.conftest import REPO, assign_shards, shard_key


def test_shard_key_groups_by_file_and_by_oracle_case():
    assert shard_key("tests/test_logp.py::test_a[x]", "x") == "tests/test_logp.py"
    assert shard_key("tests/oracle/test_baseline.py::test_g1[gauss_varint]", "gauss_varint") == \
        "tests/oracle/test_baseline.py[gauss_varint]"
    assert shard_key("tests/oracle/test_harness.py::test_frozen[gauss_varint]", "gauss_varint") == "tests/oracle/test_harness.py"
    assert shard_key("tests/oracle/test_baseline.py::test_cases_are_listed", None) == "tests/oracle/test_baseline.py"


def test_assign_shards_covers_every_key_once_and_balances():
    sizes = {f"k{i:02d}": (i % 7) + 1 for i in range(50)} | {"big": 30}
    owner = assign_shards(sizes, 4)
    assert set(owner) == set(sizes) and set(owner.values()) == {0, 1, 2, 3}
    loads = [sum(size for key, size in sizes.items() if owner[key] == slot) for slot in range(4)]
    assert max(loads) - min(loads) <= max(sizes.values())
    assert assign_shards(dict(reversed(list(sizes.items()))), 4) == owner          # independent of collection order


def _collect(files, shard=None):
    env = {k: v for k, v in os.environ.items() if k != "AUTOBAYES_SHARD"}
    if shard is not None:
        env["AUTOBAYES_SHARD"] = shard
    out = subprocess.run([sys.executable, "-m", "pytest", "--co", "-q", "-p", "no:cacheprovider", *files],
                         cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    return out.returncode, {line for line in out.stdout.splitlines() if "::" in line}, out.stdout + out.stderr


def test_shards_partition_the_selection():
    files = ["tests/test_marker_split.py", "tests/test_record_identity.py", "tests/test_session.py"]
    code, full, log = _collect(files)
    assert code == 0 and full, log
    parts = []
    for k in (1, 2, 3):
        code, part, log = _collect(files, f"{k}/3")
        assert code == 0, log
        parts.append(part)
    assert set().union(*parts) == full and sum(len(p) for p in parts) == len(full)


def test_a_malformed_shard_is_refused():
    code, _, log = _collect(["tests/test_marker_split.py"], "0/3")
    assert code != 0 and "AUTOBAYES_SHARD must be k/n" in log
