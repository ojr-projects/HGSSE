"""The examples in examples/ run and find their planted interactions (each script asserts
its own top hit). The long-range example runs at its reduced size (HGSSE_EXAMPLE_SMALL)."""

import os
import subprocess
import sys

import pytest

import hgsse

pytestmark = pytest.mark.skipif(not hgsse.core_available(), reason="hgsse._core not built")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_example(name, **env):
    e = dict(os.environ, **env)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "examples", name)], env=e,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"{name} failed:\n{r.stdout}\n{r.stderr}"
    return r.stdout


def test_quickstart():
    out = run_example("quickstart.py")
    assert "top hit = planted sites (120, 123, 127)" in out


def test_split_long_range_small():
    out = run_example("split_long_range.py", HGSSE_EXAMPLE_SMALL="1")
    assert "top hit = planted sites (150, 153, 1050, 1054)" in out


def test_split_long_range_small_cpu():
    out = run_example("split_long_range.py", HGSSE_EXAMPLE_SMALL="1", HGSSE_EXAMPLE_DEVICE="cpu")
    assert "on cpu" in out and "top hit = planted sites (150, 153, 1050, 1054)" in out


def test_twins_aggregate():
    out = run_example("twins_aggregate.py")
    assert "targets passing Bonferroni individually: 0 of 3000" in out
    assert "aggregate test detects the weak targets" in out


def test_contrast_groups():
    out = run_example("contrast_groups.py")
    assert "contrast scan finds the selected-only term" in out


@pytest.mark.slow
def test_split_long_range_full():
    out = run_example("split_long_range.py")
    assert "top hit = planted sites (600, 603, 4200, 4204)" in out
