"""Tests for Modules.simulate_limits: the unit conversion, the output parser and (on Windows) a run under the limits."""
import csv
import subprocess
import sys

import pytest

from Modules import simulate_limits as S


def test_cpu_rate_units_is_a_share_of_the_whole_machine():
    assert S.cpu_rate_units(100, 12) == 833
    assert S.cpu_rate_units(25, 12) == 208
    assert S.cpu_rate_units(100, 1) == 10000
    assert S.cpu_rate_units(0.001, 64) == 1  # never zero


@pytest.mark.parametrize("bad", [0, -5, 101])
def test_cpu_rate_units_rejects_percent_outside_range(bad):
    with pytest.raises(ValueError):
        S.cpu_rate_units(bad, 8)


def test_parse_bench_output_reads_known_keys_only():
    text = "file_mb    2.58\nmemory_mb  15.0\nmean_ms    1.73\nimage      some file.png\nnote 3 4\nmax_ms 2.27\n"
    assert S.parse_bench_output(text) == {"file_mb": 2.58, "memory_mb": 15.0, "mean_ms": 1.73, "max_ms": 2.27}


@pytest.mark.skipif(sys.platform != "win32", reason="Job Objects exist only on Windows")
def test_run_under_limits_writes_a_row(tmp_path):
    fake = tmp_path / "fake-runtime.cmd"  # stands in for rose-infer: prints two result lines
    fake.write_text("@echo off\necho mean_ms 1.5\necho memory_mb 9.0\n")
    out = tmp_path / "limits.csv"
    done = subprocess.run([sys.executable, "-m", "Modules.simulate_limits", "--model", "m.onnx", "--image", "i.png",
                           "--runtime", str(fake), "--cpu-percent", "50", "--memory-mb", "256", "--out", str(out)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    row = next(csv.DictReader(open(out)))
    assert row["cpu_percent"] == "50.0" and row["memory_mb_limit"] == "256"
    assert float(row["mean_ms"]) == 1.5 and float(row["memory_mb"]) == 9.0


@pytest.mark.skipif(sys.platform != "win32", reason="Job Objects exist only on Windows")
def test_failing_command_under_limits_is_reported(tmp_path):
    fake = tmp_path / "fail.cmd"
    fake.write_text("@echo off\necho boom 1>&2\nexit /b 3\n")
    done = subprocess.run([sys.executable, "-m", "Modules.simulate_limits", "--model", "m", "--image", "i",
                           "--runtime", str(fake)], capture_output=True, text=True)
    assert done.returncode != 0 and "exit 3" in done.stderr
