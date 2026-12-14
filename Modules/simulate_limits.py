"""Time a command under simulated low-end phone limits (Windows only): one pinned core, a CPU speed cap, a memory cap.

The limits are set with a Windows Job Object. This program puts itself into the job and then starts the command,
so the command inherits every limit:
    --core        the one logical processor the command may run on
    --cpu-percent hard cap on the CPU time of that core (100 = no cap, 25 = a core four times slower, in time)
    --memory-mb   the most memory one process may commit; a process that needs more fails

This is an approximation of a slower device, not a measurement on one. The cap works by pausing the process once its
share of each scheduling interval is used, so only the mean over many back-to-back runs is meaningful; median, p95 and
max show the pauses.

The timed command is the Rust runtime, `rose-infer bench` (same ONNX Runtime as Python, about 38 MB peak memory;
a Python process that imports PyTorch needs over 350 MB, which would hide the model's own cost).

Example:
    python -m Modules.simulate_limits --model model/final_160_p0/model_qat_int8.onnx --image data/rose_binary_160/Healthy/a.png
    python -m Modules.simulate_limits --model model/final_160_p0/model_int8.onnx --image a.png --cpu-percent 25 --out limits.csv
"""
import argparse
import csv
import ctypes
import os
import subprocess
import sys
from ctypes import wintypes

JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x100
JOB_OBJECT_LIMIT_AFFINITY = 0x10
JOB_EXTENDED_LIMIT_CLASS = 9
JOB_CPU_RATE_CLASS = 15
CPU_RATE_ENABLE = 0x1
CPU_RATE_HARD_CAP = 0x4
RESULT_KEYS = ("mean_ms", "median_ms", "p95_ms", "max_ms", "memory_mb", "file_mb")


class _BasicLimit(ctypes.Structure):
    """JOBOBJECT_BASIC_LIMIT_INFORMATION."""
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class _IoCounters(ctypes.Structure):
    """IO_COUNTERS."""
    _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOps", "WriteOps", "OtherOps", "ReadBytes", "WriteBytes",
                                               "OtherBytes")]


class _ExtendedLimit(ctypes.Structure):
    """JOBOBJECT_EXTENDED_LIMIT_INFORMATION."""
    _fields_ = [("Basic", _BasicLimit), ("Io", _IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


class _CpuRate(ctypes.Structure):
    """JOBOBJECT_CPU_RATE_CONTROL_INFORMATION (the rate is a union member; only the cap variant is used)."""
    _fields_ = [("ControlFlags", wintypes.DWORD), ("CpuRate", wintypes.DWORD)]


def cpu_rate_units(cpu_percent, logical_cpus):
    """Convert 'percent of one core' to the unit Windows wants: hundredths of a percent of the whole machine.

    Args:
        cpu_percent: share of one core the job may use, 0 < value <= 100.
        logical_cpus: number of logical processors of the machine.

    Returns:
        Integer between 1 and 10000.
    """
    if not 0 < cpu_percent <= 100:
        raise ValueError("--cpu-percent must be above 0 and at most 100")
    return max(1, round(cpu_percent * 100 / logical_cpus))


def parse_bench_output(text):
    """Read the 'key value' lines printed by `rose-infer bench`.

    Args:
        text: standard output of the command.

    Returns:
        Dict of the keys in RESULT_KEYS that were found, as floats.
    """
    found = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] in RESULT_KEYS:
            found[parts[0]] = float(parts[1])
    return found


def limit_current_process(core, cpu_percent, memory_mb):
    """Put this process, and so every process it starts, into a new Job Object with the limits.

    Args:
        core: index of the one logical processor to run on.
        cpu_percent: hard cap on that core's CPU time (100 = no cap).
        memory_mb: memory one process may commit, in MB (0 = no limit).

    Returns:
        The job handle; keep it alive while the limits should hold.
    """
    k32 = ctypes.windll.kernel32
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    # 64-bit handles must be declared, or ctypes passes them as 32-bit ints and overflows.
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise OSError("CreateJobObject failed")
    ext = _ExtendedLimit()
    ext.Basic.LimitFlags = JOB_OBJECT_LIMIT_AFFINITY | (JOB_OBJECT_LIMIT_PROCESS_MEMORY if memory_mb else 0)
    ext.Basic.Affinity = 1 << core
    ext.ProcessMemoryLimit = int(memory_mb * 1024 * 1024)
    if not k32.SetInformationJobObject(job, JOB_EXTENDED_LIMIT_CLASS, ctypes.byref(ext), ctypes.sizeof(ext)):
        raise OSError(f"could not set affinity/memory limits (error {ctypes.GetLastError()})")
    if cpu_percent < 100:
        rate = _CpuRate(CPU_RATE_ENABLE | CPU_RATE_HARD_CAP, cpu_rate_units(cpu_percent, os.cpu_count()))
        if not k32.SetInformationJobObject(job, JOB_CPU_RATE_CLASS, ctypes.byref(rate), ctypes.sizeof(rate)):
            raise OSError(f"could not set the CPU cap (error {ctypes.GetLastError()})")
    if not k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):
        raise OSError(f"could not join the job (error {ctypes.GetLastError()})")
    return job


def default_runtime():
    """Path of the release build of rose-infer next to this repository."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "rust", "target", "release", "rose-infer.exe")


def main():
    """Parse the arguments, apply the limits, run `rose-infer bench`, print the result and append a CSV row."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="ONNX file to time.")
    ap.add_argument("--image", required=True, help="Image of the model's input size, as for rose-infer bench --image.")
    ap.add_argument("--runtime", default=default_runtime(), help="rose-infer executable.")
    ap.add_argument("--core", type=int, default=4, help="Logical processor to pin to.")
    ap.add_argument("--cpu-percent", type=float, default=100, help="Hard cap on that core's CPU time (100 = none).")
    ap.add_argument("--memory-mb", type=int, default=128, help="Memory limit per process in MB (0 = none).")
    ap.add_argument("--runs", type=int, default=300, help="Timed runs; many are needed so the cap averages out.")
    ap.add_argument("--out", default=None, help="CSV file to append one row to.")
    args = ap.parse_args()
    if sys.platform != "win32":
        raise SystemExit("simulate_limits uses Windows Job Objects and only runs on Windows.")
    job = limit_current_process(args.core, args.cpu_percent, args.memory_mb)
    cmd = [args.runtime, "bench", "--model", args.model, "--image", args.image, "--threads", "1",
           "--runs", str(args.runs), "--warmup", "20"]
    done = subprocess.run(cmd, capture_output=True, text=True)
    del job
    if done.returncode != 0:
        raise SystemExit(f"the command failed under the limits (exit {done.returncode}):\n{done.stderr.strip()}")
    res = parse_bench_output(done.stdout)
    row = {"model": args.model, "core": args.core, "cpu_percent": args.cpu_percent, "memory_mb_limit": args.memory_mb,
           "runs": args.runs, **res}
    print("  ".join(f"{k} {v}" for k, v in row.items()))
    if args.out:
        new = not os.path.exists(args.out)
        with open(args.out, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)


if __name__ == "__main__":
    main()
