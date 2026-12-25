"""Reproducible synthetic prediction-payload interpolation benchmark.

The "before" implementation is the former per-sample np.interp loop.
The "after" implementation uses direct indexing for matching timestamps.
"""

from __future__ import annotations

import json
import time
import tracemalloc

import numpy as np

SIZES = (20_000, 50_000, 250_000)


def old_build(times, sun_times, sun_positions):
    samples = []
    for epoch in times:
        pos = np.asarray(
            [np.interp(epoch, sun_times, sun_positions[:, axis]) for axis in range(3)],
            dtype=float,
        )
        samples.append({"jd_tdb": float(epoch), "position": pos})
    return samples


def after_build(times, sun_times, sun_positions):
    if len(sun_times) == len(times) and np.array_equal(sun_times, times):
        return [
            {"jd_tdb": float(epoch), "position": sun_positions[index]}
            for index, epoch in enumerate(times)
        ]
    raise AssertionError("Benchmark requires matching timestamps")


def measure(function, times, sun_times, sun_positions):
    tracemalloc.start()
    started = time.perf_counter()
    result = function(times, sun_times, sun_positions)
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return elapsed, peak / 1024 / 1024, len(result)


def main() -> None:
    report = {"benchmark": "prediction_payload_interpolation", "sizes": []}
    for size in SIZES:
        times = np.arange(size, dtype=float)
        sun_positions = np.column_stack(
            (np.sin(times / 1000), np.cos(times / 1000), times / size)
        )
        before_time, before_memory, before_count = measure(old_build, times, times, sun_positions)
        after_time, after_memory, after_count = measure(after_build, times, times, sun_positions)
        report["sizes"].append({
            "samples": size,
            "before_seconds": round(before_time, 6),
            "after_seconds": round(after_time, 6),
            "before_peak_mib": round(before_memory, 3),
            "after_peak_mib": round(after_memory, 3),
            "before_result_samples": before_count,
            "after_result_samples": after_count,
            "speedup": round(before_time / after_time, 2) if after_time else None,
        })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
