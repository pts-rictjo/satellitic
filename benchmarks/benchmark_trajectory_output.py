"""Benchmark trajectory output frequency and batched host transfers.

Run from the repository root, for example:
    python benchmarks/benchmark_trajectory_output.py --steps 10000 --include-abd

The sparse case writes the initial and final states (2 frames).  The dense
case writes 1,000 propagated states plus the initial state (1,001 frames).
Both propagate exactly the same number of integration steps.
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import jax

from satellitic.constants import solarsystem
from satellitic.main_simulator import main_simulator


def run_case(label, nframes, steps_per_frame, batch_frames, steps, satellites):
    run_parameters = {
        "dt": 0.5,
        "Nframes": nframes,
        "steps_per_frame": steps_per_frame,
        "trajectory_batch_frames": batch_frames,
        "write positions": True,
        "write velocities": False,
        "write masses": False,
    }
    kwargs = {
        "run_parameters": run_parameters,
        "system_topology": solarsystem,
        "satellite_topology": satellites,
        "coordinate_frame": "barycentric",
        "bWriteTrajectory": True,
        "bVerbose": False,
        "return_details": True,
    }

    with tempfile.TemporaryDirectory() as tmp:
        trajectory = Path(tmp) / f"{label}.trj"
        ledger = Path(tmp) / f"{label}.ledger.json"
        kwargs["trajectory_filename"] = str(trajectory)
        kwargs["ledger_filename"] = str(ledger)

        # Warm-up the exact static JAX shapes first; compilation is not timed.
        warmup = main_simulator(**kwargs)
        jax.block_until_ready(warmup["state"].r)

        start = time.perf_counter()
        result = main_simulator(**kwargs)
        jax.block_until_ready(result["state"].r)
        elapsed = time.perf_counter() - start

        expected_frames = nframes + 1
        if result["frames_written"] != expected_frames:
            raise RuntimeError(
                f"{label}: expected {expected_frames} frames, "
                f"got {result['frames_written']}"
            )
        return {
            "label": label,
            "seconds": elapsed,
            "frames": result["frames_written"],
            "steps": steps,
            "batch_frames": batch_frames,
            "particles": len(result["state"].r),
            "file_bytes": trajectory.stat().st_size,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch-frames", type=int, default=16)
    parser.add_argument(
        "--include-abd", action="store_true",
        help="include the built-in A/B/D satellite population (about 11,000 satellites)",
    )
    args = parser.parse_args()
    if args.steps < 1000 or args.steps % 1000:
        parser.error("--steps must be a positive multiple of 1,000 (default 10,000)")
    if args.batch_frames < 1:
        parser.error("--batch-frames must be >= 1")

    satellites = None
    if args.include_abd:
        from satellitic.constants import systems_5Cs142dE
        satellites = {
            key: systems_5Cs142dE[key] for key in ("A", "B", "D")
        }

    dense_interval = args.steps // 1000
    cases = [
        ("sparse-2-frames", 1, args.steps, args.batch_frames),
        ("dense-1001-frames", 1000, dense_interval, args.batch_frames),
    ]
    results = [
        run_case(label, nframes, interval, batch, args.steps, satellites)
        for label, nframes, interval, batch in cases
    ]

    print("\\nTrajectory output benchmark")
    print(f"Integration steps per case: {args.steps:,}")
    print(f"Particle count: {results[0]['particles']:,}")
    print(f"Batch frames: {args.batch_frames}")
    print()
    print(f"{'Case':<22} {'Frames':>8} {'Seconds':>12} {'MB written':>12}")
    for result in results:
        print(
            f"{result['label']:<22} {result['frames']:>8,} "
            f"{result['seconds']:>12.3f} "
            f"{result['file_bytes'] / 1e6:>12.1f}"
        )
    if len(results) == 2:
        print(
            "\\nDense / sparse elapsed-time ratio: "
            f"{results[1]['seconds'] / max(results[0]['seconds'], 1e-12):.2f}x"
        )


if __name__ == "__main__":
    main()
