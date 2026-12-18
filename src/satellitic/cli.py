"""Unified command-line interface for Satellitic.

The CLI is intentionally a thin adapter around the package's application
services. It owns argument parsing and presentation, not simulation or
analysis physics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


def _json_default(value: Any):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _write_json(data: Any, output: Path | None) -> None:
    rendered = json.dumps(data, indent=2, default=_json_default, allow_nan=False) + "\n"
    if output is None:
        sys.stdout.write(rendered)
    else:
        target = output.expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered, encoding="utf-8")
        print(f"Report written to: {target}")


def _add_analysis_commands(commands) -> None:
    analyze = commands.add_parser("analyze", help="Run or inspect a configured radio study")
    analyze_commands = analyze.add_subparsers(dest="analyze_command", required=True)

    run = analyze_commands.add_parser("run", help="Execute a scenario and study configuration")
    run.add_argument("scenario", type=Path, help="satellitic.scenario JSON file")
    run.add_argument("study", type=Path, help="satellitic.study JSON file")
    run.add_argument("--output", "-o", type=Path,
                     help="result/provenance JSON path (default: <study>.result.json)")
    run.add_argument("--preflight-only", action="store_true",
                     help="validate and report readiness without executing")
    run.add_argument("--allow-partial-models", action="store_true",
                     help="allow explicitly incomplete model assignments where supported")
    run.set_defaults(handler=_analyze_run)

    preflight = analyze_commands.add_parser("preflight", help="Validate a study without executing it")
    preflight.add_argument("scenario", type=Path)
    preflight.add_argument("study", type=Path)
    preflight.add_argument("--output", "-o", type=Path,
                           help="write report to a JSON file (default: stdout)")
    preflight.add_argument("--allow-partial-models", action="store_true")
    preflight.set_defaults(handler=_analyze_preflight)


def _add_trajectory_commands(commands) -> None:
    trajectory = commands.add_parser("trajectory", help="Inspect trajectories and calculate diagnostics")
    trajectory_commands = trajectory.add_subparsers(dest="trajectory_command", required=True)

    inspect = trajectory_commands.add_parser("inspect", help="Inspect trajectory format and sidecars")
    inspect.add_argument("trajectory", type=Path)
    inspect.add_argument("--metadata", type=Path)
    inspect.add_argument("--ledger", type=Path)
    inspect.add_argument("--precision", choices=("auto", "float32", "float64"), default="auto")
    inspect.add_argument("--output", "-o", type=Path, help="JSON report path (default: stdout)")
    inspect.set_defaults(handler=_trajectory_inspect)

    stats = trajectory_commands.add_parser("stats", help="Calculate read-only trajectory diagnostics")
    stats.add_argument("trajectory", type=Path)
    stats.add_argument("--metadata", type=Path)
    stats.add_argument("--ledger", type=Path)
    stats.add_argument("--output", "-o", type=Path,
                       help="JSON report path (default: <trajectory>.diagnostics.json)")
    stats.add_argument("--chunk-frames", type=int, default=64)
    stats.add_argument("--precision", choices=("auto", "float32", "float64"), default="auto")
    particles = stats.add_mutually_exclusive_group()
    particles.add_argument("--include-particles", dest="include_particles", action="store_true")
    particles.add_argument("--no-particles", dest="include_particles", action="store_false")
    stats.set_defaults(include_particles=None)
    energy = stats.add_mutually_exclusive_group()
    energy.add_argument("--energy", dest="include_energy", action="store_true",
                        help="opt in to energy calculations")
    energy.add_argument("--no-energy", dest="include_energy", action="store_false")
    stats.set_defaults(include_energy=False)
    stats.add_argument("--max-energy-particles", type=int, default=256)
    stats.set_defaults(handler=_trajectory_stats)


def _add_simulation_commands(commands) -> None:
    simulate = commands.add_parser("simulate", help="Run an N-body simulation")
    simulate_commands = simulate.add_subparsers(dest="simulate_command", required=True)
    run = simulate_commands.add_parser("run", help="Run from a JSON configuration")
    run.add_argument("config", type=Path, help="JSON object of main_simulator keyword arguments")
    run.set_defaults(handler=_simulate_run)


def _add_validation_commands(commands) -> None:
    validate = commands.add_parser("validate", help="Run built-in simulation validation workflows")
    validate_commands = validate.add_subparsers(dest="validate_command", required=True)
    listing = validate_commands.add_parser("list", help="List available validation workflows")
    listing.set_defaults(handler=_validate_list)
    earth = validate_commands.add_parser("earth-j2", help="Run end-to-end Earth J2 validation")
    earth.add_argument("--output-dir", type=Path, default=Path("earth_j2_validation"))
    earth.add_argument("--duration-days", type=float, default=10.0)
    earth.add_argument("--dt", type=float, default=10.0)
    earth.add_argument("--output-interval", type=float, default=600.0)
    earth.add_argument("--quiet", action="store_true")
    earth.set_defaults(handler=_validate_earth_j2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="satellitic",
        description="Simulation, scenario-driven analysis, trajectory diagnostics and validation.",
    )
    parser.add_argument("--version", action="version", version=_version())
    commands = parser.add_subparsers(dest="command", required=True)
    _add_simulation_commands(commands)
    _add_analysis_commands(commands)
    _add_trajectory_commands(commands)
    _add_validation_commands(commands)
    return parser


def _version() -> str:
    from . import __version__
    return f"satellitic {__version__}"


def _runner(args):
    from .analysis import RadioStudyRunner
    return RadioStudyRunner.from_json(
        args.scenario, args.study, allow_partial_models=args.allow_partial_models,
    )


def _analyze_preflight(args) -> int:
    runner = _runner(args)
    report = runner.preflight_report()
    _write_json({"status": "preflight_complete", **report}, args.output)
    return 0


def _analyze_run(args) -> int:
    runner = _runner(args)
    if args.preflight_only:
        preflight = runner.preflight_report()
        _write_json({"status": "preflight_complete", **preflight}, args.output)
        return 0
    output = args.output or args.study.with_suffix(".result.json")
    result_path = runner.run_to_json(output)
    print(f"Study completed: {result_path}")
    return 0


def _trajectory_inspect(args) -> int:
    from .analysis import TrajectorySource
    source = TrajectorySource(args.trajectory, metadata=args.metadata,
                              ledger=args.ledger, precision=args.precision)
    report = {
        "trajectory": str(source.path),
        "format": "TRJ1" if source.version == 1 else f"TRJX v{source.version}",
        "frames": source.n_frames,
        "particles": source.n_particles,
        "frame_interval_s": source.dt_frame,
        "duration_s": source.n_frames * source.dt_frame,
        "stored_position_dtype": source.position_dtype.name,
        "execution_precision": source.execution_dtype.name,
        "has_velocities": source.velocities is not None,
        "has_masses": source.masses is not None,
        "has_frame_types": source.frame_types is not None,
        "metadata_sidecar": str(source.metadata_path) if source.metadata_path.exists() else None,
        "ledger_sidecar": str(source.ledger_path) if source.ledger_path.exists() else None,
        "particle_records": len(source.particles),
    }
    _write_json(report, args.output)
    return 0


def _trajectory_stats(args) -> int:
    from .analysis.trajectory_diagnostics import analyze_trajectory, write_report
    report = analyze_trajectory(
        args.trajectory, metadata=args.metadata, ledger=args.ledger,
        chunk_frames=args.chunk_frames, precision=args.precision,
        include_particle_statistics=args.include_particles,
        include_energy=args.include_energy,
        max_energy_particles=args.max_energy_particles,
    )
    output = args.output or args.trajectory.with_suffix(args.trajectory.suffix + ".diagnostics.json")
    write_report(report, output)
    print(f"Trajectory diagnostics written to: {Path(output).resolve()}")
    return 0


def _simulate_run(args) -> int:
    from .main_simulator import main_simulator
    with args.config.expanduser().open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError("simulation configuration root must be a JSON object")
    result = main_simulator(**config)
    if isinstance(result, dict):
        print("Simulation completed.")
        if "simulated_time_s" in result:
            print(f"Simulated time: {result['simulated_time_s']:g} s")
        if result.get("trajectory_filename"):
            print(f"Trajectory: {result['trajectory_filename']}")
    else:
        print("Simulation completed.")
    return 0


def _validate_list(args) -> int:
    _write_json({"validations": [{
        "id": "earth-j2",
        "description": "End-to-end validation of Earth J2 nodal precession against the analytical secular rate.",
        "command": "satellitic validate earth-j2",
    }]}, None)
    return 0


def _validate_earth_j2(args) -> int:
    from .validation.validate_earth_j2 import validate_earth_j2
    validate_earth_j2(
        output_dir=args.output_dir, duration_days=args.duration_days,
        dt_s=args.dt, output_interval_s=args.output_interval,
        b_verbose=not args.quiet,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
