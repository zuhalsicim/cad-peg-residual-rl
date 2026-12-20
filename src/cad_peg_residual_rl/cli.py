"""Command-line interface for running the 4-controller CAD peg residual RL benchmark."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict

from cad_peg_residual_rl.benchmark import (
    BenchmarkConfig,
    format_markdown_table,
    run_four_controller_benchmark,
)
from cad_peg_residual_rl.cad_spec import CadMatingSpec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cad-peg-residual-rl",
        description=(
            "Run the tight-clearance CAD-to-Sim peg insertion benchmark comparing scripted "
            "Code-as-Policy, pure RL, unshielded residual RL, and Lean-shielded residual RL."
        ),
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=200,
        help="Number of Sim2Real randomized evaluation trials per controller (default: 200).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=18,
        help="Number of GRPO policy training iterations (default: 18).",
    )
    parser.add_argument(
        "--clearance-mm",
        type=float,
        default=0.12,
        help="Radial clearance gap in millimeters within [0.08, 0.25] (default: 0.12).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    spec = CadMatingSpec.from_millimeters(radial_clearance_mm=float(args.clearance_mm))
    cfg = BenchmarkConfig(
        eval_trials=int(args.trials),
        train_iterations=int(args.iterations),
        seed=int(args.seed),
    )
    report = run_four_controller_benchmark(config=cfg, spec=spec)

    if args.json:
        payload = {
            "radial_clearance_mm": spec.radial_clearance_mm,
            "eval_trials": cfg.eval_trials,
            "train_iterations": cfg.train_iterations,
            "seed": cfg.seed,
            "elapsed_seconds": round(report.elapsed_seconds, 3),
            "controllers": [asdict(m) for m in report.metrics],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"CAD Peg-in-Hole Benchmark (R={spec.peg_radius_m * 1e3:.2f} mm, "
            f"clearance={spec.radial_clearance_mm:.2f} mm, "
            f"trials={cfg.eval_trials}, elapsed={report.elapsed_seconds:.2f} s)"
        )
        print()
        print(format_markdown_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
