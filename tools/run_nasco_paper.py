#!/usr/bin/env python3
"""Run the paper-aligned NASCO pipeline on one truth table."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from nasco.pipeline import TrainingResult, baseline_dimensions, train_configuration
from nasco.blocks import apply_architecture_action
from nasco.mcnc import DEFAULT_GENLIB, McncMetrics, evaluate_mcnc
from nasco.netlist import NandNetlist
from nasco.search import (
    ArchitectureConfig,
    ArchitectureEvaluation,
    cumulative_mcts_search,
)
from nasco.symbolic import read_truth_table, shannon_initialize
from tools.optimize_aig import aag_to_aig, find_abc


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "NASCO paper pipeline: Shannon initialization, block-sparse "
            "training, discretization, cube exactification, and optional MCTS"
        )
    )
    parser.add_argument("truth_table", help="Output-major 0/1 truth-table file")
    parser.add_argument("-o", "--output-dir", default="results/paper_run")
    parser.add_argument("--no-truth-flip", action="store_true")
    parser.add_argument(
        "--symbolic-aag",
        help="optional pre-compressed functionally exact AIGER symbolic prior",
    )
    parser.add_argument(
        "--iterations", "--epochs", dest="iterations", type=int, default=50_000,
        help="optimizer updates (legacy --epochs is accepted as an alias)",
    )
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--beta",
        type=float,
        default=1.0,
    )
    parser.add_argument("--tau-start", type=float, default=0.9)
    parser.add_argument("--tau-end", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=1_024)
    parser.add_argument(
        "--microbatch-size", type=int, default=128,
        help="activation microbatch used to accumulate one logical batch",
    )
    parser.add_argument("--anneal-iterations", type=int, default=2_000)
    parser.add_argument(
        "--exactification-backend",
        choices=("cube", "espresso", "auto"),
        default="cube",
    )
    parser.add_argument("--espresso-threshold", type=int, default=2_048)
    parser.add_argument("--block-size", type=int, choices=(4, 6, 8), default=6)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use-mcts", action="store_true")
    parser.add_argument("--mcts-rounds", type=int, default=30)
    parser.add_argument("--mcts-max-depth", type=int, default=8)
    parser.add_argument("--mcts-scale-min", type=float, default=0.7)
    parser.add_argument("--mcts-scale-max", type=float, default=1.5)
    parser.add_argument(
        "--mcts-iterations", "--mcts-epochs", dest="mcts_iterations", type=int,
    )
    parser.add_argument("--exploration", type=float, default=1.4)
    parser.add_argument("--mismatch-weight", type=float, default=0.5)
    parser.add_argument("--hardware-weight", type=float, default=0.1)
    parser.add_argument(
        "--mcts-objective",
        choices=("adp", "aig"),
        default="adp",
    )
    parser.add_argument(
        "--safe-checkpoint-interval",
        type=int,
        default=0,
        help=(
            "periodically retain the best discretized circuit using "
            "(error rows, nodes, depth); 0 disables safe checkpointing"
        ),
    )
    parser.add_argument(
        "--beta-warmup-iterations",
        type=int,
        default=0,
        help="linearly warm up the hardware-loss coefficient",
    )
    parser.add_argument("--gradient-clip-norm", type=float)
    parser.add_argument(
        "--straight-through",
        action="store_true",
        help="use deterministic hard-forward/soft-backward wire selection",
    )
    parser.add_argument("--initialization-strength", type=float, default=6.0)
    parser.add_argument(
        "--reuse-mcts-result",
        action="store_true",
        help="reuse the selected trained MCTS rollout instead of retraining from scratch",
    )
    parser.add_argument("--resyn2", dest="resyn2", action="store_true")
    parser.add_argument("--no-resyn2", dest="resyn2", action="store_false")
    parser.set_defaults(resyn2=True)
    parser.add_argument("--abc-path")
    parser.add_argument(
        "--genlib",
        default=str(DEFAULT_GENLIB),
        help="MCNC genlib used for normalized area and delay",
    )
    return parser


def _train(
    args: argparse.Namespace,
    table,
    symbolic,
    config: ArchitectureConfig,
    iterations: int,
    inherited_logits=None,
    architecture_override=None,
) -> TrainingResult:
    return train_configuration(
        table,
        symbolic,
        config,
        iterations=iterations,
        learning_rate=args.learning_rate,
        beta=args.beta,
        tau_start=args.tau_start,
        tau_end=args.tau_end,
        batch_size=args.batch_size,
        microbatch_size=args.microbatch_size,
        anneal_iterations=args.anneal_iterations,
        exactification_backend=args.exactification_backend,
        exactification_abc_path=args.abc_path,
        espresso_threshold=args.espresso_threshold,
        device=args.device,
        seed=args.seed,
        safe_checkpoint_interval=args.safe_checkpoint_interval,
        beta_warmup_iterations=args.beta_warmup_iterations,
        gradient_clip_norm=args.gradient_clip_norm,
        straight_through=args.straight_through,
        initialization_strength=args.initialization_strength,
        inherited_logits=inherited_logits,
        architecture_override=architecture_override,
    )


def _result_dictionary(result: TrainingResult) -> dict:
    discrete_area, discrete_depth, _ = result.discrete.area_delay()
    return {
        "result_schema": 2,
        "configuration": asdict(result.config),
        "accuracy_before_exactification": result.accuracy,
        "discrete_error_rows": result.discrete_error_rows,
        "discrete_error_bits": result.discrete_error_bits,
        "exact_error_rows": result.exactification.errors_after,
        "exact_functionally_exact": result.exactification.errors_after == 0,
        "cube_patch_gates_added": result.exactification.patch_gates_added,
        "exactification_backend": result.exactification.backend,
        "architecture_gates": result.symbolic.num_gates,
        "discrete_gates": discrete_area,
        "discrete_aig_nodes": discrete_area,
        "discrete_aig_depth": discrete_depth,
        "final_area_nands": result.final_area,
        "final_delay_nand_levels": result.final_delay,
        "exact_aig_nodes_before_resyn2": result.final_area,
        "exact_aig_depth_before_resyn2": result.final_delay,
        "final_adp": result.final_adp,
        "trained_iterations": result.trained_iterations,
        "selected_iteration": result.selected_iteration,
        "training_samples_seen": result.training_samples_seen,
        "equivalent_dataset_passes": result.equivalent_dataset_passes,
        "logical_batch_size": result.logical_batch_size,
        "microbatch_size": result.microbatch_size,
        "final_loss": None if math.isnan(result.final_loss) else result.final_loss,
        "training_seconds": result.training_seconds,
        "exactification_seconds": result.exactification_seconds,
        "connection_parameter_count": result.parameter_count,
        "peak_cuda_allocated_bytes": result.peak_cuda_allocated_bytes,
        "peak_cuda_reserved_bytes": result.peak_cuda_reserved_bytes,
    }


def _run_resyn2(
    input_path: Path,
    output_path: Path,
    abc_path: str | None,
    quiet: bool = False,
) -> None:
    command = [
        sys.executable,
        str(REPOSITORY_ROOT / "tools" / "optimize_aig.py"),
        str(input_path),
        "-o",
        str(output_path),
        "--tool",
        "abc",
        "--abc-recipe",
        "resyn2",
    ]
    if abc_path:
        command.extend(("--abc-path", abc_path))
    subprocess.run(
        command,
        check=True,
        stdout=subprocess.DEVNULL if quiet else None,
    )


def _run_cec(reference: Path, candidate: Path, abc_path: str) -> None:
    with tempfile.TemporaryDirectory(prefix="nasco_cec_") as directory:
        reference_aig = Path(directory) / "reference.aig"
        candidate_aig = Path(directory) / "candidate.aig"
        aag_to_aig(str(reference), str(reference_aig))
        aag_to_aig(str(candidate), str(candidate_aig))
        process = subprocess.run(
            [abc_path, "-c", f"cec {reference_aig} {candidate_aig}"],
            capture_output=True,
            text=True,
        )
    output = (process.stdout + process.stderr).lower()
    if process.returncode or "not equivalent" in output or "equivalent" not in output:
        raise AssertionError(process.stdout + process.stderr)


def main(argv: list[str] | None = None) -> int:
    wall_started = time.monotonic()
    args = _parser().parse_args(argv)
    table = read_truth_table(args.truth_table, truth_flip=not args.no_truth_flip)
    if args.symbolic_aag:
        initial = NandNetlist.read_aiger(args.symbolic_aag).prune()
        if (
            initial.num_inputs != table.num_inputs
            or initial.num_outputs != table.num_outputs
            or initial.evaluate_output_bitsets() != table.output_bitsets()
        ):
            raise ValueError("--symbolic-aag does not match the truth table")
        symbolic_source = str(Path(args.symbolic_aag).resolve())
    else:
        initial = shannon_initialize(table)
        symbolic_source = "shannon"
    baseline_depth, baseline_width = baseline_dimensions(initial)
    output_directory = Path(args.output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    symbolic_path = output_directory / "symbolic.aag"
    initial.write_aag(
        symbolic_path,
        "NASCO recursive Shannon symbolic initialization",
    )
    abc_required = args.resyn2 or args.exactification_backend in {"espresso", "auto"}
    abc_binary = args.abc_path or (find_abc() if abc_required else None)
    if abc_required and not abc_binary:
        raise FileNotFoundError(
            "resyn2/ABC exactification requires ABC; pass --abc-path"
        )
    if abc_binary and not args.abc_path:
        args.abc_path = str(abc_binary)

    search_history = None
    evaluated_runs: list[TrainingResult] = []
    if args.use_mcts:
        rollout_iterations = (
            args.mcts_iterations
            if args.mcts_iterations is not None
            else args.iterations
        )

        def evaluate(
            config: ArchitectureConfig,
            parent: ArchitectureEvaluation | None,
        ) -> ArchitectureEvaluation:
            parent_run = None if parent is None else parent.payload
            try:
                architecture_override = None
                if parent_run is not None:
                    architecture_override = apply_architecture_action(
                        parent_run.symbolic,
                        parent_run.level_assignment,
                        parent_run.fanin_rankings,
                        parent_run.gate_activities,
                        config.depth,
                        config.width,
                    )
                run = _train(
                    args,
                    table,
                    initial,
                    config,
                    rollout_iterations,
                    inherited_logits=(
                        None if parent_run is None else parent_run.logit_snapshot
                    ),
                    architecture_override=architecture_override,
                )
            except ValueError as error:
                if "cannot fit" not in str(error):
                    raise
                return ArchitectureEvaluation(
                    config=config,
                    discrete_errors=len(table.rows),
                    area=1e12,
                    delay=1e12,
                    valid=False,
                )
            evaluated_runs.append(run)
            area, delay = run.final_area, run.final_delay
            if args.resyn2:
                with tempfile.TemporaryDirectory(prefix="nasco_mcts_") as directory:
                    source = Path(directory) / "exact.aag"
                    optimized = Path(directory) / "exact_resyn2.aag"
                    run.exactification.netlist.write_aag(source)
                    _run_resyn2(source, optimized, str(abc_binary), quiet=True)
                    optimized_netlist = NandNetlist.read_aag(optimized)
                    if optimized_netlist.evaluate_all() != table.rows:
                        raise AssertionError("ABC resyn2 changed circuit function")
                    if args.mcts_objective == "adp":
                        optimized_cost = evaluate_mcnc(
                            optimized, str(abc_binary), args.genlib
                        )
                if args.mcts_objective == "aig":
                    area = optimized_netlist.area_delay()[0]
                    delay = 1.0
                else:
                    area = optimized_cost.normalized_area
                    delay = optimized_cost.normalized_delay
            elif args.mcts_objective == "aig":
                delay = 1.0
            return ArchitectureEvaluation(
                config=config,
                discrete_errors=run.discrete_error_rows,
                area=area,
                delay=delay,
                circuit=run.exactification.netlist,
                payload=run,
            )

        initial_config = ArchitectureConfig(
            depth=baseline_depth,
            width=baseline_width,
            block_size=6,
        )
        search = cumulative_mcts_search(
            initial_config,
            evaluate,
            rounds=args.mcts_rounds,
            max_depth=args.mcts_max_depth,
            exploration=args.exploration,
            mismatch_weight=args.mismatch_weight,
            hardware_weight=args.hardware_weight,
            scale_min=args.mcts_scale_min,
            scale_max=args.mcts_scale_max,
            seed=args.seed,
        )
        if search.best.payload is None:
            raise RuntimeError(
                "MCTS did not evaluate a feasible architecture; increase rounds "
                "or use a wider/deeper fixed configuration"
            )
        chosen = search.best.payload
        if rollout_iterations != args.iterations and not args.reuse_mcts_result:
            chosen = _train(
                args,
                table,
                chosen.discrete,
                search.best.config,
                args.iterations,
                inherited_logits=chosen.logit_snapshot,
                architecture_override=(
                    chosen.symbolic,
                    chosen.level_assignment,
                ),
            )
            evaluated_runs.append(chosen)
        search_history = [
            {
                "configuration": asdict(item.config),
                "discrete_errors": item.discrete_errors,
                "area": item.area,
                "delay": item.delay,
                "adp": item.adp,
            }
            for item in search.history
        ]
    else:
        config = ArchitectureConfig(
            depth=args.depth or baseline_depth,
            width=args.width or baseline_width,
            block_size=args.block_size,
        )
        chosen = _train(args, table, initial, config, args.iterations)
        evaluated_runs = [chosen]

    chosen.discrete.write_aag(
        output_directory / "discrete.aag", "NASCO circuit before exactification"
    )
    exact_path = output_directory / "exact.aag"
    chosen.exactification.netlist.write_aag(
        exact_path, "NASCO functionally exact circuit before ABC resyn2"
    )
    report = _result_dictionary(chosen)
    report["peak_cuda_allocated_bytes"] = max(
        run.peak_cuda_allocated_bytes for run in evaluated_runs
    )
    report["peak_cuda_reserved_bytes"] = max(
        run.peak_cuda_reserved_bytes for run in evaluated_runs
    )
    exported_exact = NandNetlist.read_aag(exact_path)
    if exported_exact.evaluate_all() != table.rows:
        raise AssertionError("exported exact AIG does not match the truth table")
    raw_nodes, raw_depth, _ = exported_exact.area_delay()
    report["exact_aig_nodes_before_resyn2"] = raw_nodes
    report["exact_aig_depth_before_resyn2"] = raw_depth
    report["truth_table"] = str(Path(args.truth_table).resolve())
    report["truth_flip"] = not args.no_truth_flip
    report["baseline_dimensions"] = {
        "depth": baseline_depth,
        "width": baseline_width,
    }
    report["shannon_initial_gates"] = initial.num_gates
    report["symbolic_source"] = symbolic_source
    if search_history is not None:
        report["mcts_history"] = search_history
        report["mcts"] = {
            "objective": args.mcts_objective,
            "evaluation_budget": args.mcts_rounds,
            "maximum_tree_depth": args.mcts_max_depth,
            "exploration": args.exploration,
            "mismatch_weight": args.mismatch_weight,
            "hardware_weight": args.hardware_weight,
            "scale_min": args.mcts_scale_min,
            "scale_max": args.mcts_scale_max,
        }

    if args.resyn2:
        optimized_path = output_directory / "exact_resyn2.aag"
        _run_resyn2(exact_path, optimized_path, str(abc_binary))
        optimized_netlist = NandNetlist.read_aag(optimized_path)
        if optimized_netlist.evaluate_all() != table.rows:
            raise AssertionError("ABC resyn2 changed circuit function")
        _run_cec(symbolic_path, optimized_path, str(abc_binary))
        optimized_area, optimized_delay, optimized_adp = optimized_netlist.area_delay()
        mcnc = evaluate_mcnc(optimized_path, str(abc_binary), args.genlib)
        report["resyn2_aag"] = str(optimized_path.resolve())
        report["resyn2_area_ands"] = optimized_area
        report["resyn2_delay_aig_levels"] = optimized_delay
        report["resyn2_adp"] = optimized_adp
        report["resyn2_error_rows"] = 0
        report["resyn2_error_bits"] = 0
        report["resyn2_functionally_exact"] = True
        report["cec_verified"] = True
        report["mcnc"] = {
            "genlib": str(Path(args.genlib).resolve()),
            "area": mcnc.area,
            "delay": mcnc.delay,
            "normalized_area": mcnc.normalized_area,
            "normalized_delay": mcnc.normalized_delay,
            "normalized_adp": mcnc.normalized_adp,
            "mapped_gate_count": mcnc.mapped_gate_count,
            "gate_counts": mcnc.gate_counts,
            "nand2_area": mcnc.nand2_area,
            "nand2_delay_fo1": mcnc.nand2_delay_fo1,
        }

    report_path = output_directory / "result.json"
    report["total_wall_seconds"] = time.monotonic() - wall_started
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Wrote {output_directory.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
