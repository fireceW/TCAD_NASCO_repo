"""End-to-end paper-aligned NASCO synthesis pipeline."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import numpy as np
import torch

from .blocks import (
    build_block_sparse_structure,
    schedule_to_architecture,
)
from .exactification import ExactificationResult, exactify
from .model import PaperNASCOCircuit
from .netlist import NandNetlist
from .search import ArchitectureConfig
from .symbolic import TruthTable


@dataclass(frozen=True)
class TrainingResult:
    config: ArchitectureConfig
    symbolic: NandNetlist
    discrete: NandNetlist
    exactification: ExactificationResult
    discrete_error_rows: int
    discrete_error_bits: int
    accuracy: float
    final_area: int
    final_delay: int
    final_adp: int
    trained_iterations: int
    selected_iteration: int
    training_samples_seen: int
    equivalent_dataset_passes: float
    logical_batch_size: int
    microbatch_size: int
    final_loss: float
    training_seconds: float
    exactification_seconds: float
    parameter_count: int
    logit_snapshot: dict[tuple[bytes, int, int, bytes], float]
    level_assignment: dict[int, int]
    fanin_rankings: tuple[tuple[tuple[int | None, ...], ...], ...]
    gate_activities: tuple[float, ...]
    peak_cuda_allocated_bytes: int
    peak_cuda_reserved_bytes: int


def baseline_dimensions(netlist: NandNetlist) -> tuple[int, int]:
    levels = netlist.levels()
    depth = max(levels.values(), default=1)
    width = max(
        (
            sum(
                1
                for gate_index in range(netlist.num_gates)
                if levels[netlist.gate_node(gate_index)] == level
            )
            for level in range(1, depth + 1)
        ),
        default=1,
    )
    return max(1, depth), max(1, width)


def _truth_tensors(table: TruthTable, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = torch.tensor(
        [table.input_bits(row) for row in range(len(table.rows))],
        dtype=torch.float32,
        device=device,
    )
    outputs = torch.tensor(table.rows, dtype=torch.float32, device=device)
    return inputs, outputs


def _mismatch_counts(netlist: NandNetlist, table: TruthTable) -> tuple[int, int]:
    row_mismatches = 0
    bit_errors = 0
    for prediction, target in zip(
        netlist.evaluate_output_bitsets(), table.output_bitsets()
    ):
        difference = prediction ^ target
        row_mismatches |= difference
        bit_errors += bin(difference).count("1")
    return bin(row_mismatches).count("1"), bit_errors


def train_configuration(
    table: TruthTable,
    symbolic: NandNetlist,
    config: ArchitectureConfig,
    iterations: int = 50_000,
    learning_rate: float = 0.001,
    beta: float = 1.0,
    tau_start: float = 0.9,
    tau_end: float = 0.1,
    batch_size: int | None = 1_024,
    microbatch_size: int | None = 128,
    anneal_iterations: int = 2_000,
    exactification_backend: str = "cube",
    exactification_abc_path: str | None = None,
    espresso_threshold: int = 2_048,
    device: str | None = None,
    seed: int = 0,
    safe_checkpoint_interval: int = 0,
    beta_warmup_iterations: int = 0,
    gradient_clip_norm: float | None = None,
    straight_through: bool = False,
    initialization_strength: float = 6.0,
    inherited_logits: dict[tuple[bytes, int, int, bytes], float] | None = None,
    architecture_override: tuple[NandNetlist, dict[int, int]] | None = None,
) -> TrainingResult:
    if iterations < 0:
        raise ValueError("iterations cannot be negative")
    if learning_rate <= 0 or beta < 0:
        raise ValueError("learning rate must be positive and beta non-negative")
    if safe_checkpoint_interval < 0 or beta_warmup_iterations < 0:
        raise ValueError("checkpoint interval and beta warmup must be non-negative")
    if gradient_clip_norm is not None and gradient_clip_norm <= 0:
        raise ValueError("gradient clip norm must be positive")
    if initialization_strength <= 0:
        raise ValueError("initialization strength must be positive")
    if config.connection_organization != "cut_boundary":
        raise ValueError(
            f"unsupported connection organization: {config.connection_organization}"
        )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    selected_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    track_cuda = selected_device.type == "cuda"
    if track_cuda:
        torch.cuda.synchronize(selected_device)
        torch.cuda.reset_peak_memory_stats(selected_device)

    if architecture_override is None:
        architecture, level_assignment = schedule_to_architecture(
            symbolic, config.depth, config.width
        )
    else:
        architecture, level_assignment = architecture_override
        if architecture.num_gates != config.depth * config.width:
            raise ValueError("architecture override has the wrong capacity")
    structure = build_block_sparse_structure(
        architecture,
        block_size=config.block_size,
        level_assignment=level_assignment,
    )
    model = PaperNASCOCircuit(
        architecture,
        structure,
        tau=tau_start,
        initialization_strength=initialization_strength,
    ).to(selected_device)
    if inherited_logits is not None:
        model.load_compatible_logits(inherited_logits)
    inputs, targets = _truth_tensors(table, selected_device)
    row_count = inputs.shape[0]
    effective_batch_size = row_count if batch_size is None else min(row_count, batch_size)
    if effective_batch_size < 1:
        raise ValueError("batch size must be positive")
    effective_microbatch_size = (
        effective_batch_size
        if microbatch_size is None
        else min(effective_batch_size, microbatch_size)
    )
    if effective_microbatch_size < 1:
        raise ValueError("microbatch size must be positive")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    final_loss = float("nan")
    started = time.monotonic()

    best_discrete = None
    best_discrete_key = None
    selected_iteration = iterations

    def consider_checkpoint(iteration: int) -> None:
        nonlocal best_discrete, best_discrete_key, selected_iteration
        candidate = model.discretize()
        error_rows, _ = _mismatch_counts(candidate, table)
        nodes, depth, _ = candidate.area_delay()
        key = (error_rows, nodes, depth)
        if best_discrete_key is None or key < best_discrete_key:
            best_discrete = candidate
            best_discrete_key = key
            selected_iteration = iteration

    # The symbolic initialization is exact. Safe mode keeps it as an incumbent,
    # so optimization can never replace it with a less accurate circuit.
    if safe_checkpoint_interval:
        consider_checkpoint(0)

    # The historical NASCO/T-Net experiment counts optimizer updates, not full
    # dataset passes.  Its default batch-size exponent was 10 (1024 rows).
    # Keep a shuffled permutation until it is exhausted, matching the legacy
    # DataLoader while avoiding a misleading 50,000 full-table epochs.
    permutation = torch.randperm(row_count, device=selected_device)
    permutation_offset = 0
    samples_seen = 0
    for iteration in range(1, iterations + 1):
        fraction = (iteration - 1) / max(1, iterations - 1)
        model.tau = tau_start + fraction * (tau_end - tau_start)
        model.train()
        if permutation_offset >= row_count:
            permutation = torch.randperm(row_count, device=selected_device)
            permutation_offset = 0
        indices = permutation[
            permutation_offset : permutation_offset + effective_batch_size
        ]
        permutation_offset += int(indices.numel())
        samples_seen += int(indices.numel())
        optimizer.zero_grad(set_to_none=True)
        functional_sum_value = 0.0
        correct_rows = 0
        for micro_start in range(0, int(indices.numel()), effective_microbatch_size):
            micro_indices = indices[micro_start : micro_start + effective_microbatch_size]
            micro_targets = targets[micro_indices]
            predictions = model(
                inputs[micro_indices],
                hard=False,
                straight_through=straight_through,
            )
            current_sum = (predictions - micro_targets).pow(2).sum()
            (current_sum / indices.shape[0]).backward()
            functional_sum_value += float(current_sum.detach().item())
            correct_rows += int(
                torch.all(
                    (predictions.detach() >= 0.5) == (micro_targets >= 0.5),
                    dim=1,
                ).sum().item()
            )
        hardware_loss = model.effective_node_count()
        if beta_warmup_iterations:
            beta_scale = min(1.0, iteration / beta_warmup_iterations)
        else:
            beta_scale = 1.0
        functional_mean = functional_sum_value / indices.shape[0]
        accuracy_scale = min(
            1.0,
            max(0.0, (correct_rows / indices.shape[0] - 0.95) / 0.04),
        )
        hardware_scale = (
            beta
            * beta_scale
            * accuracy_scale
            * functional_mean
            / (float(hardware_loss.detach().item()) + 1e-8)
        )
        hardware_term = hardware_scale * hardware_loss
        hardware_term.backward()
        if gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        optimizer.step()
        final_loss = float(
            functional_mean + hardware_term.detach().item()
        )
        if safe_checkpoint_interval and (
            iteration % safe_checkpoint_interval == 0 or iteration == iterations
        ):
            consider_checkpoint(iteration)

    elapsed = time.monotonic() - started
    model.eval()
    discrete = best_discrete if best_discrete is not None else model.discretize()
    discrete_error_rows, discrete_error_bits = _mismatch_counts(discrete, table)
    # Section VI-A defines accuracy over complete input assignments: a row is
    # correct only when every output bit matches.
    accuracy = 1.0 - discrete_error_rows / len(table.rows)
    exactification_started = time.monotonic()
    exact_result = exactify(
        discrete,
        table,
        anneal_iterations=anneal_iterations,
        seed=seed,
        backend=exactification_backend,
        abc_path=exactification_abc_path,
        espresso_threshold=espresso_threshold,
    )
    exactification_seconds = time.monotonic() - exactification_started
    final_area, final_delay, final_adp = exact_result.netlist.area_delay()
    if track_cuda:
        torch.cuda.synchronize(selected_device)
        peak_cuda_allocated_bytes = torch.cuda.max_memory_allocated(selected_device)
        peak_cuda_reserved_bytes = torch.cuda.max_memory_reserved(selected_device)
    else:
        peak_cuda_allocated_bytes = 0
        peak_cuda_reserved_bytes = 0
    return TrainingResult(
        config=config,
        symbolic=architecture,
        discrete=discrete,
        exactification=exact_result,
        discrete_error_rows=discrete_error_rows,
        discrete_error_bits=discrete_error_bits,
        accuracy=accuracy,
        final_area=final_area,
        final_delay=final_delay,
        final_adp=final_adp,
        trained_iterations=iterations,
        selected_iteration=selected_iteration,
        training_samples_seen=samples_seen,
        equivalent_dataset_passes=samples_seen / row_count,
        logical_batch_size=effective_batch_size,
        microbatch_size=effective_microbatch_size,
        final_loss=final_loss,
        training_seconds=elapsed,
        exactification_seconds=exactification_seconds,
        parameter_count=structure.parameter_count,
        logit_snapshot=model.export_logit_snapshot(),
        level_assignment=dict(level_assignment),
        fanin_rankings=model.export_fanin_rankings(),
        gate_activities=model.export_gate_activities(),
        peak_cuda_allocated_bytes=peak_cuda_allocated_bytes,
        peak_cuda_reserved_bytes=peak_cuda_reserved_bytes,
    )
