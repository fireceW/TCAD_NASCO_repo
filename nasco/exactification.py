"""Counterexample-guided cube exactification with simulated annealing."""

from __future__ import annotations

import math
import random
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .netlist import Literal, NandBuilder, NandNetlist
from .symbolic import TruthTable


@dataclass(frozen=True, order=True)
class Cube:
    """A partial assignment represented by fixed-bit mask and value."""

    num_inputs: int
    mask: int
    value: int

    def __post_init__(self) -> None:
        limit = (1 << self.num_inputs) - 1
        if self.mask & ~limit or self.value & ~limit:
            raise ValueError("cube contains bits outside the input width")

    @property
    def literal_count(self) -> int:
        return bin(self.mask).count("1")

    def covers(self, assignment: int) -> bool:
        return (assignment & self.mask) == (self.value & self.mask)

    def pattern(self) -> str:
        characters = []
        for variable in range(self.num_inputs):
            bit = 1 << (self.num_inputs - variable - 1)
            if not self.mask & bit:
                characters.append("-")
            else:
                characters.append("1" if self.value & bit else "0")
        return "".join(characters)


@dataclass(frozen=True)
class OutputExactification:
    output_index: int
    error_rows: tuple[int, ...]
    selected_cubes: tuple[Cube, ...]
    candidate_count: int


@dataclass(frozen=True)
class ExactificationResult:
    netlist: NandNetlist
    errors_before: int
    errors_after: int
    patch_gates_added: int
    outputs: tuple[OutputExactification, ...]
    backend: str = "cube"


def _cube_is_valid(cube: Cube, error_rows: set[int]) -> bool:
    """A valid correction cube covers error rows exclusively."""

    full_mask = (1 << cube.num_inputs) - 1
    free_mask = full_mask ^ cube.mask
    fixed = cube.value & cube.mask
    subset = free_mask
    while True:
        if fixed | subset not in error_rows:
            return False
        if subset == 0:
            break
        subset = (subset - 1) & free_mask
    return True


def generate_candidate_cubes(
    num_inputs: int,
    error_rows: set[int],
    trials_per_error: int = 4,
    seed: int = 0,
) -> tuple[Cube, ...]:
    """Generalize full counterexamples by dropping validity-preserving literals."""

    if not error_rows:
        return tuple()
    random_source = random.Random(seed)
    full_mask = (1 << num_inputs) - 1
    candidates: set[Cube] = set()
    for error_row in sorted(error_rows):
        full_cube = Cube(num_inputs, full_mask, error_row)
        candidates.add(full_cube)
        for _ in range(max(1, trials_per_error)):
            cube = full_cube
            bit_positions = list(range(num_inputs))
            random_source.shuffle(bit_positions)
            for bit_position in bit_positions:
                bit = 1 << bit_position
                generalized = Cube(num_inputs, cube.mask & ~bit, cube.value & ~bit)
                if _cube_is_valid(generalized, error_rows):
                    cube = generalized
            candidates.add(cube)
    return tuple(sorted(candidates, key=lambda cube: (cube.literal_count, cube.mask, cube.value)))


def _coverage_mask(cube: Cube, ordered_errors: tuple[int, ...]) -> int:
    mask = 0
    for position, error_row in enumerate(ordered_errors):
        if cube.covers(error_row):
            mask |= 1 << position
    return mask


def select_cubes_simulated_annealing(
    candidates: tuple[Cube, ...],
    error_rows: set[int],
    iterations: int = 2000,
    seed: int = 0,
) -> tuple[Cube, ...]:
    """Select a low-literal cube cover using greedy seeding and annealing."""

    if not error_rows:
        return tuple()
    ordered_errors = tuple(sorted(error_rows))
    target_mask = (1 << len(ordered_errors)) - 1
    coverage = tuple(_coverage_mask(cube, ordered_errors) for cube in candidates)

    selected: set[int] = set()
    covered = 0
    while covered != target_mask:
        best_index = max(
            range(len(candidates)),
            key=lambda index: (
                (bin(coverage[index] & ~covered).count("1"))
                / max(1, candidates[index].literal_count),
                bin(coverage[index] & ~covered).count("1"),
                -candidates[index].literal_count,
            ),
        )
        gain = coverage[best_index] & ~covered
        if not gain:
            break
        selected.add(best_index)
        covered |= coverage[best_index]

    # Full cubes are guaranteed candidates, so complete any uncovered rows.
    for position, error_row in enumerate(ordered_errors):
        if covered & (1 << position):
            continue
        full_mask = (1 << candidates[0].num_inputs) - 1
        full_cube = Cube(candidates[0].num_inputs, full_mask, error_row)
        index = candidates.index(full_cube)
        selected.add(index)
        covered |= coverage[index]

    uncovered_penalty = max(32.0, 4.0 * candidates[0].num_inputs)

    def energy(indices: set[int]) -> float:
        union = 0
        literal_cost = 0
        for index in indices:
            union |= coverage[index]
            literal_cost += candidates[index].literal_count
        uncovered = bin(target_mask & ~union).count("1")
        return literal_cost + uncovered_penalty * uncovered

    random_source = random.Random(seed)
    state = set(selected)
    state_energy = energy(state)
    best = set(state)
    best_energy = state_energy
    steps = max(0, int(iterations))
    for step in range(steps):
        fraction = step / max(1, steps - 1)
        temperature = 5.0 * ((0.02 / 5.0) ** fraction)
        proposal = set(state)
        index = random_source.randrange(len(candidates))
        if index in proposal:
            proposal.remove(index)
        else:
            proposal.add(index)
        proposal_energy = energy(proposal)
        delta = proposal_energy - state_energy
        if delta <= 0 or random_source.random() < math.exp(-delta / temperature):
            state = proposal
            state_energy = proposal_energy
            if state_energy < best_energy:
                best = set(state)
                best_energy = state_energy

    # The best state should cover all errors; append full cubes defensively.
    best_covered = 0
    for index in best:
        best_covered |= coverage[index]
    for position, error_row in enumerate(ordered_errors):
        if best_covered & (1 << position):
            continue
        full_mask = (1 << candidates[0].num_inputs) - 1
        full_cube = Cube(candidates[0].num_inputs, full_mask, error_row)
        index = candidates.index(full_cube)
        best.add(index)
        best_covered |= coverage[index]
    return tuple(sorted((candidates[index] for index in best)))


def select_joint_multioutput_cover(
    candidates_by_output: tuple[tuple[Cube, ...], ...],
    errors_by_output: tuple[set[int], ...],
    iterations: int = 2000,
    seed: int = 0,
) -> dict[Cube, set[int]]:
    assignments = tuple(
        (cube, output_index)
        for output_index, candidates in enumerate(candidates_by_output)
        for cube in candidates
    )
    ordered_errors = tuple(tuple(sorted(errors)) for errors in errors_by_output)
    target_masks = tuple((1 << len(errors)) - 1 for errors in ordered_errors)
    coverage = tuple(
        _coverage_mask(cube, ordered_errors[output_index])
        for cube, output_index in assignments
    )

    def covered_by(indices: set[int]) -> list[int]:
        covered = [0] * len(errors_by_output)
        for index in indices:
            covered[assignments[index][1]] |= coverage[index]
        return covered

    selected: set[int] = set()
    covered = covered_by(selected)
    while any(
        covered[output] != target_masks[output]
        for output in range(len(target_masks))
    ):
        used_cubes = {assignments[index][0] for index in selected}
        best = None
        for index, (cube, output_index) in enumerate(assignments):
            gain = bin(coverage[index] & ~covered[output_index]).count("1")
            if not gain:
                continue
            incremental = 1.0 + (0.0 if cube in used_cubes else cube.literal_count)
            key = (gain / max(incremental, 1e-9), gain, -incremental, -index)
            if best is None or key > best[0]:
                best = (key, index)
        if best is None:
            break
        selected.add(best[1])
        covered = covered_by(selected)

    first_candidate = next(
        cube for candidates in candidates_by_output for cube in candidates
    )
    penalty = max(32.0, 4.0 * first_candidate.num_inputs)

    def energy(indices: set[int]) -> float:
        covered_masks = covered_by(indices)
        unique_cubes = {assignments[index][0] for index in indices}
        uncovered = sum(
            bin(target_masks[output] & ~covered_masks[output]).count("1")
            for output in range(len(target_masks))
        )
        return (
            sum(cube.literal_count for cube in unique_cubes)
            + len(indices)
            + penalty * uncovered
        )

    random_source = random.Random(seed)
    state = set(selected)
    state_energy = energy(state)
    best_state = set(state)
    best_energy = state_energy
    steps = max(0, int(iterations))
    for step in range(steps):
        fraction = step / max(1, steps - 1)
        temperature = 5.0 * ((0.02 / 5.0) ** fraction)
        proposal = set(state)
        index = random_source.randrange(len(assignments))
        if index in proposal:
            proposal.remove(index)
        else:
            proposal.add(index)
        proposal_energy = energy(proposal)
        delta = proposal_energy - state_energy
        if delta <= 0 or random_source.random() < math.exp(-delta / temperature):
            state = proposal
            state_energy = proposal_energy
            if state_energy < best_energy:
                best_state = set(state)
                best_energy = state_energy

    covered = covered_by(best_state)
    for output_index, errors in enumerate(ordered_errors):
        for position, error_row in enumerate(errors):
            if covered[output_index] & (1 << position):
                continue
            full_mask = (1 << candidates_by_output[output_index][0].num_inputs) - 1
            full_cube = Cube(
                candidates_by_output[output_index][0].num_inputs,
                full_mask,
                error_row,
            )
            index = assignments.index((full_cube, output_index))
            best_state.add(index)
            covered[output_index] |= coverage[index]

    selected_by_cube: dict[Cube, set[int]] = {}
    for index in best_state:
        cube, output_index = assignments[index]
        selected_by_cube.setdefault(cube, set()).add(output_index)
    return selected_by_cube


def select_cubes_simulated_annealing_improved(
    candidates: tuple[Cube, ...],
    error_rows: set[int],
    iterations: int = 2000,
    seed: int = 0,
    cube_weight: float = 2.0,
    literal_weight: float = 1.0,
    restarts: int = 4,
) -> tuple[Cube, ...]:
    """Select a legal cover with multi-start add/delete/swap annealing.

    The original selector optimized only the sum of literal counts.  This
    variant includes an explicit detector/cube cost, uses several greedy
    seeds, and performs replacement and redundancy-pruning moves.  It remains
    a residual-cover heuristic: functional legality is enforced by the
    candidate pool and uncovered errors are repaired with full cubes.
    """

    if not error_rows:
        return tuple()
    ordered_errors = tuple(sorted(error_rows))
    target_mask = (1 << len(ordered_errors)) - 1
    coverage = tuple(_coverage_mask(cube, ordered_errors) for cube in candidates)
    if not candidates:
        raise ValueError("non-empty error set requires candidate cubes")

    def cost(index: int) -> float:
        return cube_weight + literal_weight * candidates[index].literal_count

    def union(indices: set[int]) -> int:
        result = 0
        for index in indices:
            result |= coverage[index]
        return result

    def greedy(mode: str) -> set[int]:
        selected: set[int] = set()
        covered = 0
        while covered != target_mask:
            best = None
            for index, mask in enumerate(coverage):
                gain = bin(mask & ~covered).count("1")
                if not gain:
                    continue
                if mode == "gain":
                    key = (gain, -cost(index), -index)
                elif mode == "literal":
                    key = (gain / max(1e-9, cost(index)), gain, -cost(index), -index)
                else:
                    key = (gain / max(1e-9, cost(index)), gain, -candidates[index].literal_count, -index)
                if best is None or key > best[0]:
                    best = (key, index)
            if best is None:
                break
            selected.add(best[1])
            covered |= coverage[best[1]]
        return selected

    def repair(indices: set[int]) -> set[int]:
        """Delete cubes that are redundant while preserving full coverage."""

        state = set(indices)
        order = sorted(state, key=lambda index: (cost(index), index), reverse=True)
        for index in order:
            if index not in state:
                continue
            trial = state - {index}
            if union(trial) == target_mask:
                state = trial
        return state

    uncovered_penalty = max(64.0, 8.0 * candidates[0].num_inputs)

    def energy(indices: set[int]) -> float:
        covered = union(indices)
        uncovered = bin(target_mask & ~covered).count("1")
        return sum(cost(index) for index in indices) + uncovered_penalty * uncovered

    random_source = random.Random(seed)
    best: set[int] | None = None
    best_energy = float("inf")
    restart_count = max(1, int(restarts))
    steps_per_restart = max(1, int(iterations) // restart_count)
    modes = ("literal", "gain", "ratio", "literal")
    for restart in range(restart_count):
        state = greedy(modes[restart % len(modes)])
        state = repair(state)
        state_energy = energy(state)
        if state_energy < best_energy:
            best, best_energy = set(state), state_energy
        for step in range(steps_per_restart):
            fraction = step / max(1, steps_per_restart - 1)
            temperature = 6.0 * ((0.03 / 6.0) ** fraction)
            proposal = set(state)
            move = random_source.random()
            if move < 0.30 and proposal:
                proposal.remove(random_source.choice(tuple(proposal)))
            elif move < 0.65:
                proposal.add(random_source.randrange(len(candidates)))
            elif proposal:
                proposal.remove(random_source.choice(tuple(proposal)))
                proposal.add(random_source.randrange(len(candidates)))
            else:
                proposal.add(random_source.randrange(len(candidates)))
            proposal_energy = energy(proposal)
            delta = proposal_energy - state_energy
            if delta <= 0 or random_source.random() < math.exp(-delta / temperature):
                state, state_energy = proposal, proposal_energy
                if state_energy < best_energy:
                    best, best_energy = set(state), state_energy

    assert best is not None
    best = repair(best)
    covered = union(best)
    for position, error_row in enumerate(ordered_errors):
        if covered & (1 << position):
            continue
        full_mask = (1 << candidates[0].num_inputs) - 1
        full_cube = Cube(candidates[0].num_inputs, full_mask, error_row)
        index = candidates.index(full_cube)
        best.add(index)
        covered |= coverage[index]
    return tuple(sorted((candidates[index] for index in best)))


def _cube_to_nand(builder: NandBuilder, cube: Cube) -> Literal:
    terms = []
    for variable in range(cube.num_inputs):
        bit = 1 << (cube.num_inputs - variable - 1)
        if not cube.mask & bit:
            continue
        signal = builder.input(variable)
        if not cube.value & bit:
            signal = builder.not_(signal)
        terms.append(signal)
    if not terms:
        return Literal.constant(True)
    result = terms[0]
    for term in terms[1:]:
        result = builder.and_(result, term)
    return result


def _cubes_to_correction(builder: NandBuilder, cubes: tuple[Cube, ...]) -> Literal:
    if not cubes:
        return Literal.constant(False)
    terms = [_cube_to_nand(builder, cube) for cube in cubes]
    result = terms[0]
    for term in terms[1:]:
        result = builder.or_(result, term)
    return result


def _write_residual_pla(
    path: Path,
    differences: tuple[int, ...],
    num_inputs: int,
) -> None:
    """Write a fully specified multi-output residual PLA."""

    row_count = 1 << num_inputs
    with path.open("w", encoding="ascii") as stream:
        stream.write(f".i {num_inputs}\n.o {len(differences)}\n.type fr\n")
        for row in range(row_count):
            inputs = format(row, f"0{num_inputs}b")
            outputs = "".join(
                "1" if (difference >> row) & 1 else "0"
                for difference in differences
            )
            stream.write(f"{inputs} {outputs}\n")
        stream.write(".e\n")


def _merge_correction(
    base: NandNetlist,
    correction: NandNetlist,
) -> NandNetlist:
    if (base.num_inputs, base.num_outputs) != (
        correction.num_inputs,
        correction.num_outputs,
    ):
        raise ValueError("base and correction dimensions differ")
    builder = NandBuilder.from_netlist(base)
    mapped = {index: builder.input(index) for index in range(base.num_inputs)}

    def remap(signal: Literal) -> Literal:
        if signal.node is None:
            return signal
        value = mapped[signal.node]
        return ~value if signal.inverted else value

    for index, gate in enumerate(correction.gates):
        mapped[correction.gate_node(index)] = builder.nand(
            remap(gate.left), remap(gate.right)
        )
    outputs = [
        builder.xor(base.outputs[index], remap(correction.outputs[index]))
        for index in range(base.num_outputs)
    ]
    return builder.build(outputs).prune()


def exactify_espresso(
    netlist: NandNetlist,
    table: TruthTable,
    abc_path: str | Path,
    timeout_seconds: int = 3600,
) -> ExactificationResult:
    """Synthesize a large residual relation with ABC's Espresso command."""

    predictions = netlist.evaluate_output_bitsets()
    targets = table.output_bitsets()
    differences = tuple(
        prediction ^ target for prediction, target in zip(predictions, targets)
    )
    union = 0
    for difference in differences:
        union |= difference
    errors_before = bin(union).count("1")
    if not errors_before:
        return ExactificationResult(
            netlist=netlist.prune(),
            errors_before=0,
            errors_after=0,
            patch_gates_added=0,
            outputs=tuple(),
            backend="espresso",
        )

    with tempfile.TemporaryDirectory(prefix="nasco_residual_") as directory:
        directory_path = Path(directory)
        pla_path = directory_path / "residual.pla"
        correction_path = directory_path / "correction.aig"
        _write_residual_pla(pla_path, differences, table.num_inputs)
        script = (
            f"read_pla {pla_path}; espresso; strash; dc2; "
            f"write_aiger {correction_path}"
        )
        process = subprocess.run(
            [str(abc_path), "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        if process.returncode or not correction_path.is_file():
            detail = process.stderr or process.stdout or "no correction AIG produced"
            raise RuntimeError(f"ABC residual exactification failed: {detail}")
        correction = NandNetlist.read_aiger(correction_path)

    base = netlist.prune()
    final_netlist = _merge_correction(base, correction)
    final_union = 0
    for prediction, target in zip(
        final_netlist.evaluate_output_bitsets(), targets
    ):
        final_union |= prediction ^ target
    errors_after = bin(final_union).count("1")
    if errors_after:
        raise AssertionError(
            f"Espresso exactification left {errors_after} mismatched rows"
        )
    return ExactificationResult(
        netlist=final_netlist,
        errors_before=errors_before,
        errors_after=0,
        patch_gates_added=max(0, final_netlist.num_gates - base.num_gates),
        outputs=tuple(),
        backend="espresso",
    )


def exactify(
    netlist: NandNetlist,
    table: TruthTable,
    trials_per_error: int = 4,
    anneal_iterations: int = 2000,
    seed: int = 0,
    backend: str = "cube",
    abc_path: str | Path | None = None,
    espresso_threshold: int = 2048,
    joint_multioutput: bool = True,
) -> ExactificationResult:
    """Patch every residual output mismatch and return a validated exact netlist."""

    if netlist.num_inputs != table.num_inputs or netlist.num_outputs != table.num_outputs:
        raise ValueError("netlist and truth-table dimensions differ")
    if backend not in {"cube", "espresso", "auto"}:
        raise ValueError(f"unsupported exactification backend: {backend}")
    predictions = netlist.evaluate_output_bitsets()
    targets = table.output_bitsets()
    maximum_output_errors = max(
        (bin(prediction ^ target).count("1")
         for prediction, target in zip(predictions, targets)),
        default=0,
    )
    use_espresso = backend == "espresso" or (
        backend == "auto" and maximum_output_errors > espresso_threshold
    )
    if use_espresso:
        if abc_path is None:
            raise ValueError("Espresso exactification requires abc_path")
        return exactify_espresso(netlist, table, abc_path)
    errors_by_output = []
    candidates_by_output = []
    for output_index in range(table.num_outputs):
        difference = predictions[output_index] ^ targets[output_index]
        errors = set()
        while difference:
            least_bit = difference & -difference
            errors.add(least_bit.bit_length() - 1)
            difference ^= least_bit
        errors_by_output.append(errors)
        candidates = generate_candidate_cubes(
            table.num_inputs,
            errors,
            trials_per_error=trials_per_error,
            seed=seed + output_index,
        )
        candidates_by_output.append(candidates)

    if joint_multioutput and any(errors_by_output):
        selected_by_cube = select_joint_multioutput_cover(
            tuple(candidates_by_output),
            tuple(errors_by_output),
            iterations=anneal_iterations,
            seed=seed,
        )
        selected_by_output = [set() for _ in range(table.num_outputs)]
        for cube, outputs in selected_by_cube.items():
            for output_index in outputs:
                selected_by_output[output_index].add(cube)
    else:
        selected_by_output = [
            set(
                select_cubes_simulated_annealing(
                    candidates,
                    errors,
                    iterations=anneal_iterations,
                    seed=seed + output_index,
                )
            )
            for output_index, (candidates, errors) in enumerate(
                zip(candidates_by_output, errors_by_output)
            )
        ]

    builder = NandBuilder.from_netlist(netlist)
    patched_outputs = list(netlist.outputs)
    cube_literals = {
        cube: _cube_to_nand(builder, cube)
        for cube in sorted(set().union(*selected_by_output))
    }
    output_reports = []
    for output_index in range(table.num_outputs):
        selected = tuple(sorted(selected_by_output[output_index]))
        if selected:
            terms = [cube_literals[cube] for cube in selected]
            correction = terms[0]
            for term in terms[1:]:
                correction = builder.or_(correction, term)
            patched_outputs[output_index] = builder.xor(
                patched_outputs[output_index], correction
            )
        output_reports.append(
            OutputExactification(
                output_index=output_index,
                error_rows=tuple(sorted(errors_by_output[output_index])),
                selected_cubes=selected,
                candidate_count=len(candidates_by_output[output_index]),
            )
        )

    final_netlist = builder.build(patched_outputs).prune()
    final_predictions = final_netlist.evaluate_output_bitsets()
    error_rows = 0
    for prediction, target in zip(final_predictions, targets):
        error_rows |= prediction ^ target
    errors_after = bin(error_rows).count("1")
    if errors_after:
        raise AssertionError(f"exactification left {errors_after} mismatched rows")
    return ExactificationResult(
        netlist=final_netlist,
        errors_before=len(set().union(*errors_by_output)),
        errors_after=errors_after,
        patch_gates_added=max(0, final_netlist.num_gates - netlist.prune().num_gates),
        outputs=tuple(output_reports),
        backend="cube",
    )
