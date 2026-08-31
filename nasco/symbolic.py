"""Truth-table parsing and Shannon-decomposition symbolic initialization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .netlist import Literal, NandBuilder, NandNetlist


@dataclass(frozen=True)
class TruthTable:
    """Canonical input-order truth table.

    Rows are indexed by the unsigned value of the primary-input vector, with
    input 0 as the most-significant bit.  Each row stores all output bits.
    """

    num_inputs: int
    num_outputs: int
    rows: tuple[tuple[bool, ...], ...]

    def __post_init__(self) -> None:
        expected = 1 << self.num_inputs
        if len(self.rows) != expected:
            raise ValueError(f"expected {expected} rows, received {len(self.rows)}")
        if any(len(row) != self.num_outputs for row in self.rows):
            raise ValueError("truth-table output width is inconsistent")

    def input_bits(self, row_index: int) -> tuple[bool, ...]:
        return tuple(
            bool((row_index >> (self.num_inputs - bit - 1)) & 1)
            for bit in range(self.num_inputs)
        )

    def output_column(self, output_index: int) -> tuple[bool, ...]:
        return tuple(row[output_index] for row in self.rows)

    def output_bitsets(self) -> tuple[int, ...]:
        """Return output-major bitsets with canonical row indices as bits."""

        columns = [0] * self.num_outputs
        for row_index, row in enumerate(self.rows):
            bit = 1 << row_index
            for output_index, value in enumerate(row):
                if value:
                    columns[output_index] |= bit
        return tuple(columns)


def _parse_output_lines(path: Path) -> list[str]:
    lines = []
    with path.open("r", encoding="utf-8") as stream:
        for raw in stream:
            compact = "".join(raw.split())
            if compact:
                lines.append(compact)
    if not lines:
        raise ValueError(f"empty truth table: {path}")
    row_count = len(lines[0])
    if row_count < 2 or row_count & (row_count - 1):
        raise ValueError("truth-table row count must be a power of two")
    if any(len(line) != row_count for line in lines):
        raise ValueError("truth-table output lines have inconsistent lengths")
    if any(character not in "01" for line in lines for character in line):
        raise ValueError("truth table may contain only zero and one")
    return lines


def read_truth_table(path: str | Path, truth_flip: bool = True) -> TruthTable:
    """Read the output-major format used by the IWLS experiments.

    ``truth_flip=True`` exactly reproduces ``TruthTableDataset``: the standard
    binary input matrix is flipped along both its row and bit axes while labels
    remain in file order.  The returned object is normalized back into
    canonical unsigned input order.
    """

    path = Path(path)
    lines = _parse_output_lines(path)
    row_count = len(lines[0])
    num_inputs = row_count.bit_length() - 1
    rows: list[tuple[bool, ...] | None] = [None] * row_count
    for file_column in range(row_count):
        if truth_flip:
            source_index = row_count - 1 - file_column
            standard = format(source_index, f"0{num_inputs}b")
            input_string = standard[::-1]
        else:
            input_string = format(file_column, f"0{num_inputs}b")
        canonical_index = int(input_string, 2)
        rows[canonical_index] = tuple(line[file_column] == "1" for line in lines)
    if any(row is None for row in rows):
        raise AssertionError("input-order normalization did not cover all rows")
    return TruthTable(num_inputs, len(lines), tuple(row for row in rows if row is not None))


def shannon_initialize(
    table: TruthTable,
    validate: bool = True,
) -> NandNetlist:
    """Construct an exact NAND network using recursive Shannon expansion.

    Identical cofactors and identical NAND gates are shared. Each Shannon MUX
    is expressed with AND/OR/NOT and lowered through the paper's explicit NAND
    mapping rules.
    """

    def build(order: tuple[int, ...]) -> NandNetlist:
        builder = NandBuilder(table.num_inputs, structural_hash=True)
        cache: dict[tuple[int, bytes], Literal] = {}

        def ordered_column(output_index: int) -> bytes:
            values = bytearray(1 << table.num_inputs)
            for ordered_row in range(1 << table.num_inputs):
                canonical_row = 0
                for position, variable in enumerate(order):
                    value = (ordered_row >> (table.num_inputs - position - 1)) & 1
                    canonical_row |= value << (table.num_inputs - variable - 1)
                values[ordered_row] = int(table.rows[canonical_row][output_index])
            return bytes(values)

        def decompose(values: bytes, depth: int) -> Literal:
            ones = values.count(1)
            if ones == 0:
                return Literal.constant(False)
            if ones == len(values):
                return Literal.constant(True)
            if depth >= table.num_inputs:
                raise ValueError("non-constant cofactor after consuming all variables")
            midpoint = len(values) // 2
            when_false_values = values[:midpoint]
            when_true_values = values[midpoint:]
            false_ones = when_false_values.count(1)
            true_ones = ones - false_ones
            variable = order[depth]
            if false_ones == 0 and true_ones == len(when_true_values):
                return builder.input(variable)
            if false_ones == len(when_false_values) and true_ones == 0:
                return builder.not_(builder.input(variable))
            key = (depth, values)
            cached = cache.get(key)
            if cached is not None:
                return cached
            when_false = decompose(when_false_values, depth + 1)
            when_true = decompose(when_true_values, depth + 1)
            result = (
                when_false
                if when_false == when_true
                else builder.mux(
                    builder.input(variable),
                    when_true=when_true,
                    when_false=when_false,
                )
            )
            cache[key] = result
            return result

        outputs = [
            decompose(ordered_column(output_index), 0)
            for output_index in range(table.num_outputs)
        ]
        return builder.build(outputs).prune()

    influences = []
    for variable in range(table.num_inputs):
        difference_count = 0
        bit = 1 << (table.num_inputs - variable - 1)
        for row in range(1 << table.num_inputs):
            if row & bit:
                continue
            paired = row | bit
            difference_count += sum(
                table.rows[row][output] != table.rows[paired][output]
                for output in range(table.num_outputs)
            )
        influences.append(difference_count)
    order = tuple(
        sorted(range(table.num_inputs), key=lambda variable: (-influences[variable], variable))
    )
    evaluated: dict[tuple[int, ...], NandNetlist] = {order: build(order)}
    current = order
    for _ in range(table.num_inputs):
        best_order = current
        best_netlist = evaluated[current]
        for left in range(table.num_inputs):
            for right in range(left + 1, table.num_inputs):
                candidate = list(current)
                candidate[left], candidate[right] = candidate[right], candidate[left]
                candidate_order = tuple(candidate)
                if candidate_order not in evaluated:
                    evaluated[candidate_order] = build(candidate_order)
                candidate_netlist = evaluated[candidate_order]
                if candidate_netlist.num_gates < best_netlist.num_gates:
                    best_order = candidate_order
                    best_netlist = candidate_netlist
        if best_order == current:
            break
        current = best_order
    netlist = evaluated[current]
    if validate and netlist.evaluate_output_bitsets() != table.output_bitsets():
        raise AssertionError("symbolic initialization failed functional validation")
    return netlist
