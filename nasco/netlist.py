"""NAND-netlist representation with AIGER import/export support."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Literal:
    """A signal in a NAND network.

    ``node=None`` denotes constant zero.  ``inverted`` complements the signal,
    so ``Literal(None, True)`` is constant one.
    """

    node: int | None
    inverted: bool = False

    def __invert__(self) -> "Literal":
        return Literal(self.node, not self.inverted)

    @classmethod
    def constant(cls, value: bool | int) -> "Literal":
        return cls(None, bool(value))


@dataclass(frozen=True)
class NandGate:
    left: Literal
    right: Literal


class NandNetlist:
    """Topologically ordered two-input NAND network."""

    def __init__(
        self,
        num_inputs: int,
        gates: Sequence[NandGate] | None = None,
        outputs: Sequence[Literal] | None = None,
    ) -> None:
        if num_inputs < 1:
            raise ValueError("a NAND network requires at least one input")
        self.num_inputs = int(num_inputs)
        self.gates = list(gates or [])
        self.outputs = list(outputs or [])
        self.validate()

    @property
    def num_gates(self) -> int:
        return len(self.gates)

    @property
    def num_outputs(self) -> int:
        return len(self.outputs)

    def gate_node(self, gate_index: int) -> int:
        return self.num_inputs + gate_index

    def gate_index(self, node: int) -> int:
        return node - self.num_inputs

    def validate(self) -> None:
        for gate_index, gate in enumerate(self.gates):
            node = self.gate_node(gate_index)
            for literal in (gate.left, gate.right):
                if literal.node is not None and not 0 <= literal.node < node:
                    raise ValueError(
                        f"gate {node} has non-topological fanin {literal.node}"
                    )
        limit = self.num_inputs + len(self.gates)
        for literal in self.outputs:
            if literal.node is not None and not 0 <= literal.node < limit:
                raise ValueError(f"output references unknown node {literal.node}")

    @staticmethod
    def _literal_value(literal: Literal, values: Sequence[bool]) -> bool:
        value = False if literal.node is None else bool(values[literal.node])
        return not value if literal.inverted else value

    def evaluate(self, inputs: Sequence[bool | int]) -> tuple[bool, ...]:
        if len(inputs) != self.num_inputs:
            raise ValueError(
                f"expected {self.num_inputs} inputs, received {len(inputs)}"
            )
        values = [bool(value) for value in inputs]
        for gate in self.gates:
            left = self._literal_value(gate.left, values)
            right = self._literal_value(gate.right, values)
            values.append(not (left and right))
        return tuple(self._literal_value(output, values) for output in self.outputs)

    def evaluate_all(self) -> tuple[tuple[bool, ...], ...]:
        columns = self.evaluate_output_bitsets()
        return tuple(
            tuple(bool((column >> row_index) & 1) for column in columns)
            for row_index in range(1 << self.num_inputs)
        )

    def evaluate_output_bitsets(self) -> tuple[int, ...]:
        """Evaluate every assignment in parallel using Python integer bits.

        Bit ``r`` represents canonical truth-table row ``r``.  This is exactly
        equivalent to :meth:`evaluate_all`, but avoids interpreting every gate
        separately for all 2^n assignments.
        """

        row_count = 1 << self.num_inputs
        all_rows_mask = (1 << row_count) - 1

        def input_column(variable: int) -> int:
            shift = self.num_inputs - variable - 1
            block = 1 << shift
            if row_count < 8:
                return sum(
                    ((row >> shift) & 1) << row for row in range(row_count)
                )
            if block < 8:
                byte = sum(((row >> shift) & 1) << row for row in range(8))
                raw = bytes((byte,)) * (row_count // 8)
            else:
                half = block // 8
                raw = (bytes(half) + bytes((255,)) * half) * (
                    row_count // (2 * block)
                )
            return int.from_bytes(raw, "little")

        values = [input_column(variable) for variable in range(self.num_inputs)]

        def literal_value(literal: Literal) -> int:
            value = 0 if literal.node is None else values[literal.node]
            return all_rows_mask ^ value if literal.inverted else value

        for gate in self.gates:
            values.append(
                all_rows_mask
                ^ (literal_value(gate.left) & literal_value(gate.right))
            )
        return tuple(literal_value(output) for output in self.outputs)

    def levels(self) -> dict[int, int]:
        levels = {node: 0 for node in range(self.num_inputs)}
        for gate_index, gate in enumerate(self.gates):
            node = self.gate_node(gate_index)
            fanin_levels = [
                0 if literal.node is None else levels[literal.node]
                for literal in (gate.left, gate.right)
            ]
            levels[node] = 1 + max(fanin_levels)
        return levels

    def area_delay(self) -> tuple[int, int, int]:
        """Return connected NAND count, NAND depth, and structural ADP."""

        connected = self.connected_gate_nodes()
        levels = self.levels()
        depth = max((levels[node] for node in connected), default=0)
        area = len(connected)
        return area, depth, area * depth

    def connected_gate_nodes(self) -> set[int]:
        connected: set[int] = set()

        def visit(literal: Literal) -> None:
            node = literal.node
            if node is None or node < self.num_inputs or node in connected:
                return
            connected.add(node)
            gate = self.gates[self.gate_index(node)]
            visit(gate.left)
            visit(gate.right)

        for output in self.outputs:
            visit(output)
        return connected

    def prune(self) -> "NandNetlist":
        connected = self.connected_gate_nodes()
        builder = NandBuilder(self.num_inputs, structural_hash=False)
        node_map = {node: Literal(node) for node in range(self.num_inputs)}

        def remap(literal: Literal) -> Literal:
            if literal.node is None:
                return literal
            mapped = node_map[literal.node]
            return ~mapped if literal.inverted else mapped

        for gate_index, gate in enumerate(self.gates):
            old_node = self.gate_node(gate_index)
            if old_node not in connected:
                continue
            node_map[old_node] = builder.nand(remap(gate.left), remap(gate.right))
        builder.outputs = [remap(output) for output in self.outputs]
        return builder.build()

    def materialize_inversions(self) -> "NandNetlist":
        """Replace complemented edges with explicit two-input NAND inverters."""

        builder = NandBuilder(self.num_inputs, structural_hash=True)
        node_map = {
            node: builder.input(node) for node in range(self.num_inputs)
        }
        constant_zero = Literal.constant(False)

        def positive(literal: Literal) -> Literal:
            if literal.node is None:
                base = constant_zero
            else:
                base = node_map[literal.node]
            if not literal.inverted:
                return base
            return builder.nand(base, base)

        for gate_index, gate in enumerate(self.gates):
            old_node = self.gate_node(gate_index)
            node_map[old_node] = builder.nand(
                positive(gate.left),
                positive(gate.right),
            )
        return builder.build(positive(output) for output in self.outputs).prune()

    def write_aag(self, path: str | Path, comment: str | None = None) -> None:
        """Write the NAND network as an ASCII AIGER graph.

        An AIG node stores AND while a semantic NAND node is its complemented
        literal.  ``to_aag_literal`` performs this polarity conversion.
        """

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        maximum_variable = self.num_inputs + len(self.gates)

        def to_aag_literal(literal: Literal) -> int:
            if literal.node is None:
                return 1 if literal.inverted else 0
            variable = literal.node + 1
            if literal.node < self.num_inputs:
                inverted = literal.inverted
            else:
                inverted = not literal.inverted
            return 2 * variable + int(inverted)

        with path.open("w", encoding="utf-8") as stream:
            stream.write(
                f"aag {maximum_variable} {self.num_inputs} 0 "
                f"{len(self.outputs)} {len(self.gates)}\n"
            )
            for input_index in range(self.num_inputs):
                stream.write(f"{2 * (input_index + 1)}\n")
            for output in self.outputs:
                stream.write(f"{to_aag_literal(output)}\n")
            for gate_index, gate in enumerate(self.gates):
                lhs = 2 * (self.gate_node(gate_index) + 1)
                stream.write(
                    f"{lhs} {to_aag_literal(gate.left)} "
                    f"{to_aag_literal(gate.right)}\n"
                )
            if comment:
                stream.write(f"c\n{comment.strip()}\n")

    @classmethod
    def read_aag(cls, path: str | Path) -> "NandNetlist":
        lines = []
        with Path(path).open("r", encoding="utf-8") as stream:
            for raw in stream:
                line = raw.strip()
                if not line:
                    continue
                if line == "c":
                    break
                lines.append(line)
        header = lines[0].split()
        if len(header) < 6 or header[0] != "aag":
            raise ValueError(f"not an ASCII AIGER file: {path}")
        _maximum, inputs, latches, outputs, ands = map(int, header[1:6])
        if latches:
            raise ValueError("sequential AIGER files are not supported")
        output_start = 1 + inputs
        output_literals = [int(lines[output_start + idx]) for idx in range(outputs)]
        gate_start = output_start + outputs
        raw_gates = [
            tuple(map(int, lines[gate_start + idx].split())) for idx in range(ands)
        ]
        variable_to_node: dict[int, int] = {
            variable: variable - 1 for variable in range(1, inputs + 1)
        }

        def from_aag_literal(value: int) -> Literal:
            if value < 2:
                return Literal.constant(value)
            variable = value // 2
            inverted = bool(value & 1)
            node = variable_to_node[variable]
            if node < inputs:
                return Literal(node, inverted)
            return Literal(node, not inverted)

        gates = []
        for lhs, left, right in raw_gates:
            node = inputs + len(gates)
            variable_to_node[lhs // 2] = node
            gates.append(NandGate(from_aag_literal(left), from_aag_literal(right)))
        netlist = cls(inputs, gates, [from_aag_literal(value) for value in output_literals])
        return netlist

    @classmethod
    def read_aiger(cls, path: str | Path) -> "NandNetlist":
        """Read an ASCII or binary combinational AIGER file."""

        path = Path(path)
        raw = path.read_bytes()
        newline = raw.find(b"\n")
        if newline < 0:
            raise ValueError(f"invalid AIGER header: {path}")
        header = raw[:newline].decode("ascii").split()
        if len(header) < 6:
            raise ValueError(f"invalid AIGER header: {path}")
        if header[0] == "aag":
            return cls.read_aag(path)
        if header[0] != "aig":
            raise ValueError(f"unsupported AIGER format: {path}")
        _maximum, inputs, latches, outputs, ands = map(int, header[1:6])
        if latches:
            raise ValueError("sequential AIGER files are not supported")

        offset = newline + 1
        output_literals = []
        for _ in range(outputs):
            end = raw.find(b"\n", offset)
            if end < 0:
                raise ValueError(f"truncated AIGER outputs: {path}")
            output_literals.append(int(raw[offset:end]))
            offset = end + 1

        variable_to_node = {
            variable: variable - 1 for variable in range(1, inputs + 1)
        }

        def read_uint7(position: int) -> tuple[int, int]:
            value = 0
            shift = 0
            while True:
                if position >= len(raw):
                    raise ValueError(f"truncated AIGER AND section: {path}")
                byte = raw[position]
                position += 1
                value |= (byte & 0x7F) << shift
                if not byte & 0x80:
                    return value, position
                shift += 7

        def from_aiger_literal(value: int) -> Literal:
            if value < 2:
                return Literal.constant(value)
            variable = value // 2
            if variable not in variable_to_node:
                raise ValueError(f"AIGER literal references unknown variable {variable}")
            node = variable_to_node[variable]
            inverted = bool(value & 1)
            return Literal(node, inverted if node < inputs else not inverted)

        gates = []
        for index in range(ands):
            lhs = 2 * (inputs + index + 1)
            delta0, offset = read_uint7(offset)
            delta1, offset = read_uint7(offset)
            right0 = lhs - delta0
            right1 = right0 - delta1
            variable_to_node[lhs // 2] = inputs + index
            gates.append(
                NandGate(
                    from_aiger_literal(right0),
                    from_aiger_literal(right1),
                )
            )
        return cls(
            inputs,
            gates,
            [from_aiger_literal(value) for value in output_literals],
        )


class NandBuilder:
    """Convenience builder implementing the paper's NAND mapping rules."""

    def __init__(self, num_inputs: int, structural_hash: bool = True) -> None:
        if num_inputs < 1:
            raise ValueError("num_inputs must be positive")
        self.num_inputs = int(num_inputs)
        self.gates: list[NandGate] = []
        self.outputs: list[Literal] = []
        self.structural_hash = structural_hash
        self._gate_cache: dict[tuple[Literal, Literal], Literal] = {}

    @classmethod
    def from_netlist(cls, netlist: NandNetlist) -> "NandBuilder":
        builder = cls(netlist.num_inputs, structural_hash=True)
        builder.gates = list(netlist.gates)
        for gate_index, gate in enumerate(netlist.gates):
            key = cls._gate_key(gate.left, gate.right)
            builder._gate_cache.setdefault(key, Literal(netlist.gate_node(gate_index)))
        builder.outputs = list(netlist.outputs)
        return builder

    def input(self, index: int, inverted: bool = False) -> Literal:
        if not 0 <= index < self.num_inputs:
            raise IndexError(index)
        return Literal(index, inverted)

    def nand(self, left: Literal, right: Literal) -> Literal:
        key = self._gate_key(left, right)
        if self.structural_hash and key in self._gate_cache:
            return self._gate_cache[key]
        node = self.num_inputs + len(self.gates)
        result = Literal(node)
        self.gates.append(NandGate(left, right))
        if self.structural_hash:
            self._gate_cache[key] = result
        return result

    @staticmethod
    def _gate_key(left: Literal, right: Literal) -> tuple[Literal, Literal]:
        """Canonicalize commutative fanins, including constant literals."""

        def literal_key(literal: Literal) -> tuple[int, int]:
            return (-1 if literal.node is None else literal.node, int(literal.inverted))

        return tuple(sorted((left, right), key=literal_key))

    def not_(self, value: Literal) -> Literal:
        if value.node is None:
            return Literal.constant(not value.inverted)
        return self.nand(value, value)

    def and_(self, left: Literal, right: Literal) -> Literal:
        if left.node is None:
            return right if left.inverted else Literal.constant(False)
        if right.node is None:
            return left if right.inverted else Literal.constant(False)
        intermediate = self.nand(left, right)
        return self.nand(intermediate, intermediate)

    def or_(self, left: Literal, right: Literal) -> Literal:
        if left.node is None:
            return Literal.constant(True) if left.inverted else right
        if right.node is None:
            return Literal.constant(True) if right.inverted else left
        not_left = self.nand(left, left)
        not_right = self.nand(right, right)
        return self.nand(not_left, not_right)

    def xor(self, left: Literal, right: Literal) -> Literal:
        if left.node is None:
            return self.not_(right) if left.inverted else right
        if right.node is None:
            return self.not_(left) if right.inverted else left
        common = self.nand(left, right)
        left_term = self.nand(left, common)
        right_term = self.nand(right, common)
        return self.nand(left_term, right_term)

    def mux(self, select: Literal, when_true: Literal, when_false: Literal) -> Literal:
        """Build ``select ? when_true : when_false`` as a compact NAND MUX.

        The generic construction uses four NAND2 gates (three after a shared
        select inversion), rather than expanding AND/OR/NOT independently.
        Constant cofactors use the corresponding two- or three-gate forms.
        """

        if when_true == when_false:
            return when_true
        if when_true.node is None:
            if when_true.inverted:
                # select OR when_false
                return self.nand(
                    self.not_(select), self.not_(when_false)
                )
            # (NOT select) AND when_false
            false_nand = self.nand(self.not_(select), when_false)
            return self.not_(false_nand)
        if when_false.node is None:
            if when_false.inverted:
                # (NOT select) OR when_true = NAND(select, NOT when_true)
                return self.nand(select, self.not_(when_true))
            # select AND when_true
            true_nand = self.nand(select, when_true)
            return self.not_(true_nand)

        not_select = self.not_(select)
        true_nand = self.nand(select, when_true)
        false_nand = self.nand(not_select, when_false)
        return self.nand(true_nand, false_nand)

    def build(self, outputs: Iterable[Literal] | None = None) -> NandNetlist:
        if outputs is not None:
            self.outputs = list(outputs)
        return NandNetlist(self.num_inputs, self.gates, self.outputs)
