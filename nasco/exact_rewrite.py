"""Monotonic exact rewrites for complete truth-table circuits."""

from __future__ import annotations

from dataclasses import dataclass

from .netlist import Literal, NandBuilder, NandNetlist


@dataclass(frozen=True)
class FunctionalRewriteResult:
    netlist: NandNetlist
    substitutions: int


def _node_bitsets(netlist: NandNetlist) -> tuple[list[int], int]:
    row_count = 1 << netlist.num_inputs
    all_rows_mask = (1 << row_count) - 1

    def input_column(variable: int) -> int:
        shift = netlist.num_inputs - variable - 1
        return sum(
            ((row >> shift) & 1) << row for row in range(row_count)
        )

    values = [input_column(index) for index in range(netlist.num_inputs)]

    def literal_value(literal: Literal) -> int:
        value = 0 if literal.node is None else values[literal.node]
        return all_rows_mask ^ value if literal.inverted else value

    for gate in netlist.gates:
        values.append(
            all_rows_mask
            ^ (literal_value(gate.left) & literal_value(gate.right))
        )
    return values, all_rows_mask


def functional_hash_rewrite(netlist: NandNetlist) -> FunctionalRewriteResult:
    """Merge internal signals that are exactly equivalent on all input rows."""

    values, all_rows_mask = _node_bitsets(netlist)
    representatives: dict[int, Literal] = {
        0: Literal.constant(False),
        all_rows_mask: Literal.constant(True),
    }
    for input_index in range(netlist.num_inputs):
        value = values[input_index]
        representatives.setdefault(value, Literal(input_index))
        representatives.setdefault(all_rows_mask ^ value, Literal(input_index, True))

    replacements: dict[int, Literal] = {}
    for gate_index in range(netlist.num_gates):
        node = netlist.gate_node(gate_index)
        value = values[node]
        representative = representatives.get(value)
        if representative is not None:
            replacements[node] = representative
            continue
        representatives[value] = Literal(node)
        representatives.setdefault(all_rows_mask ^ value, Literal(node, True))

    builder = NandBuilder(netlist.num_inputs, structural_hash=True)
    node_map = {
        input_index: Literal(input_index)
        for input_index in range(netlist.num_inputs)
    }

    def remap(literal: Literal) -> Literal:
        if literal.node is None:
            return literal
        mapped = node_map[literal.node]
        return ~mapped if literal.inverted else mapped

    for gate_index, gate in enumerate(netlist.gates):
        old_node = netlist.gate_node(gate_index)
        replacement = replacements.get(old_node)
        if replacement is not None:
            node_map[old_node] = remap(replacement)
        else:
            node_map[old_node] = builder.nand(remap(gate.left), remap(gate.right))

    rewritten = builder.build(remap(output) for output in netlist.outputs).prune()
    if rewritten.evaluate_output_bitsets() != netlist.evaluate_output_bitsets():
        raise AssertionError("functional hashing changed the circuit function")
    return FunctionalRewriteResult(rewritten, len(replacements))


def replace_node(
    netlist: NandNetlist, node: int, replacement: Literal
) -> NandNetlist:
    """Replace one gate output by an earlier literal and prune its dead cone."""

    if node < netlist.num_inputs:
        raise ValueError("only gate nodes can be replaced")
    if replacement.node is not None and replacement.node >= node:
        raise ValueError("replacement must precede the replaced gate")
    builder = NandBuilder(netlist.num_inputs, structural_hash=True)
    node_map = {
        input_index: Literal(input_index)
        for input_index in range(netlist.num_inputs)
    }

    def remap(literal: Literal) -> Literal:
        if literal.node is None:
            return literal
        mapped = node_map[literal.node]
        return ~mapped if literal.inverted else mapped

    for gate_index, gate in enumerate(netlist.gates):
        old_node = netlist.gate_node(gate_index)
        if old_node == node:
            node_map[old_node] = remap(replacement)
        else:
            node_map[old_node] = builder.nand(remap(gate.left), remap(gate.right))
    return builder.build(remap(output) for output in netlist.outputs).prune()


def replace_gate_fanins(
    netlist: NandNetlist, node: int, left: Literal, right: Literal
) -> NandNetlist:
    """Resubstitute a gate with two earlier literals and prune the old cones."""

    if node < netlist.num_inputs:
        raise ValueError("only gate nodes can be resubstituted")
    for literal in (left, right):
        if literal.node is not None and literal.node >= node:
            raise ValueError("new fanins must precede the resubstituted gate")
    builder = NandBuilder(netlist.num_inputs, structural_hash=True)
    node_map = {
        input_index: Literal(input_index)
        for input_index in range(netlist.num_inputs)
    }

    def remap(literal: Literal) -> Literal:
        if literal.node is None:
            return literal
        mapped = node_map[literal.node]
        return ~mapped if literal.inverted else mapped

    for gate_index, gate in enumerate(netlist.gates):
        old_node = netlist.gate_node(gate_index)
        if old_node == node:
            node_map[old_node] = builder.nand(remap(left), remap(right))
        else:
            node_map[old_node] = builder.nand(remap(gate.left), remap(gate.right))
    return builder.build(remap(output) for output in netlist.outputs).prune()


def node_bitsets(netlist: NandNetlist) -> tuple[list[int], int]:
    """Return exact truth-table bitsets for every PI and gate node."""

    return _node_bitsets(netlist)
