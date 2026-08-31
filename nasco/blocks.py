"""Block-sparse candidate construction from a symbolic NAND network."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .netlist import Literal, NandBuilder, NandNetlist


@dataclass(frozen=True)
class BlockSparseStructure:
    levels: dict[int, int]
    blocks: tuple[tuple[int, ...], ...]
    node_to_block: dict[int, int]
    boundaries: tuple[tuple[int | None, ...], ...]
    candidates: dict[int, tuple[int | None, ...]]
    cut_costs: tuple[int, ...]
    block_size: int

    @property
    def parameter_count(self) -> int:
        # Two independently selected input ports for each candidate signal.
        return sum(2 * len(candidates) for candidates in self.candidates.values())


def _crossing_cost(netlist: NandNetlist, levels: dict[int, int], boundary: int) -> int:
    cost = 0
    for gate_index, gate in enumerate(netlist.gates):
        target = netlist.gate_node(gate_index)
        target_level = levels[target]
        for literal in (gate.left, gate.right):
            source_level = 0 if literal.node is None else levels[literal.node]
            if source_level <= boundary < target_level:
                cost += 1
    return cost


def _partition_levels(
    level_count: int,
    cut_costs: tuple[int, ...],
    block_size: int,
) -> tuple[tuple[int, ...], ...]:
    """Choose near-``block_size`` consecutive blocks with low cut costs."""

    if level_count <= 0:
        return tuple()
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    blocks = []
    start = 1
    while start <= level_count:
        remaining = level_count - start + 1
        if remaining <= block_size:
            end = level_count
        else:
            low = max(start, start + block_size - 2)
            high = min(level_count - 1, start + block_size)
            end = min(range(low, high + 1), key=lambda level: (cut_costs[level], level))
        blocks.append(tuple(range(start, end + 1)))
        start = end + 1
    return tuple(blocks)


def build_block_sparse_structure(
    netlist: NandNetlist,
    block_size: int = 6,
    level_assignment: dict[int, int] | None = None,
    level_blocks: tuple[tuple[int, ...], ...] | None = None,
) -> BlockSparseStructure:
    """Implement Eqs. (5)--(7) from the paper.

    Gates have dense access to earlier levels in their own block.  Signals on
    initialized edges crossing into a block form that block's external input
    boundary.  Every original symbolic fanin is therefore retained.
    """

    levels = dict(level_assignment or netlist.levels())
    expected_nodes = set(range(netlist.num_inputs + netlist.num_gates))
    if set(levels) != expected_nodes:
        raise ValueError("level assignment does not cover every network node")
    if any(levels[node] != 0 for node in range(netlist.num_inputs)):
        raise ValueError("primary inputs must be assigned to level zero")
    maximum_level = max(levels.values(), default=0)
    cuts = tuple(
        _crossing_cost(netlist, levels, boundary)
        for boundary in range(maximum_level + 1)
    )
    if level_blocks is None:
        level_blocks = _partition_levels(maximum_level, cuts, block_size)
    gates_by_level: dict[int, list[int]] = {}
    for gate_index in range(netlist.num_gates):
        node = netlist.gate_node(gate_index)
        gates_by_level.setdefault(levels[node], []).append(node)

    blocks = tuple(
        tuple(node for level in block for node in gates_by_level.get(level, []))
        for block in level_blocks
    )
    node_to_block = {
        node: block_index
        for block_index, block in enumerate(blocks)
        for node in block
    }
    boundary_sets: list[set[int | None]] = [set() for _ in blocks]
    for gate_index, gate in enumerate(netlist.gates):
        target = netlist.gate_node(gate_index)
        block_index = node_to_block[target]
        for literal in (gate.left, gate.right):
            source = literal.node
            if source is None or source not in node_to_block:
                boundary_sets[block_index].add(source)
            elif node_to_block[source] != block_index:
                boundary_sets[block_index].add(source)

    candidates: dict[int, tuple[int | None, ...]] = {}
    for block_index, block_levels in enumerate(level_blocks):
        boundary = boundary_sets[block_index]
        # The previous implementation scanned every node in the block for
        # every gate to find same-block predecessors.  Keeping a prefix of
        # earlier levels produces the identical candidate set without the
        # quadratic scan for wide blocks.
        same_block_predecessors: set[int] = set()
        for level in block_levels:
            level_nodes = gates_by_level.get(level, [])
            for node in level_nodes:
                gate = netlist.gates[netlist.gate_index(node)]
                allowed: set[int | None] = set(boundary)
                allowed.update(same_block_predecessors)
                allowed.update((gate.left.node, gate.right.node))
                candidates[node] = tuple(
                    sorted(allowed, key=lambda value: (-1 if value is None else value))
                )
            same_block_predecessors.update(level_nodes)

    structure = BlockSparseStructure(
        levels=levels,
        blocks=blocks,
        node_to_block=node_to_block,
        boundaries=tuple(
            tuple(sorted(items, key=lambda value: (-1 if value is None else value)))
            for items in boundary_sets
        ),
        candidates=candidates,
        cut_costs=cuts,
        block_size=block_size,
    )
    for gate_index, gate in enumerate(netlist.gates):
        node = netlist.gate_node(gate_index)
        allowed = set(structure.candidates[node])
        if gate.left.node not in allowed or gate.right.node not in allowed:
            raise AssertionError(f"symbolic edge was dropped for gate {node}")
    return structure


def schedule_to_architecture(
    netlist: NandNetlist,
    target_depth: int,
    target_width: int,
) -> tuple[NandNetlist, dict[int, int]]:
    """Embed a symbolic DAG in a fixed depth/width layered architecture.

    Independent gates may be delayed to later layers to satisfy the width
    bound.  Unused slots are represented by disconnected NAND gates so every
    searched architecture has exactly ``target_depth * target_width`` gates.
    The returned level map is consumed by the block-sparse parameterization;
    it is intentionally separate from the gates' Boolean dependency depth.
    """

    if target_depth < 1 or target_width < 1:
        raise ValueError("target depth and width must be positive")
    natural_levels = netlist.levels()
    natural_depth = max(natural_levels.values(), default=1)
    if target_depth > natural_depth:
        added_levels = target_depth - natural_depth
        insert_after = tuple(
            (index * natural_depth) // (added_levels + 1)
            for index in range(1, added_levels + 1)
        )

        def preferred_level(level: int) -> int:
            return level + sum(boundary < level for boundary in insert_after)
    else:
        def preferred_level(level: int) -> int:
            return max(1, math.ceil(level * target_depth / natural_depth))

    by_natural_level: dict[int, list[int]] = {}
    for gate_index in range(netlist.num_gates):
        node = netlist.gate_node(gate_index)
        by_natural_level.setdefault(natural_levels[node], []).append(node)

    assigned: dict[int, int] = {node: 0 for node in range(netlist.num_inputs)}
    occupancy = [0] * (target_depth + 1)
    for natural_level in sorted(by_natural_level):
        for node in by_natural_level[natural_level]:
            gate = netlist.gates[netlist.gate_index(node)]
            dependency_level = max(
                assigned[literal.node]
                if literal.node is not None and literal.node >= netlist.num_inputs
                else 0
                for literal in (gate.left, gate.right)
            )
            chosen = None
            first_level = max(
                dependency_level + 1,
                preferred_level(natural_level),
            )
            for level in range(first_level, target_depth + 1):
                if occupancy[level] < target_width:
                    chosen = level
                    break
            if chosen is None:
                raise ValueError(
                    f"symbolic network cannot fit depth={target_depth}, "
                    f"width={target_width}"
                )
            assigned[node] = chosen
            occupancy[chosen] += 1

    builder = NandBuilder(netlist.num_inputs, structural_hash=False)
    remapped: dict[int, Literal] = {
        node: builder.input(node) for node in range(netlist.num_inputs)
    }
    scheduled_levels = {node: 0 for node in range(netlist.num_inputs)}
    level_anchor: Literal | None = None

    def remap(literal: Literal) -> Literal:
        if literal.node is None:
            return literal
        result = remapped[literal.node]
        return ~result if literal.inverted else result

    for level in range(1, target_depth + 1):
        nodes = sorted(
            node
            for node in range(netlist.num_inputs, netlist.num_inputs + netlist.num_gates)
            if assigned[node] == level
        )
        current_nodes: list[Literal] = []
        for old_node in nodes:
            old_gate = netlist.gates[netlist.gate_index(old_node)]
            new_literal = builder.nand(remap(old_gate.left), remap(old_gate.right))
            remapped[old_node] = new_literal
            scheduled_levels[new_literal.node] = level
            current_nodes.append(new_literal)
        while len(current_nodes) < target_width:
            source = level_anchor if level_anchor is not None else Literal.constant(False)
            dummy = builder.nand(source, source)
            scheduled_levels[dummy.node] = level
            current_nodes.append(dummy)
        level_anchor = current_nodes[0]

    outputs = [remap(output) for output in netlist.outputs]
    scheduled = builder.build(outputs)
    return scheduled, scheduled_levels


def apply_architecture_action(
    netlist: NandNetlist,
    level_assignment: dict[int, int],
    fanin_rankings: tuple[tuple[tuple[int | None, ...], ...], ...],
    gate_activities: tuple[float, ...],
    target_depth: int,
    target_width: int,
) -> tuple[NandNetlist, dict[int, int]]:
    if target_depth < 2 or target_width < 2:
        raise ValueError("architecture action cannot fit the minimum dimensions")
    if len(fanin_rankings) != netlist.num_gates:
        raise ValueError("architecture action has incompatible fanin rankings")
    if len(gate_activities) != netlist.num_gates:
        raise ValueError("architecture action has incompatible gate activities")
    current_depth = max(level_assignment.values(), default=0)
    gates_by_level = {
        level: [
            netlist.gate_node(index)
            for index in range(netlist.num_gates)
            if level_assignment[netlist.gate_node(index)] == level
        ]
        for level in range(1, current_depth + 1)
    }
    output_nodes = {
        output.node
        for output in netlist.outputs
        if output.node is not None and output.node >= netlist.num_inputs
    }
    if target_depth < current_depth:
        count = current_depth - target_depth
        output_levels = {level_assignment[node] for node in output_nodes}
        eligible = [
            level
            for level in range(1, current_depth + 1)
            if level not in output_levels
        ]
        if len(eligible) < count:
            raise ValueError("architecture action cannot fit the output-driving levels")
        eligible.sort(
            key=lambda level: (
                sum(
                    gate_activities[netlist.gate_index(node)]
                    for node in gates_by_level[level]
                ),
                level,
            )
        )
        removed = set(eligible[:count])
        level_plan: list[int | None] = [
            level
            for level in range(1, current_depth + 1)
            if level not in removed
        ]
    elif target_depth > current_depth:
        count = target_depth - current_depth
        insert_after = [
            (index * current_depth) // (count + 1)
            for index in range(1, count + 1)
        ]
        level_plan = [None] * insert_after.count(0)
        for level in range(1, current_depth + 1):
            level_plan.append(level)
            level_plan.extend([None] * insert_after.count(level))
    else:
        level_plan = list(range(1, current_depth + 1))
    kept_by_level = {}
    for level in level_plan:
        if level is None:
            continue
        required = [node for node in gates_by_level[level] if node in output_nodes]
        if len(required) > target_width:
            raise ValueError("architecture action cannot fit the output-driving gates")
        optional = [node for node in gates_by_level[level] if node not in output_nodes]
        optional.sort(
            key=lambda node: (
                -gate_activities[netlist.gate_index(node)],
                node,
            )
        )
        kept_by_level[level] = tuple(
            sorted(required + optional[: target_width - len(required)])
        )
    kept_nodes = {
        node for nodes in kept_by_level.values() for node in nodes
    }
    builder = NandBuilder(netlist.num_inputs, structural_hash=False)
    remapped = {
        node: builder.input(node) for node in range(netlist.num_inputs)
    }
    new_levels = {node: 0 for node in range(netlist.num_inputs)}
    previous_anchor = Literal.constant(False)
    for new_level, old_level in enumerate(level_plan, start=1):
        current_literals = []
        if old_level is not None:
            for old_node in kept_by_level[old_level]:
                gate_index = netlist.gate_index(old_node)
                selected = []
                for port in range(2):
                    candidate = next(
                        (
                            source
                            for source in fanin_rankings[gate_index][port]
                            if source is None
                            or source < netlist.num_inputs
                            or source in remapped
                        ),
                        Ellipsis,
                    )
                    if candidate is Ellipsis:
                        raise ValueError("architecture action cannot fit a gate fanin")
                    selected.append(
                        Literal(None)
                        if candidate is None
                        else remapped[candidate]
                    )
                remapped[old_node] = builder.nand(selected[0], selected[1])
                new_levels[remapped[old_node].node] = new_level
                current_literals.append(remapped[old_node])
        while len(current_literals) < target_width:
            dummy = builder.nand(previous_anchor, previous_anchor)
            new_levels[dummy.node] = new_level
            current_literals.append(dummy)
        previous_anchor = current_literals[0]
    outputs = []
    for output in netlist.outputs:
        if output.node is None:
            outputs.append(output)
            continue
        if output.node < netlist.num_inputs:
            mapped = remapped[output.node]
        elif output.node in kept_nodes:
            mapped = remapped[output.node]
        else:
            raise ValueError("architecture action cannot fit an output driver")
        outputs.append(~mapped if output.inverted else mapped)
    architecture = builder.build(outputs)
    if architecture.num_gates != target_depth * target_width:
        raise AssertionError("architecture action produced an invalid capacity")
    return architecture, new_levels
