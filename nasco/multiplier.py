"""Exact structural unsigned multiplier generators."""

from __future__ import annotations

from .netlist import Literal, NandBuilder, NandGate, NandNetlist


def _aig_and(builder: NandBuilder, left: Literal, right: Literal) -> Literal:
    """Create an AND using one AIG node and a complemented output edge."""

    if left.node is None:
        return right if left.inverted else Literal.constant(False)
    if right.node is None:
        return left if right.inverted else Literal.constant(False)
    return ~builder.nand(left, right)


def _aig_xor_with_product(
    builder: NandBuilder, left: Literal, right: Literal
) -> tuple[Literal, Literal]:
    """Return ``left XOR right`` and ``left AND right`` using three AIG nodes."""

    if left.node is None:
        product = right if left.inverted else Literal.constant(False)
        value = ~right if left.inverted else right
        return value, product
    if right.node is None:
        product = left if right.inverted else Literal.constant(False)
        value = ~left if right.inverted else left
        return value, product
    product = _aig_and(builder, left, right)
    neither = _aig_and(builder, ~left, ~right)
    xnor = builder.nand(~product, ~neither)
    return ~xnor, product


def _full_adder(
    builder: NandBuilder, a: Literal, b: Literal, carry: Literal
) -> tuple[Literal, Literal]:
    # A size-7 AIG full adder shares both products used by the carry output.
    xor_ab, product_ab = _aig_xor_with_product(builder, a, b)
    sum_bit, product_xc = _aig_xor_with_product(builder, xor_ab, carry)
    carry_bit = builder.nand(~product_ab, ~product_xc)
    return sum_bit, carry_bit


def _half_adder(
    builder: NandBuilder, a: Literal, b: Literal
) -> tuple[Literal, Literal]:
    return _aig_xor_with_product(builder, a, b)


def _input_words(builder: NandBuilder, width: int) -> tuple[list[Literal], list[Literal]]:
    # Truth-table PIs are A[MSB:LSB] followed by B[MSB:LSB].
    a = [builder.input(width - index - 1) for index in range(width)]
    b = [builder.input(2 * width - index - 1) for index in range(width)]
    return a, b


def canonicalize_abc_multiplier(netlist: NandNetlist, width: int) -> NandNetlist:
    """Convert ABC ``gen -m`` bit ordering to NASCO's canonical ordering.

    ABC names multiplier ports ``a0,...,aN,b0,...,bN`` and
    ``m00,...,m(2N-1)`` with the least-significant bit first.  NASCO truth
    tables use the most-significant input and output bit first.  This function
    only renumbers primary inputs and outputs; it does not add logic.
    """

    if netlist.num_inputs != 2 * width or netlist.num_outputs != 2 * width:
        raise ValueError("unexpected multiplier interface width")

    def map_literal(literal: Literal) -> Literal:
        if literal.node is None or literal.node >= 2 * width:
            return literal
        word = literal.node // width
        bit = literal.node % width
        mapped = word * width + (width - bit - 1)
        return Literal(mapped, literal.inverted)

    gates = [
        NandGate(map_literal(gate.left), map_literal(gate.right))
        for gate in netlist.gates
    ]
    outputs = [map_literal(output) for output in reversed(netlist.outputs)]
    return NandNetlist(netlist.num_inputs, gates, outputs).prune()


def _embed_netlist(
    builder: NandBuilder,
    netlist: NandNetlist,
    inputs: list[Literal],
) -> list[Literal]:
    """Embed ``netlist`` into ``builder`` using the supplied input literals."""

    if len(inputs) != netlist.num_inputs:
        raise ValueError("embedded input count does not match the source netlist")
    mapped = {index: literal for index, literal in enumerate(inputs)}

    def remap(literal: Literal) -> Literal:
        if literal.node is None:
            return literal
        base = mapped[literal.node]
        return ~base if literal.inverted else base

    for gate_index, gate in enumerate(netlist.gates):
        old_node = netlist.gate_node(gate_index)
        mapped[old_node] = builder.nand(remap(gate.left), remap(gate.right))
    return [remap(output) for output in netlist.outputs]


def _add_vectors(
    builder: NandBuilder,
    left: list[Literal],
    right: list[Literal],
) -> list[Literal]:
    """Add equally sized LSB-first vectors modulo their common width."""

    if len(left) != len(right):
        raise ValueError("adder vectors must have equal widths")
    carry = Literal.constant(False)
    result = []
    for left_bit, right_bit in zip(left, right):
        value, carry = _full_adder(builder, left_bit, right_bit, carry)
        result.append(value)
    return result


def extend_unsigned_multiplier(core: NandNetlist) -> NandNetlist:
    """Construct an ``(N+1)x(N+1)`` multiplier around an exact ``NxN`` core.

    The core and result both use NASCO's canonical MSB-first port ordering.
    Reusing a high-quality smaller multiplier creates a structurally different
    starting point from ABC's direct bit blasting.
    """

    if core.num_inputs % 2 or core.num_outputs != core.num_inputs:
        raise ValueError("core must be a square unsigned multiplier")
    core_width = core.num_inputs // 2
    width = core_width + 1
    builder = NandBuilder(2 * width, structural_hash=True)
    a, b = _input_words(builder, width)
    zero = Literal.constant(False)

    # Drop each new operand's MSB and present the remaining bits to the core in
    # its canonical A[MSB:LSB], B[MSB:LSB] order.
    core_inputs = [
        builder.input(index + 1)
        for index in range(core_width)
    ] + [
        builder.input(index + 2)
        for index in range(core_width, 2 * core_width)
    ]
    core_product = list(reversed(_embed_netlist(builder, core, core_inputs)))

    result_width = 2 * width
    base = core_product + [zero] * (result_width - len(core_product))
    cross_a = [zero] * result_width
    cross_b = [zero] * result_width
    high = [zero] * result_width
    for bit in range(core_width):
        cross_a[core_width + bit] = _aig_and(builder, a[-1], b[bit])
        cross_b[core_width + bit] = _aig_and(builder, b[-1], a[bit])
    high[2 * core_width] = _aig_and(builder, a[-1], b[-1])

    product = _add_vectors(builder, base, cross_a)
    product = _add_vectors(builder, product, cross_b)
    product = _add_vectors(builder, product, high)
    return builder.build(reversed(product)).prune()


def wallace_multiplier(width: int) -> NandNetlist:
    """Generate an unsigned Wallace-tree multiplier using NAND full adders."""

    if width < 1:
        raise ValueError("multiplier width must be positive")
    builder = NandBuilder(2 * width, structural_hash=True)
    a, b = _input_words(builder, width)
    columns: list[list[Literal]] = [[] for _ in range(2 * width + 1)]
    for left_index, left in enumerate(a):
        for right_index, right in enumerate(b):
            columns[left_index + right_index].append(_aig_and(builder, left, right))

    for column in range(2 * width):
        while len(columns[column]) > 2:
            first = columns[column].pop()
            second = columns[column].pop()
            third = columns[column].pop()
            sum_bit, carry = _full_adder(builder, first, second, third)
            columns[column].append(sum_bit)
            columns[column + 1].append(carry)

    outputs = []
    carry = Literal.constant(False)
    for column in range(2 * width):
        bits = columns[column]
        if not bits:
            outputs.append(carry)
            carry = Literal.constant(False)
        elif len(bits) == 1 and carry.node is None and not carry.inverted:
            outputs.append(bits[0])
        elif len(bits) == 1:
            sum_bit, carry = _half_adder(builder, bits[0], carry)
            outputs.append(sum_bit)
        elif carry.node is None and not carry.inverted:
            sum_bit, carry = _half_adder(builder, bits[0], bits[1])
            outputs.append(sum_bit)
        else:
            sum_bit, carry = _full_adder(builder, bits[0], bits[1], carry)
            outputs.append(sum_bit)
    return builder.build(reversed(outputs)).prune()


def dadda_multiplier(width: int) -> NandNetlist:
    """Generate an unsigned Dadda multiplier with compact AIG compressors."""

    if width < 1:
        raise ValueError("multiplier width must be positive")
    builder = NandBuilder(2 * width, structural_hash=True)
    a, b = _input_words(builder, width)
    columns: list[list[Literal]] = [[] for _ in range(2 * width + 1)]
    for left_index, left in enumerate(a):
        for right_index, right in enumerate(b):
            columns[left_index + right_index].append(_aig_and(builder, left, right))

    thresholds = [2]
    while thresholds[-1] < width:
        thresholds.append(int(thresholds[-1] * 1.5))
    for target in reversed(thresholds[:-1]):
        for column in range(2 * width):
            while len(columns[column]) > target:
                excess = len(columns[column]) - target
                if excess >= 2:
                    inputs = [columns[column].pop() for _ in range(3)]
                    sum_bit, carry = _full_adder(builder, *inputs)
                else:
                    inputs = [columns[column].pop() for _ in range(2)]
                    sum_bit, carry = _half_adder(builder, *inputs)
                columns[column].append(sum_bit)
                columns[column + 1].append(carry)

    outputs = []
    carry = Literal.constant(False)
    for column in range(2 * width):
        bits = columns[column]
        if len(bits) == 0:
            outputs.append(carry)
            carry = Literal.constant(False)
        elif len(bits) == 1 and carry.node is None and not carry.inverted:
            outputs.append(bits[0])
        elif len(bits) == 1:
            sum_bit, carry = _half_adder(builder, bits[0], carry)
            outputs.append(sum_bit)
        elif carry.node is None and not carry.inverted:
            sum_bit, carry = _half_adder(builder, bits[0], bits[1])
            outputs.append(sum_bit)
        else:
            sum_bit, carry = _full_adder(builder, bits[0], bits[1], carry)
            outputs.append(sum_bit)
    return builder.build(reversed(outputs)).prune()


def array_multiplier(width: int) -> NandNetlist:
    """Generate an unsigned shift-add array multiplier."""

    if width < 1:
        raise ValueError("multiplier width must be positive")
    builder = NandBuilder(2 * width, structural_hash=True)
    a, b = _input_words(builder, width)
    zero = Literal.constant(False)
    accumulator = [zero] * (2 * width)
    for right_index, right in enumerate(b):
        row = [zero] * (2 * width)
        for left_index, left in enumerate(a):
            row[left_index + right_index] = _aig_and(builder, left, right)
        result = []
        carry = zero
        for column in range(2 * width):
            sum_bit, carry = _full_adder(
                builder, accumulator[column], row[column], carry
            )
            result.append(sum_bit)
        accumulator = result
    return builder.build(reversed(accumulator)).prune()
