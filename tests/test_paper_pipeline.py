import math
import tempfile
import unittest
from pathlib import Path

import torch

from nasco.blocks import (
    apply_architecture_action,
    build_block_sparse_structure,
    schedule_to_architecture,
)
from nasco.exactification import exactify
from nasco.exact_rewrite import (
    functional_hash_rewrite,
    replace_gate_fanins,
    replace_node,
)
from nasco.dc_backprop import DCBackpropAIG
from nasco.netlist import Literal, NandBuilder, NandGate, NandNetlist
from nasco.metrics import functional_metrics
from nasco.model import PaperNASCOCircuit
from nasco.multiplier import array_multiplier, dadda_multiplier, wallace_multiplier
from nasco.pipeline import baseline_dimensions, train_configuration
from nasco.search import (
    ArchitectureConfig,
    ArchitectureEvaluation,
    architecture_reward,
    cumulative_action_space,
    cumulative_mcts_search,
)
from nasco.symbolic import TruthTable, read_truth_table, shannon_initialize


class SymbolicInitializationTests(unittest.TestCase):
    def test_materialized_inversions_use_explicit_nand_gates(self):
        source = NandNetlist(
            2,
            [NandGate(Literal(0, True), Literal(1))],
            [Literal(2, True)],
        )
        lowered = source.materialize_inversions()
        self.assertEqual(source.evaluate_all(), lowered.evaluate_all())
        self.assertFalse(
            any(
                literal.inverted
                for gate in lowered.gates
                for literal in (gate.left, gate.right)
            )
        )
        self.assertFalse(any(output.inverted for output in lowered.outputs))

    def test_nand_mux_uses_compact_four_gate_mapping(self):
        builder = NandBuilder(3, structural_hash=True)
        mux = builder.mux(builder.input(0), builder.input(1), builder.input(2))
        netlist = builder.build([mux])
        self.assertEqual(netlist.num_gates, 4)
        for select in (False, True):
            for when_true in (False, True):
                for when_false in (False, True):
                    self.assertEqual(
                        netlist.evaluate((select, when_true, when_false))[0],
                        when_true if select else when_false,
                    )

    def setUp(self):
        # Two outputs: XOR and majority over three inputs.
        self.table = TruthTable(
            3,
            2,
            tuple(
                (
                    bool(sum(bits) % 2),
                    sum(bits) >= 2,
                )
                for bits in (
                    (False, False, False),
                    (False, False, True),
                    (False, True, False),
                    (False, True, True),
                    (True, False, False),
                    (True, False, True),
                    (True, True, False),
                    (True, True, True),
                )
            ),
        )

    def test_shannon_network_is_exact_and_uses_explicit_nands(self):
        netlist = shannon_initialize(self.table)
        self.assertEqual(netlist.evaluate_all(), self.table.rows)
        self.assertFalse(
            any(
                literal.inverted
                for gate in netlist.gates
                for literal in (gate.left, gate.right)
            )
        )

    def test_aager_round_trip_preserves_function(self):
        netlist = shannon_initialize(self.table)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "circuit.aag"
            netlist.write_aag(path)
            recovered = NandNetlist.read_aag(path)
        self.assertEqual(recovered.evaluate_all(), self.table.rows)

    def test_block_sparse_candidates_preserve_edges_and_reduce_parameters(self):
        netlist = shannon_initialize(self.table)
        structure = build_block_sparse_structure(netlist, block_size=2)
        dense_parameters = sum(
            2 * (netlist.num_inputs + gate_index + 1)
            for gate_index in range(netlist.num_gates)
        )
        self.assertLess(structure.parameter_count, dense_parameters)
        for gate_index, gate in enumerate(netlist.gates):
            node = netlist.gate_node(gate_index)
            self.assertIn(gate.left.node, structure.candidates[node])
            self.assertIn(gate.right.node, structure.candidates[node])

    def test_depth_width_embedding_preserves_symbolic_function(self):
        netlist = shannon_initialize(self.table)
        levels = netlist.levels()
        depth = max(levels.values()) + 2
        width = max(
            sum(value == level for value in levels.values())
            for level in range(1, max(levels.values()) + 1)
        )
        scheduled, assignment = schedule_to_architecture(netlist, depth, width)
        self.assertEqual(scheduled.evaluate_all(), self.table.rows)
        self.assertEqual(scheduled.num_gates, depth * width)
        for level in range(1, depth + 1):
            self.assertEqual(sum(value == level for value in assignment.values()), width)


class ExactificationTests(unittest.TestCase):
    def test_cube_patch_eliminates_every_output_error(self):
        table = TruthTable(
            3,
            1,
            tuple((index in {1, 3, 5, 7},) for index in range(8)),
        )
        builder = NandBuilder(table.num_inputs)
        wrong = builder.build([Literal.constant(False)])
        result = exactify(wrong, table, anneal_iterations=100, seed=7)
        self.assertGreater(result.errors_before, 0)
        self.assertEqual(result.errors_after, 0)
        self.assertEqual(result.netlist.evaluate_all(), table.rows)
        errors = set(result.outputs[0].error_rows)
        for cube in result.outputs[0].selected_cubes:
            for assignment in range(1 << table.num_inputs):
                if cube.covers(assignment):
                    self.assertIn(assignment, errors)

    def test_joint_multioutput_cover_shares_cube_assignments(self):
        rows = tuple(
            (index in {1, 2}, index in {1, 2}) for index in range(4)
        )
        table = TruthTable(2, 2, rows)
        builder = NandBuilder(2)
        wrong = builder.build(
            [Literal.constant(False), Literal.constant(False)]
        )
        result = exactify(wrong, table, anneal_iterations=100, seed=9)
        self.assertEqual(result.netlist.evaluate_all(), table.rows)
        self.assertTrue(
            set(result.outputs[0].selected_cubes)
            & set(result.outputs[1].selected_cubes)
        )

    def test_functional_hash_removes_nonstructural_duplicate(self):
        builder = NandBuilder(2, structural_hash=False)
        first = builder.nand(builder.input(0), builder.input(1))
        duplicate = builder.nand(builder.input(1), builder.input(0))
        output = builder.nand(first, duplicate)
        netlist = builder.build([output])
        rewritten = functional_hash_rewrite(netlist).netlist
        self.assertEqual(rewritten.evaluate_all(), netlist.evaluate_all())
        self.assertLess(rewritten.num_gates, netlist.num_gates)

    def test_replace_node_removes_bypassed_cone(self):
        builder = NandBuilder(2, structural_hash=False)
        first = builder.nand(builder.input(0), builder.input(1))
        second = builder.nand(first, first)
        netlist = builder.build([second])
        rewritten = replace_node(netlist, first.node, builder.input(0))
        self.assertLess(rewritten.num_gates, netlist.num_gates)

    def test_replace_gate_fanins_preserves_topology(self):
        builder = NandBuilder(2, structural_hash=False)
        first = builder.nand(builder.input(0), builder.input(1))
        second = builder.nand(first, first)
        netlist = builder.build([second])
        rewritten = replace_gate_fanins(
            netlist, second.node, builder.input(0), builder.input(1)
        )
        rewritten.validate()


class SearchTests(unittest.TestCase):
    def test_search_uses_equation_15_and_returns_lowest_visited_adp(self):
        def evaluator(config, parent):
            return ArchitectureEvaluation(
                config=config,
                discrete_errors=(config.depth + config.width) % 3,
                area=config.width * config.block_size,
                delay=config.depth,
                payload=0 if parent is None else int(parent.payload) + 1,
            )

        result = cumulative_mcts_search(
            ArchitectureConfig(10, 8, 6), evaluator, rounds=12, seed=3
        )
        self.assertEqual(result.best.adp, min(item.adp for item in result.history))
        item = result.history[0]
        expected = -0.5 * math.log(item.discrete_errors + 1) - 0.1 * math.log(
            item.adp + 1
        )
        self.assertAlmostEqual(architecture_reward(item), expected)

    def test_paper_search_candidates(self):
        candidates = set(cumulative_action_space(ArchitectureConfig(10, 10, 6), 10, 10))
        self.assertEqual(
            candidates,
            {
                ArchitectureConfig(9, 10, 6),
                ArchitectureConfig(11, 10, 6),
                ArchitectureConfig(10, 9, 6),
                ArchitectureConfig(10, 11, 6),
                ArchitectureConfig(10, 10, 4),
                ArchitectureConfig(10, 10, 8),
            },
        )

    def test_architecture_action_preserves_preferred_network(self):
        builder = NandBuilder(1, structural_hash=False)
        first = builder.nand(builder.input(0), builder.input(0))
        second = builder.nand(first, first)
        third = builder.nand(second, second)
        source = builder.build([third])
        parent, levels = schedule_to_architecture(source, 3, 2)
        rankings = tuple(
            ((gate.left.node,), (gate.right.node,)) for gate in parent.gates
        )
        child, child_levels = apply_architecture_action(
            parent,
            levels,
            rankings,
            tuple(1.0 for _ in parent.gates),
            5,
            2,
        )
        self.assertEqual(child.evaluate_all(), parent.evaluate_all())
        self.assertEqual(child.num_gates, 10)
        self.assertEqual(max(child_levels.values()), 5)


class FunctionalMetricTests(unittest.TestCase):
    def test_accuracy_is_assignment_level_not_bit_level(self):
        metrics = functional_metrics(
            ((False, False), (True, False)),
            ((False, True), (True, False)),
        )
        self.assertEqual(metrics.row_errors, 1)
        self.assertEqual(metrics.bit_errors, 1)
        self.assertEqual(metrics.accuracy, 0.5)


class SafeTrainingTests(unittest.TestCase):
    def test_straight_through_forward_is_exact_and_has_gradients(self):
        table = TruthTable(
            2,
            1,
            ((False,), (True,), (True,), (False,)),
        )
        symbolic = shannon_initialize(table)
        structure = build_block_sparse_structure(symbolic, block_size=4)
        model = PaperNASCOCircuit(symbolic, structure, initialization_strength=12.0)
        inputs = torch.tensor(
            [table.input_bits(row) for row in range(len(table.rows))],
            dtype=torch.float32,
        )
        predictions = model(inputs, hard=False, straight_through=True)
        expected = torch.tensor(table.rows, dtype=torch.float32)
        self.assertTrue(torch.equal(predictions, expected))
        predictions.sum().backward()
        self.assertTrue(
            any(parameter.grad is not None for parameter in model.parameters())
        )

    def test_safe_checkpoint_retains_exact_symbolic_initialization(self):
        table = TruthTable(
            2,
            1,
            ((False,), (True,), (True,), (False,)),
        )
        symbolic = shannon_initialize(table)
        depth, width = baseline_dimensions(symbolic)
        from nasco.search import ArchitectureConfig

        result = train_configuration(
            table,
            symbolic,
            ArchitectureConfig(depth=depth, width=width, block_size=4),
            iterations=1,
            beta=100.0,
            safe_checkpoint_interval=1,
            device="cpu",
            seed=3,
        )
        self.assertEqual(result.discrete_error_rows, 0)
        self.assertEqual(result.discrete.evaluate_all(), table.rows)
        self.assertIn(result.selected_iteration, (0, 1))

    def test_dc_backprop_discrete_forward_matches_netlist(self):
        torch.manual_seed(4)
        model = DCBackpropAIG(2, 2, depth=2, width=3)
        inputs = torch.tensor(
            [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
        )
        targets = torch.tensor(
            [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
        )
        loss, state = model.dont_care_loss(inputs, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        circuit_rows = model.to_netlist().evaluate_all()
        model_rows = tuple(
            tuple(value > 0 for value in row)
            for row in state.discrete_outputs.detach().tolist()
        )
        self.assertEqual(circuit_rows, model_rows)

    def test_explicit_and_aggregate_dc_backprop_match(self):
        torch.manual_seed(8)
        explicit = DCBackpropAIG(
            2, 2, depth=3, width=2, backprop_mode="explicit"
        )
        aggregate = DCBackpropAIG(
            2, 2, depth=3, width=2, backprop_mode="aggregate"
        )
        aggregate.load_state_dict(explicit.state_dict())
        inputs = torch.tensor(
            [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
        )
        targets = torch.tensor(
            [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]]
        )
        explicit_loss, _ = explicit.dont_care_loss(inputs, targets)
        aggregate_loss, _ = aggregate.dont_care_loss(inputs, targets)
        explicit_loss.backward()
        aggregate_loss.backward()
        self.assertTrue(torch.allclose(explicit_loss, aggregate_loss, atol=1e-6))
        for explicit_parameter, aggregate_parameter in zip(
            explicit.parameters(), aggregate.parameters()
        ):
            self.assertTrue(
                torch.allclose(
                    explicit_parameter.grad, aggregate_parameter.grad, atol=1e-6
                )
            )


class TruthTableReaderTests(unittest.TestCase):
    def test_unflipped_output_major_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "xor.truth"
            path.write_text("0110\n")
            table = read_truth_table(path, truth_flip=False)
        self.assertEqual(table.num_inputs, 2)
        self.assertEqual(table.rows, ((False,), (True,), (True,), (False,)))

    def test_structural_two_bit_multipliers(self):
        expected = tuple(
            tuple(bool(((row >> 2) * (row & 3)) & (1 << bit)) for bit in range(3, -1, -1))
            for row in range(16)
        )
        self.assertEqual(wallace_multiplier(2).evaluate_all(), expected)
        self.assertEqual(array_multiplier(2).evaluate_all(), expected)
        self.assertEqual(dadda_multiplier(2).evaluate_all(), expected)


if __name__ == "__main__":
    unittest.main()
