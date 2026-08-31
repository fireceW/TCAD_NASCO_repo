"""Block-sparse differentiable NAND circuit used by the paper pipeline."""

from __future__ import annotations

import hashlib
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import BlockSparseStructure
from .netlist import Literal, NandBuilder, NandNetlist


class PaperNASCOCircuit(nn.Module):
    """Port-aware Gumbel-Softmax relaxation of a symbolic NAND DAG.

    Each NAND input port independently selects a candidate signal. Candidate
    sets are the block-sparse sets from Eqs. (5)--(7),
    rather than all preceding nodes as in the recovered legacy model.
    """

    def __init__(
        self,
        symbolic: NandNetlist,
        structure: BlockSparseStructure,
        tau: float = 0.9,
        initialization_strength: float = 6.0,
    ) -> None:
        super().__init__()
        if set(structure.candidates) != {
            symbolic.gate_node(index) for index in range(symbolic.num_gates)
        }:
            raise ValueError("block structure does not match symbolic network")
        self.symbolic = symbolic
        self.structure = structure
        self.tau = float(tau)
        self.gate_nodes = tuple(
            symbolic.gate_node(index) for index in range(symbolic.num_gates)
        )
        self.gate_candidates = tuple(
            structure.candidates[node] for node in self.gate_nodes
        )

        # Gates on the same logic level have no dependencies among themselves.
        # Grouping them turns hundreds of tiny per-gate CUDA operations into a
        # small number of batched gathers and reductions while preserving the
        # same block-sparse candidate sets and differentiable NAND equations.
        levels = symbolic.levels()
        grouped_gate_indices: dict[int, list[int]] = {}
        for gate_index, node in enumerate(self.gate_nodes):
            grouped_gate_indices.setdefault(levels[node], []).append(gate_index)
        self.level_gate_indices = tuple(
            tuple(grouped_gate_indices[level])
            for level in sorted(grouped_gate_indices)
        )
        self.level_port_logits = nn.ParameterList()
        self._level_candidate_buffer_names = []
        self._level_valid_buffer_names = []
        self._level_node_buffer_names = []
        self._gate_position: dict[int, tuple[int, int]] = {}
        constant_zero_index = symbolic.num_inputs + symbolic.num_gates
        for level_index, gate_indices in enumerate(self.level_gate_indices):
            max_candidates = max(
                len(self.gate_candidates[index]) for index in gate_indices
            )
            logits = torch.zeros(len(gate_indices), 2, max_candidates)
            candidate_rows = []
            valid_rows = []
            for position, gate_index in enumerate(gate_indices):
                self._gate_position[gate_index] = (level_index, position)
                candidates = self.gate_candidates[gate_index]
                padding = max_candidates - len(candidates)
                candidate_rows.append(
                    [
                        constant_zero_index if candidate is None else candidate
                        for candidate in candidates
                    ]
                    + [constant_zero_index] * padding
                )
                valid_rows.append(
                    [True] * len(candidates) + [False] * padding
                )
                gate = symbolic.gates[gate_index]
                for port, literal in enumerate((gate.left, gate.right)):
                    if literal.inverted:
                        raise ValueError(
                            "paper model requires NOT to be represented by a NAND gate"
                        )
                    candidate_index = candidates.index(literal.node)
                    logits[position, port, candidate_index] = initialization_strength
            self.level_port_logits.append(nn.Parameter(logits))
            candidate_name = f"_level_candidates_{level_index}"
            valid_name = f"_level_valid_{level_index}"
            node_name = f"_level_nodes_{level_index}"
            self.register_buffer(
                candidate_name,
                torch.tensor(candidate_rows, dtype=torch.long),
            )
            self.register_buffer(
                valid_name,
                torch.tensor(valid_rows, dtype=torch.bool),
            )
            self.register_buffer(
                node_name,
                torch.tensor(
                    [self.gate_nodes[index] for index in gate_indices],
                    dtype=torch.long,
                ),
            )
            self._level_candidate_buffer_names.append(candidate_name)
            self._level_valid_buffer_names.append(valid_name)
            self._level_node_buffer_names.append(node_name)

    def _level_candidates(self, level_index: int) -> torch.Tensor:
        return getattr(self, self._level_candidate_buffer_names[level_index])

    def _level_valid(self, level_index: int) -> torch.Tensor:
        return getattr(self, self._level_valid_buffer_names[level_index])

    def _level_nodes(self, level_index: int) -> torch.Tensor:
        return getattr(self, self._level_node_buffer_names[level_index])

    def _gate_logits(self, gate_index: int) -> torch.Tensor:
        level_index, position = self._gate_position[gate_index]
        candidates = self.gate_candidates[gate_index]
        return self.level_port_logits[level_index][position, :, : len(candidates)]

    def _signal_signatures(self, preferred: bool = False) -> dict[int | None, bytes]:
        signatures: dict[int | None, bytes] = {
            None: hashlib.sha256(b"constant-zero").digest()
        }
        for node in range(self.symbolic.num_inputs):
            signatures[node] = hashlib.sha256(
                b"input" + node.to_bytes(4, "little")
            ).digest()

        def literal_signature(literal: Literal) -> bytes:
            signature = signatures[literal.node]
            if literal.inverted:
                return hashlib.sha256(b"invert" + signature).digest()
            return signature

        for gate_index, gate in enumerate(self.symbolic.gates):
            if preferred:
                candidates = self.gate_candidates[gate_index]
                logits = self._gate_logits(gate_index)
                left_literal = self._chosen_literal(logits[0], candidates)
                right_literal = self._chosen_literal(logits[1], candidates)
            else:
                left_literal = gate.left
                right_literal = gate.right
            left = literal_signature(left_literal)
            right = literal_signature(right_literal)
            low, high = sorted((left, right))
            signatures[self.symbolic.gate_node(gate_index)] = hashlib.sha256(
                b"nand" + low + high
            ).digest()
        return signatures

    def export_logit_snapshot(self) -> dict[tuple[bytes, int, int, bytes], float]:
        signatures = self._signal_signatures(preferred=True)
        occurrences: dict[bytes, int] = {}
        snapshot = {}
        for gate_index, candidates in enumerate(self.gate_candidates):
            node = self.gate_nodes[gate_index]
            gate_signature = signatures[node]
            occurrence = occurrences.get(gate_signature, 0)
            occurrences[gate_signature] = occurrence + 1
            logits = self._gate_logits(gate_index).detach().cpu()
            for port in range(2):
                for candidate_index, candidate in enumerate(candidates):
                    snapshot[
                        (gate_signature, occurrence, port, signatures[candidate])
                    ] = float(logits[port, candidate_index].item())
        return snapshot

    def load_compatible_logits(
        self,
        snapshot: dict[tuple[bytes, int, int, bytes], float],
        standard_deviation: float = 0.01,
    ) -> None:
        signatures = self._signal_signatures()
        occurrences: dict[bytes, int] = {}
        with torch.no_grad():
            for parameter in self.level_port_logits:
                parameter.normal_(mean=0.0, std=standard_deviation)
            for gate_index, candidates in enumerate(self.gate_candidates):
                node = self.gate_nodes[gate_index]
                gate_signature = signatures[node]
                occurrence = occurrences.get(gate_signature, 0)
                occurrences[gate_signature] = occurrence + 1
                logits = self._gate_logits(gate_index)
                for port in range(2):
                    for candidate_index, candidate in enumerate(candidates):
                        key = (
                            gate_signature,
                            occurrence,
                            port,
                            signatures[candidate],
                        )
                        if key in snapshot:
                            logits[port, candidate_index] = snapshot[key]

    @staticmethod
    def _selection(logits: torch.Tensor, tau: float, hard: bool) -> torch.Tensor:
        flattened = logits.reshape(-1)
        if hard:
            index = int(torch.argmax(flattened).item())
            result = torch.zeros_like(flattened)
            result[index] = 1.0
            return result.reshape_as(logits)
        return F.gumbel_softmax(flattened, tau=tau, hard=False).reshape_as(logits)

    @staticmethod
    def _candidate_tensor(
        candidates: Sequence[int | None],
        values: Sequence[torch.Tensor],
        reference: torch.Tensor,
    ) -> torch.Tensor:
        signals = []
        for candidate in candidates:
            if candidate is None:
                signals.append(torch.zeros_like(reference))
            else:
                signals.append(values[candidate])
        return torch.stack(signals, dim=1)

    def forward(
        self,
        inputs: torch.Tensor,
        hard: bool | None = None,
        straight_through: bool = False,
    ) -> torch.Tensor:
        if inputs.ndim != 2 or inputs.shape[1] != self.symbolic.num_inputs:
            raise ValueError("input tensor has the wrong shape")
        if hard is None:
            hard = not self.training
        batch_size = inputs.shape[0]
        node_count = self.symbolic.num_inputs + self.symbolic.num_gates
        values = inputs.new_zeros((batch_size, node_count + 1))
        input_indices = torch.arange(
            self.symbolic.num_inputs, device=inputs.device
        )
        values = values.index_copy(1, input_indices, inputs)

        for level_index, _gate_indices in enumerate(self.level_gate_indices):
            candidate_indices = self._level_candidates(level_index)
            logits = self.level_port_logits[level_index]
            valid = self._level_valid(level_index).unsqueeze(1)
            masked_logits = logits.masked_fill(~valid, float("-inf"))
            if hard:
                selected = masked_logits.argmax(dim=2, keepdim=True)
                weights = torch.zeros_like(masked_logits).scatter_(
                    2, selected, 1.0
                )
            elif straight_through:
                # Keep exact Boolean values in the forward pass while using the
                # deterministic softmax relaxation as the backward surrogate.
                soft_weights = torch.softmax(masked_logits / self.tau, dim=2)
                selected = masked_logits.argmax(dim=2, keepdim=True)
                hard_weights = torch.zeros_like(masked_logits).scatter_(
                    2, selected, 1.0
                )
                weights = hard_weights - soft_weights.detach() + soft_weights
            else:
                weights = F.gumbel_softmax(
                    masked_logits,
                    tau=self.tau,
                    hard=False,
                    dim=2,
                )
            candidate_values = values[:, candidate_indices]
            port_values = torch.einsum("bgc,gpc->bgp", candidate_values, weights)
            gate_values = 1.0 - port_values[:, :, 0] * port_values[:, :, 1]
            node_indices = self._level_nodes(level_index)
            values = values.index_copy(1, node_indices, gate_values)

        outputs = []
        reference = inputs[:, 0]
        for literal in self.symbolic.outputs:
            if literal.node is None:
                value = (
                    torch.ones_like(reference)
                    if literal.inverted
                    else torch.zeros_like(reference)
                )
            else:
                value = values[:, literal.node]
                if literal.inverted:
                    value = 1.0 - value
            outputs.append(value)
        return torch.stack(outputs, dim=1)

    def effective_node_count(self) -> torch.Tensor:
        return self._node_usage()[self.symbolic.num_inputs :].sum()

    def _node_usage(self) -> torch.Tensor:
        reference_parameter = self.level_port_logits[0]
        device = reference_parameter.device
        dtype = reference_parameter.dtype
        node_count = self.symbolic.num_inputs + self.symbolic.num_gates
        usage = torch.zeros(node_count, device=device, dtype=dtype)
        output_nodes = [
            literal.node
            for literal in self.symbolic.outputs
            if literal.node is not None
        ]
        if output_nodes:
            output_indices = torch.tensor(
                output_nodes, dtype=torch.long, device=device
            )
            usage = usage.index_fill(0, output_indices, 1.0)

        for level_index in reversed(range(len(self.level_gate_indices))):
            valid = self._level_valid(level_index).unsqueeze(1)
            logits = self.level_port_logits[level_index]
            probabilities = torch.softmax(
                logits.masked_fill(~valid, float("-inf")), dim=2
            )
            node_indices = self._level_nodes(level_index)
            gate_usage = usage[node_indices].reshape(-1, 1, 1)
            contribution = gate_usage * probabilities
            source_indices = self._level_candidates(level_index).unsqueeze(1).expand(
                -1, 2, -1
            )
            expanded_valid = valid.expand_as(contribution) & (
                source_indices != node_count
            )
            if expanded_valid.any():
                indices = source_indices[expanded_valid]
                survival = 1.0 - usage
                survival = survival.scatter_reduce(
                    0,
                    indices,
                    1.0 - contribution[expanded_valid],
                    reduce="prod",
                    include_self=True,
                )
                usage = 1.0 - survival
        return usage

    def export_gate_activities(self) -> tuple[float, ...]:
        usage = self._node_usage().detach().cpu()
        return tuple(
            float(usage[node].item()) for node in self.gate_nodes
        )

    def export_fanin_rankings(
        self,
    ) -> tuple[tuple[tuple[int | None, ...], ...], ...]:
        rankings = []
        for gate_index, candidates in enumerate(self.gate_candidates):
            logits = self._gate_logits(gate_index).detach().cpu()
            ports = []
            for port in range(2):
                order = torch.argsort(logits[port], descending=True).tolist()
                ports.append(tuple(candidates[index] for index in order))
            rankings.append(tuple(ports))
        return tuple(rankings)

    @staticmethod
    def _chosen_literal(
        logits: torch.Tensor, candidates: Sequence[int | None]
    ) -> Literal:
        flat_index = int(torch.argmax(logits.reshape(-1)).item())
        choice_count = logits.shape[0]
        if not 0 <= flat_index < choice_count:
            raise AssertionError("selection index is out of range")
        return Literal(candidates[flat_index])

    def discretize(self) -> NandNetlist:
        """Take port-wise argmax decisions and prune disconnected gates."""

        builder = NandBuilder(self.symbolic.num_inputs, structural_hash=False)
        for gate_index, candidates in enumerate(self.gate_candidates):
            logits = self._gate_logits(gate_index)
            left = self._chosen_literal(logits[0], candidates)
            right = self._chosen_literal(logits[1], candidates)
            builder.nand(left, right)
        return builder.build(self.symbolic.outputs).prune()
