"""Don't-care-based backpropagation for layered differentiable AIGs."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .netlist import Literal, NandBuilder, NandNetlist


@dataclass
class DCForwardState:
    discrete_outputs: torch.Tensor
    soft_output_fanins: torch.Tensor
    output_probabilities: torch.Tensor
    gate_fanins: tuple[torch.Tensor, ...]
    soft_gate_fanins: tuple[torch.Tensor, ...]
    gate_probabilities: tuple[torch.Tensor, ...]


class DCBackpropAIG(nn.Module):
    """Layered AND network with discrete forward and don't-care targets."""

    def __init__(
        self,
        num_inputs: int,
        num_outputs: int,
        depth: int,
        width: int,
        temperature: float = 1.0,
        loss_reduction: str = "sum_nodes",
        init_std: float = 1.0,
        backprop_mode: str = "explicit",
    ) -> None:
        super().__init__()
        if min(num_inputs, num_outputs, depth, width) < 1:
            raise ValueError("AIG dimensions must be positive")
        self.num_inputs = int(num_inputs)
        self.num_outputs = int(num_outputs)
        self.depth = int(depth)
        self.width = int(width)
        self.temperature = float(temperature)
        self.init_std = float(init_std)
        if self.init_std <= 0:
            raise ValueError("initialization standard deviation must be positive")
        if loss_reduction not in {"sum_nodes", "mean_slots", "separate_care"}:
            raise ValueError(f"unsupported loss reduction: {loss_reduction}")
        self.loss_reduction = loss_reduction
        if backprop_mode not in {"explicit", "aggregate"}:
            raise ValueError(f"unsupported backpropagation mode: {backprop_mode}")
        self.backprop_mode = backprop_mode
        self.layer_logits = nn.ParameterList()
        candidates = self.num_inputs
        for _ in range(self.depth):
            self.layer_logits.append(
                nn.Parameter(torch.empty(self.width, 2, 2 * candidates))
            )
            candidates += self.width
        self.output_logits = nn.Parameter(
            torch.empty(self.num_outputs, 2 * candidates)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for parameter in self.parameters():
            nn.init.normal_(parameter, mean=0.0, std=self.init_std)

    def _probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.softmax(logits / self.temperature, dim=-1)

    @staticmethod
    def _candidate_values(values: torch.Tensor) -> torch.Tensor:
        return torch.cat((values, -values), dim=1)

    def forward_state(self, inputs: torch.Tensor) -> DCForwardState:
        if inputs.ndim != 2 or inputs.shape[1] != self.num_inputs:
            raise ValueError("input tensor has the wrong shape")
        values = inputs
        gate_fanins = []
        soft_gate_fanins = []
        gate_probabilities = []
        for logits in self.layer_logits:
            probabilities = self._probabilities(logits)
            candidates = self._candidate_values(values)
            choices = logits.argmax(dim=2)
            selected = candidates[:, choices.reshape(-1)].reshape(
                inputs.shape[0], self.width, 2
            )
            soft = torch.einsum("bc,wpc->bwp", candidates, probabilities)
            outputs = torch.where(
                (selected[:, :, 0] > 0) & (selected[:, :, 1] > 0),
                torch.ones_like(selected[:, :, 0]),
                -torch.ones_like(selected[:, :, 0]),
            )
            gate_fanins.append(selected)
            soft_gate_fanins.append(soft)
            gate_probabilities.append(probabilities)
            values = torch.cat((values, outputs), dim=1)

        output_probabilities = self._probabilities(self.output_logits)
        output_candidates = self._candidate_values(values)
        output_choices = self.output_logits.argmax(dim=1)
        discrete_outputs = output_candidates[:, output_choices]
        soft_output_fanins = torch.einsum(
            "bc,oc->bo", output_candidates, output_probabilities
        )
        return DCForwardState(
            discrete_outputs=discrete_outputs,
            soft_output_fanins=soft_output_fanins,
            output_probabilities=output_probabilities,
            gate_fanins=tuple(gate_fanins),
            soft_gate_fanins=tuple(soft_gate_fanins),
            gate_probabilities=tuple(gate_probabilities),
        )

    def _desired_fanins_aggregate(
        self, state: DCForwardState, targets: torch.Tensor
    ) -> list[torch.Tensor]:
        """Compute desired fanins after algebraically merging potential fanouts."""

        total_nodes = self.num_inputs + self.depth * self.width
        with torch.no_grad():
            output_probabilities = state.output_probabilities.detach()
            positive = output_probabilities[:, :total_nodes]
            negative = output_probabilities[:, total_nodes:]
            desired_numerator = targets @ (positive - negative)
            relevance = (positive + negative).sum(dim=0)
            desired_fanins: list[torch.Tensor | None] = [None] * self.depth

            for layer_index in reversed(range(self.depth)):
                before = self.num_inputs + layer_index * self.width
                start = before
                end = before + self.width
                layer_relevance = relevance[start:end]
                safe_relevance = torch.where(
                    layer_relevance > 0,
                    layer_relevance,
                    torch.ones_like(layer_relevance),
                )
                desired_output = desired_numerator[:, start:end] / safe_relevance
                desired_output = torch.where(
                    layer_relevance.unsqueeze(0) > 0,
                    desired_output,
                    torch.zeros_like(desired_output),
                )
                fanins = state.gate_fanins[layer_index].detach()
                first = fanins[:, :, 0]
                second = fanins[:, :, 1]
                first_dc = ((desired_output < 0) | (first > 0)) & (second < 0)
                second_dc = ((desired_output < 0) | (second > 0)) & (first < 0)
                desired_first = torch.where(
                    first_dc, torch.zeros_like(desired_output), desired_output
                )
                desired_second = torch.where(
                    second_dc, torch.zeros_like(desired_output), desired_output
                )
                desired = torch.stack((desired_first, desired_second), dim=2)
                desired_fanins[layer_index] = desired

                probabilities = state.gate_probabilities[layer_index].detach()
                pos = probabilities[:, :, :before]
                neg = probabilities[:, :, before:]
                weighted_delta = (pos - neg) * layer_relevance[:, None, None]
                contribution = torch.einsum(
                    "bwp,wpc->bc", desired, weighted_delta
                )
                relevance_contribution = (
                    (pos + neg) * layer_relevance[:, None, None]
                ).sum(dim=(0, 1))
                desired_numerator = torch.cat(
                    (
                        desired_numerator[:, :before] + contribution,
                        desired_numerator[:, before:],
                    ),
                    dim=1,
                )
                relevance = torch.cat(
                    (
                        relevance[:before] + relevance_contribution,
                        relevance[before:],
                    ),
                    dim=0,
                )
        if any(desired is None for desired in desired_fanins):
            raise RuntimeError("failed to derive desired values for every internal layer")
        return [desired for desired in desired_fanins if desired is not None]

    def _desired_fanins_explicit(
        self, state: DCForwardState, targets: torch.Tensor
    ) -> list[torch.Tensor]:
        """Implement the paper's m[p,q,c,d] propagation without aggregation."""

        total_nodes = self.num_inputs + self.depth * self.width
        internal_slots = self.depth * self.width * 2
        total_slots = internal_slots + self.num_outputs
        with torch.no_grad():
            # m[p, k, d] stores the weight product from node p to fanin slot k.
            weight_products = targets.new_zeros(total_nodes, total_slots, 2)
            output_probabilities = state.output_probabilities.detach()
            output_slice = slice(internal_slots, total_slots)
            weight_products[:, output_slice, 0] = output_probabilities[
                :, :total_nodes
            ].transpose(0, 1)
            weight_products[:, output_slice, 1] = output_probabilities[
                :, total_nodes:
            ].transpose(0, 1)

            desired_slots = targets.new_zeros(
                targets.shape[0], total_slots
            )
            desired_slots[:, output_slice] = targets
            desired_fanins: list[torch.Tensor | None] = [None] * self.depth

            for layer_index in reversed(range(self.depth)):
                before = self.num_inputs + layer_index * self.width
                start = before
                end = before + self.width
                layer_products = weight_products[start:end]
                relevance = layer_products.sum(dim=(1, 2))
                signed_products = layer_products[:, :, 0] - layer_products[:, :, 1]
                numerator = torch.einsum(
                    "wk,bk->bw", signed_products, desired_slots
                )
                safe_relevance = torch.where(
                    relevance > 0, relevance, torch.ones_like(relevance)
                )
                desired_output = numerator / safe_relevance.unsqueeze(0)
                desired_output = torch.where(
                    relevance.unsqueeze(0) > 0,
                    desired_output,
                    torch.zeros_like(desired_output),
                )

                fanins = state.gate_fanins[layer_index].detach()
                first = fanins[:, :, 0]
                second = fanins[:, :, 1]
                first_dc = ((desired_output < 0) | (first > 0)) & (second < 0)
                second_dc = ((desired_output < 0) | (second > 0)) & (first < 0)
                desired = torch.stack(
                    (
                        torch.where(
                            first_dc, torch.zeros_like(desired_output), desired_output
                        ),
                        torch.where(
                            second_dc, torch.zeros_like(desired_output), desired_output
                        ),
                    ),
                    dim=2,
                )
                desired_fanins[layer_index] = desired

                slot_start = layer_index * self.width * 2
                slot_end = slot_start + self.width * 2
                desired_slots[:, slot_start:slot_end] = desired.reshape(
                    targets.shape[0], -1
                )
                probabilities = state.gate_probabilities[layer_index].detach()
                positive = probabilities[:, :, :before]
                negative = probabilities[:, :, before:]
                scale = relevance[:, None, None]
                weight_products[:before, slot_start:slot_end, 0] = (
                    positive * scale
                ).permute(2, 0, 1).reshape(before, -1)
                weight_products[:before, slot_start:slot_end, 1] = (
                    negative * scale
                ).permute(2, 0, 1).reshape(before, -1)

        if any(desired is None for desired in desired_fanins):
            raise RuntimeError("failed to derive desired values for every internal layer")
        return [desired for desired in desired_fanins if desired is not None]

    def dont_care_loss(self, inputs: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, DCForwardState]:
        """Compute Algorithm 1 desired fanins and the care-weighted loss."""

        state = self.forward_state(inputs)
        batch_size = inputs.shape[0]
        if self.backprop_mode == "explicit":
            desired_fanins = self._desired_fanins_explicit(state, targets)
        else:
            desired_fanins = self._desired_fanins_aggregate(state, targets)

        output_squared = (state.soft_output_fanins - targets).pow(2)
        internal_sum = inputs.new_tensor(0.0)
        care_count = inputs.new_tensor(0.0)
        for soft, desired in zip(state.soft_gate_fanins, desired_fanins):
            if desired is None:
                continue
            care = desired.abs()
            signs = torch.sign(desired)
            internal_sum = internal_sum + (care * (soft - signs).pow(2)).sum()
            care_count = care_count + care.sum()
        if self.loss_reduction == "separate_care":
            loss = output_squared.mean() + internal_sum / care_count.clamp_min(1.0)
        elif self.loss_reduction == "mean_slots":
            slot_count = output_squared.numel() + sum(
                soft.numel() for soft in state.soft_gate_fanins
            )
            loss = (output_squared.sum() + internal_sum) / slot_count
        else:
            # The paper defines the objective as a sum of per-node MSE losses.
            loss = (output_squared.sum() + internal_sum) / batch_size
        return loss, state

    def to_netlist(self) -> NandNetlist:
        """Discretize argmax fanins into an AIG represented by NAND literals."""

        builder = NandBuilder(self.num_inputs, structural_hash=True)
        signals = [builder.input(index) for index in range(self.num_inputs)]

        def selected_literal(choice: int, candidates: list[Literal]) -> Literal:
            count = len(candidates)
            base = candidates[choice % count]
            return ~base if choice >= count else base

        for logits in self.layer_logits:
            candidates = list(signals)
            choices = logits.argmax(dim=2).detach().cpu().tolist()
            for first_choice, second_choice in choices:
                first = selected_literal(first_choice, candidates)
                second = selected_literal(second_choice, candidates)
                # The learned node is AND; NandBuilder returns its complement.
                signals.append(~builder.nand(first, second))
        output_choices = self.output_logits.argmax(dim=1).detach().cpu().tolist()
        outputs = [selected_literal(choice, signals) for choice in output_choices]
        return builder.build(outputs).prune()
