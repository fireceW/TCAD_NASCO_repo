"""MCTS architecture search matching Algorithm 2 of the NASCO paper."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable

from .netlist import NandNetlist


@dataclass(frozen=True)
class ArchitectureConfig:
    depth: int
    width: int
    block_size: int
    connection_organization: str = "cut_boundary"


@dataclass(frozen=True)
class ArchitectureEvaluation:
    config: ArchitectureConfig
    discrete_errors: int
    area: float
    delay: float
    circuit: NandNetlist | None = None
    payload: object | None = None
    valid: bool = True

    @property
    def adp(self) -> float:
        return self.area * self.delay


@dataclass(frozen=True)
class SearchResult:
    best: ArchitectureEvaluation
    history: tuple[ArchitectureEvaluation, ...]


def cumulative_action_space(
    config: ArchitectureConfig,
    baseline_depth: int,
    baseline_width: int,
    scale_min: float = 0.7,
    scale_max: float = 1.5,
    seen: set[ArchitectureConfig] | None = None,
) -> tuple[ArchitectureConfig, ...]:
    depth_min = max(2, math.ceil(scale_min * baseline_depth))
    depth_max = math.ceil(scale_max * baseline_depth)
    width_min = max(2, math.ceil(scale_min * baseline_width))
    width_max = math.ceil(scale_max * baseline_width)
    seen = set() if seen is None else set(seen)
    actions = []
    for factor in (0.9, 1.1):
        depth = math.ceil(config.depth * factor)
        candidate = ArchitectureConfig(depth, config.width, config.block_size)
        if depth_min <= depth <= depth_max and candidate != config and candidate not in seen:
            actions.append(candidate)
        width = math.ceil(config.width * factor)
        candidate = ArchitectureConfig(config.depth, width, config.block_size)
        if width_min <= width <= width_max and candidate != config and candidate not in seen:
            actions.append(candidate)
    for block_size in (4, 6, 8):
        candidate = ArchitectureConfig(config.depth, config.width, block_size)
        if candidate != config and candidate not in seen:
            actions.append(candidate)
    return tuple(actions)


def cumulative_mcts_search(
    initial_config: ArchitectureConfig,
    evaluator: Callable[
        [ArchitectureConfig, ArchitectureEvaluation | None],
        ArchitectureEvaluation,
    ],
    rounds: int = 30,
    max_depth: int = 8,
    exploration: float = 1.4,
    mismatch_weight: float = 0.5,
    hardware_weight: float = 0.1,
    scale_min: float = 0.7,
    scale_max: float = 1.5,
    seed: int = 0,
) -> SearchResult:
    if rounds < 1 or max_depth < 1:
        raise ValueError("rounds and max_depth must be positive")
    random_source = random.Random(seed)
    initial_evaluation = evaluator(initial_config, None)
    if initial_evaluation.config != initial_config:
        raise ValueError("evaluator returned a result for a different config")
    root = _Node(
        (initial_config,),
        evaluation=initial_evaluation,
    )
    history = [initial_evaluation]
    initial_reward = architecture_reward(
        initial_evaluation,
        mismatch_weight=mismatch_weight,
        hardware_weight=hardware_weight,
    )
    root.visits = 1
    root.total_reward = initial_reward
    root.reward = initial_reward

    for _ in range(rounds - 1):
        node = root
        path = [root]
        child = None
        while len(node.choices) - 1 < max_depth and node.evaluation.valid:
            current = node.choices[-1]
            seen_children = set(node.children)
            unexpanded = cumulative_action_space(
                current,
                initial_config.depth,
                initial_config.width,
                scale_min=scale_min,
                scale_max=scale_max,
                seen=seen_children,
            )
            if unexpanded:
                choice = random_source.choice(unexpanded)
                child = _Node(node.choices + (choice,), parent=node)
                node.children[choice] = child
                node = child
                path.append(node)
                break
            if not node.children:
                break
            node = max(
                node.children.values(),
                key=lambda candidate: candidate.average_reward
                + exploration
                * math.sqrt(
                    math.log(node.visits + 1.0) / (candidate.visits + 1.0)
                ),
            )
            path.append(node)
        if child is None:
            reward = node.reward
        else:
            evaluation = evaluator(child.choices[-1], child.parent.evaluation)
            if evaluation.config != child.choices[-1]:
                raise ValueError("evaluator returned a result for a different config")
            child.evaluation = evaluation
            history.append(evaluation)
            reward = architecture_reward(
                evaluation,
                mismatch_weight=mismatch_weight,
                hardware_weight=hardware_weight,
            )
            child.reward = reward
        for visited in path:
            visited.visits += 1
            visited.total_reward += reward

    valid_history = [item for item in history if item.valid]
    if not valid_history:
        raise RuntimeError("MCTS did not evaluate a valid architecture")
    best = min(valid_history, key=lambda item: (item.adp, item.discrete_errors))
    return SearchResult(best=best, history=tuple(history))


@dataclass
class _Node:
    choices: tuple[object, ...]
    parent: "_Node | None" = None
    visits: int = 0
    total_reward: float = 0.0
    children: dict[object, "_Node"] = field(default_factory=dict)
    evaluation: ArchitectureEvaluation | None = None
    reward: float = 0.0

    @property
    def average_reward(self) -> float:
        return self.total_reward / self.visits if self.visits else 0.0


def architecture_reward(
    evaluation: ArchitectureEvaluation,
    mismatch_weight: float = 0.5,
    hardware_weight: float = 0.1,
) -> float:
    """Equation (15): mismatch penalty plus final-exact-circuit ADP."""

    return -mismatch_weight * math.log(evaluation.discrete_errors + 1.0) - (
        hardware_weight * math.log(evaluation.adp + 1.0)
    )
