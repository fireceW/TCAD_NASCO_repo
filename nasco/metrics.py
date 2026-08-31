"""Functional metrics with the assignment-level semantics used by the paper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class FunctionalMetrics:
    assignment_count: int
    row_errors: int
    bit_errors: int

    @property
    def accuracy(self) -> float:
        return 1.0 - self.row_errors / self.assignment_count


def functional_metrics(
    predictions: Sequence[Sequence[bool]],
    targets: Sequence[Sequence[bool]],
) -> FunctionalMetrics:
    """Count erroneous assignments and bits without conflating the metrics."""

    if len(predictions) != len(targets) or not targets:
        raise ValueError("prediction and target rows must have equal nonzero length")
    row_errors = 0
    bit_errors = 0
    for prediction, target in zip(predictions, targets):
        if len(prediction) != len(target):
            raise ValueError("prediction and target output widths differ")
        mismatches = sum(left != right for left, right in zip(prediction, target))
        row_errors += bool(mismatches)
        bit_errors += mismatches
    return FunctionalMetrics(len(targets), row_errors, bit_errors)
