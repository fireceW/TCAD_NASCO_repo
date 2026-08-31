"""Paper-aligned NASCO synthesis components.

The package implements the stages described in the NASCO paper: symbolic
initialization, block-sparse differentiable training, counterexample-guided
exactification, and MCTS architecture search.
"""

from .blocks import (
    BlockSparseStructure,
    build_block_sparse_structure,
    schedule_to_architecture,
)
from .exactification import ExactificationResult, exactify
from .metrics import FunctionalMetrics, functional_metrics
from .netlist import Literal, NandBuilder, NandNetlist
from .symbolic import TruthTable, read_truth_table, shannon_initialize

__all__ = [
    "BlockSparseStructure",
    "ExactificationResult",
    "FunctionalMetrics",
    "Literal",
    "NandBuilder",
    "NandNetlist",
    "TruthTable",
    "build_block_sparse_structure",
    "exactify",
    "functional_metrics",
    "read_truth_table",
    "schedule_to_architecture",
    "shannon_initialize",
]
