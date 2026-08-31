# NASCO

NASCO is a neural-symbolic differentiable synthesis framework that converts a
complete truth table into a functionally exact NAND circuit. This repository
implements the method described in *From Truth Tables to Exact Circuits: A
Neural-Symbolic Differentiable Circuit Generation Framework*.

NASCO combines neural optimization with symbolic reasoning to explore compact
circuit structures while preserving functional correctness. It provides an
end-to-end workflow from truth-table input to circuit generation, optimization,
and evaluation.

This repository contains the implementation and utilities needed to run NASCO
on custom truth tables and the IWLS2024 benchmarks. It is intended to support
experimental reproduction, further evaluation, and future research on
learning-based logic synthesis.

## Installation

Python 3.8 or newer is supported. The local reference environment uses Python
3.8.10, PyTorch 2.4.1, and NumPy 1.24.4.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The paper-default flow requires Berkeley ABC for `resyn2`, mapping, and final
equivalence checking. Put `abc` on `PATH`, set `ABC_BIN`, or pass `--abc-path`.
Use `--no-resyn2` only for a reduced development smoke test.

## Quick start

The repository includes a small truth table for a CPU smoke test:

```bash
python tools/run_nasco_paper.py truthtable/example.truth \
  --output-dir results/example \
  --epochs 1000 \
  --device cpu
```

Run the paper's MCTS search and final common post-processing flow:

```bash
python tools/run_nasco_paper.py truthtable/ex19.truth \
  --output-dir results/ex19 \
  --use-mcts \
  --mcts-rounds 30 \
  --mcts-max-depth 8 \
  --mcts-objective adp \
  --epochs 50000 \
  --learning-rate 0.001 \
  --tau-start 0.9 \
  --tau-end 0.1 \
  --resyn2 \
  --device cuda
```

## IWLS2024 inputs

Download the official truth tables and link them into `truthtable/`:

```bash
bash scripts/prepare_iwls2024.sh
```

The truth-table reader defaults to the input ordering used by the recovered
IWLS2024 experiments. Use `--no-truth-flip` for ordinary unsigned binary row
order.

Collect and aggregate final node counts with the explicit 2024 category map:

```bash
python tools/collect_aig_nodes.py \
  --aig-dir results/final_aigs \
  --method NASCO \
  --output results/nasco_nodes.csv

python tools/aggregate_iwls2024.py \
  --input results/per_benchmark.csv \
  --columns nasco_nodes,nup_nodes \
  --output results/family_summary.csv
```
