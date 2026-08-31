#!/usr/bin/env python3
"""Synthesize a truth table file into a validated AIG/AAG via ABC."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = ROOT / "experiments"
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from truth_table_datasets import TruthTableDataset  # noqa: E402
from optimize_aig import aig_to_aag, find_abc  # noqa: E402


def read_truth_rows(truth_path: Path):
    with truth_path.open("r") as f:
        lines = [line.strip() for line in f if line.strip()]
    if not lines:
        raise ValueError(f"Empty truth table: {truth_path}")
    output_bits = len(lines)
    row_count = len(lines[0])
    if any(len(line) != row_count for line in lines):
        raise ValueError("Truth table rows have inconsistent lengths")
    if row_count <= 0 or (row_count & (row_count - 1)) != 0:
        raise ValueError("Truth table width must be a power of two")
    input_bits = row_count.bit_length() - 1
    dataset = TruthTableDataset(input_nums=input_bits, truth_table_file=str(truth_path), truth_flip=True)
    rows = []
    for idx in range(len(dataset)):
        inp, out = dataset[idx]
        rows.append(("".join(map(str, inp.tolist())), "".join(map(str, out.tolist()))))
    return input_bits, output_bits, rows


def write_pla(rows, input_bits: int, output_bits: int, pla_path: Path):
    with pla_path.open("w") as f:
        f.write(f".i {input_bits}\n")
        f.write(f".o {output_bits}\n")
        f.write(".type fr\n")
        for inp, out in rows:
            f.write(f"{inp} {out}\n")
        f.write(".e\n")


def parse_aag(path: Path):
    lines = []
    with path.open("r") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                continue
            if s == "c":
                break
            lines.append(s)
    head = lines[0].split()
    if head[0] != "aag":
        raise ValueError(f"Not an AAG file: {path}")
    _m, i, l, o, a = map(int, head[1:6])
    idx = 1 + i + l
    outputs = [int(lines[idx + k]) for k in range(o)]
    idx += o
    ands = [tuple(map(int, lines[idx + k].split())) for k in range(a)]
    return i, o, a, outputs, ands


def eval_lit(lit: int, vals):
    if lit == 0:
        return 0
    if lit == 1:
        return 1
    return vals[lit & ~1] ^ (lit & 1)


def validate_aag(aag_path: Path, rows):
    _i, _o, and_count, outputs, ands = parse_aag(aag_path)
    wrong_rows = 0
    wrong_bits = 0
    first_mismatch = None
    for inp, out in rows:
        vals = {2 * (idx + 1): int(bit) for idx, bit in enumerate(inp)}
        for lhs, r0, r1 in ands:
            vals[lhs] = eval_lit(r0, vals) & eval_lit(r1, vals)
        pred = "".join(str(eval_lit(lit, vals)) for lit in outputs)
        if pred != out:
            wrong_rows += 1
            wrong_bits += sum(a != b for a, b in zip(pred, out))
            if first_mismatch is None:
                first_mismatch = (inp, out, pred)
    return {
        "and_gates": and_count,
        "wrong_rows": wrong_rows,
        "wrong_bits": wrong_bits,
        "first_mismatch": first_mismatch,
    }


def run(cmd):
    rc = os.system(cmd)
    if rc != 0:
        raise RuntimeError(f"Command failed: {cmd}")


def main():
    parser = argparse.ArgumentParser(description="Synthesize truth table to validated AIG/AAG with ABC")
    parser.add_argument("truth_table", help="Path to truth table file")
    parser.add_argument("--aig-out", default=None, help="Output .aig path")
    parser.add_argument("--aag-out", default=None, help="Output .aag path")
    parser.add_argument("--opt-aag-out", default=None, help="Output optimized .aag path")
    args = parser.parse_args()

    truth_path = Path(args.truth_table).resolve()
    if not truth_path.is_file():
        raise FileNotFoundError(truth_path)

    input_bits, output_bits, rows = read_truth_rows(truth_path)
    stem = truth_path.stem
    out_dir = truth_path.parent.parent / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    aig_out = Path(args.aig_out).resolve() if args.aig_out else out_dir / f"{stem}_direct.aig"
    aag_out = Path(args.aag_out).resolve() if args.aag_out else out_dir / f"{stem}_direct.aag"
    opt_aag_out = Path(args.opt_aag_out).resolve() if args.opt_aag_out else out_dir / f"{stem}_direct_opt.aag"

    abc = find_abc()
    if not abc:
        raise RuntimeError("ABC not found")

    with tempfile.TemporaryDirectory(prefix=f"{stem}_pla_") as tmpdir:
        pla_path = Path(tmpdir) / f"{stem}.pla"
        write_pla(rows, input_bits, output_bits, pla_path)
        script = (
            f'read_pla {pla_path}; '
            'strash; balance; rewrite; refactor; balance; '
            f'write_aiger {aig_out}'
        )
        run(f'"{abc}" -c "{script}"')

    aig_to_aag(str(aig_out), str(aag_out))

    optimize_script = ROOT / "tools" / "optimize_aig.py"
    run(f'"{sys.executable}" -u "{optimize_script}" "{aag_out}" -o "{opt_aag_out}"')

    base_stats = validate_aag(aag_out, rows)
    opt_stats = validate_aag(opt_aag_out, rows)

    print(f"truth_table = {truth_path}")
    print(f"input_bits = {input_bits}")
    print(f"output_bits = {output_bits}")
    print(f"aig = {aig_out}")
    print(f"aag = {aag_out}")
    print(f"opt_aag = {opt_aag_out}")
    print(f"base_and_gates = {base_stats['and_gates']}")
    print(f"base_wrong_rows = {base_stats['wrong_rows']}")
    print(f"base_wrong_bits = {base_stats['wrong_bits']}")
    print(f"opt_and_gates = {opt_stats['and_gates']}")
    print(f"opt_wrong_rows = {opt_stats['wrong_rows']}")
    print(f"opt_wrong_bits = {opt_stats['wrong_bits']}")
    if opt_stats["first_mismatch"] is not None:
        print(f"opt_first_mismatch = {opt_stats['first_mismatch']}")

    if base_stats["wrong_rows"] != 0 or opt_stats["wrong_rows"] != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
