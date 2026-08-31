#!/usr/bin/env python3
"""Collect per-benchmark AND-node counts from AIGER headers."""

import argparse
import csv
import re
from pathlib import Path


BENCHMARK_RE = re.compile(r"ex\d{2}$")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aig-dir", type=Path, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expect",
        type=int,
        default=100,
        help="expected circuit count; use 0 to disable the check",
    )
    return parser.parse_args()


def read_and_count(path: Path) -> int:
    with path.open("rb") as stream:
        header = stream.readline().decode("ascii", errors="strict").strip().split()
    if len(header) < 6 or header[0] not in {"aig", "aag"}:
        raise ValueError(f"invalid AIGER header in {path}")
    try:
        return int(header[5])
    except ValueError as error:
        raise ValueError(f"invalid AND count in {path}: {header[5]!r}") from error


def collect(aig_dir: Path):
    rows = []
    seen = set()
    paths = sorted(list(aig_dir.glob("ex??.aig")) + list(aig_dir.glob("ex??.aag")))
    for path in paths:
        benchmark = path.stem
        if not BENCHMARK_RE.fullmatch(benchmark):
            continue
        if benchmark in seen:
            raise ValueError(f"duplicate circuit for {benchmark} in {aig_dir}")
        seen.add(benchmark)
        rows.append((benchmark, read_and_count(path), path.resolve()))
    return rows


def main():
    args = parse_args()
    if not args.aig_dir.is_dir():
        raise SystemExit(f"AIG directory does not exist: {args.aig_dir}")

    rows = collect(args.aig_dir)
    if args.expect and len(rows) != args.expect:
        raise SystemExit(f"expected {args.expect} circuits, found {len(rows)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["benchmark", "method", "nodes", "circuit_path"])
        for benchmark, nodes, path in rows:
            writer.writerow([benchmark, args.method, nodes, path])

    total = sum(nodes for _, nodes, _ in rows)
    mean = total / len(rows) if rows else float("nan")
    print(f"wrote {len(rows)} rows to {args.output}")
    print(f"total_nodes={total} mean_nodes={mean:.4f}")


if __name__ == "__main__":
    main()
