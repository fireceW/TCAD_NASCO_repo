#!/usr/bin/env python3
"""Aggregate a per-benchmark IWLS2024 CSV using explicit 2024 categories."""

import argparse
import csv
import statistics
from collections import OrderedDict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAPPING = ROOT / "data" / "iwls2024_categories.tsv"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--columns",
        required=True,
        help="comma-separated numeric columns to aggregate",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="allow a subset; family counts then describe available rows only",
    )
    return parser.parse_args()


def load_mapping(path: Path):
    categories = OrderedDict()
    benchmark_to_family = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"family", "count", "benchmarks"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"mapping must contain {sorted(required)}")
        for row in reader:
            family = row["family"].strip()
            benchmarks = [item.strip() for item in row["benchmarks"].split(",") if item.strip()]
            expected_count = int(row["count"])
            if len(benchmarks) != expected_count:
                raise ValueError(
                    f"{family}: expected {expected_count} IDs, found {len(benchmarks)}"
                )
            categories[family] = benchmarks
            for benchmark in benchmarks:
                if benchmark in benchmark_to_family:
                    raise ValueError(f"duplicate mapping for {benchmark}")
                benchmark_to_family[benchmark] = family

    expected_ids = {f"ex{index:02d}" for index in range(100)}
    actual_ids = set(benchmark_to_family)
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)
        raise ValueError(f"invalid 100-suite mapping: missing={missing}, extra={extra}")
    return categories, benchmark_to_family


def load_results(path: Path, numeric_columns, benchmark_to_family):
    rows = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"benchmark", *numeric_columns}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"input must contain {sorted(required)}")
        for line_number, row in enumerate(reader, start=2):
            benchmark = row["benchmark"].strip()
            if benchmark not in benchmark_to_family:
                raise ValueError(f"line {line_number}: unknown benchmark {benchmark!r}")
            if benchmark in rows:
                raise ValueError(f"line {line_number}: duplicate benchmark {benchmark}")
            values = {}
            for column in numeric_columns:
                raw_value = row[column].strip()
                if not raw_value:
                    raise ValueError(f"line {line_number}: empty {column} for {benchmark}")
                values[column] = float(raw_value)
            rows[benchmark] = values
    return rows


def summarize(categories, results, numeric_columns):
    output_rows = []
    for family, benchmarks in categories.items():
        available = [benchmark for benchmark in benchmarks if benchmark in results]
        row = {"Type": family, "#Workloads": len(available)}
        for column in numeric_columns:
            values = [results[benchmark][column] for benchmark in available]
            row[column] = statistics.fmean(values) if values else ""
        output_rows.append(row)

    all_benchmarks = sorted(results)
    overall = {"Type": "Average", "#Workloads": len(all_benchmarks)}
    for column in numeric_columns:
        overall[column] = statistics.fmean(
            results[benchmark][column] for benchmark in all_benchmarks
        )
    output_rows.append(overall)
    return output_rows


def main():
    args = parse_args()
    numeric_columns = [column.strip() for column in args.columns.split(",") if column.strip()]
    if not numeric_columns:
        raise SystemExit("--columns must contain at least one column")

    categories, benchmark_to_family = load_mapping(args.mapping)
    results = load_results(args.input, numeric_columns, benchmark_to_family)
    if not args.allow_partial and len(results) != 100:
        missing = sorted(set(benchmark_to_family) - set(results))
        raise SystemExit(f"expected 100 unique benchmarks; missing {missing}")

    summary = summarize(categories, results, numeric_columns)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["Type", "#Workloads", *numeric_columns]
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary:
            formatted = dict(row)
            for column in numeric_columns:
                if formatted[column] != "":
                    formatted[column] = f"{formatted[column]:.6f}"
            writer.writerow(formatted)

    print(f"validated {len(results)} unique benchmarks")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
