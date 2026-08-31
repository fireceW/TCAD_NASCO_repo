"""ABC mapping and MCNC Lib1 normalized area/delay evaluation."""

from __future__ import annotations

import re
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from tools.optimize_aig import aag_to_aig


GATE_PATTERN = re.compile(r"^GATE\s+(\S+)\s+([0-9.]+)\s+")
DEFAULT_GENLIB = Path(__file__).resolve().parents[1] / "data" / "mcnc_abc.genlib"


@dataclass(frozen=True)
class McncMetrics:
    area: float
    delay: float
    normalized_area: float
    normalized_delay: float
    mapped_gate_count: int
    gate_counts: dict[str, int]
    nand2_area: float = 2.0
    nand2_delay_fo1: float = 1.2

    @property
    def normalized_adp(self) -> float:
        return self.normalized_area * self.normalized_delay


def _parse_genlib(path: Path) -> dict[str, float]:
    gates = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = GATE_PATTERN.match(line)
        if match:
            gates[match.group(1).lower()] = float(match.group(2))
    if "nand2" not in gates:
        raise ValueError(f"NAND2 is missing from genlib: {path}")
    return gates


def _joined_blif_lines(path: Path) -> list[str]:
    merged = []
    current = ""
    for raw in path.read_text(errors="ignore").splitlines():
        line = raw.rstrip()
        if not line:
            continue
        if line.endswith("\\"):
            current += line[:-1].strip() + " "
            continue
        current += line.strip()
        merged.append(current)
        current = ""
    if current:
        merged.append(current)
    return merged


def _parse_mapped_blif(path: Path):
    inputs: list[str] = []
    outputs: list[str] = []
    gates = []
    aliases: dict[str, str] = {}
    lines = _joined_blif_lines(path)
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(".inputs"):
            inputs.extend(line.split()[1:])
        elif line.startswith(".outputs"):
            outputs.extend(line.split()[1:])
        elif line.startswith(".gate"):
            parts = line.split()
            pins = dict(part.split("=", 1) for part in parts[2:] if "=" in part)
            gates.append({"type": parts[1].lower(), "pins": pins})
        elif line.startswith(".names"):
            signals = line.split()[1:]
            truth_lines = []
            next_index = index + 1
            while next_index < len(lines) and not lines[next_index].startswith("."):
                truth_lines.append(lines[next_index])
                next_index += 1
            if len(signals) == 2 and truth_lines in (["1 1"], ["1"]):
                aliases[signals[-1]] = signals[0]
            index = next_index - 1
        index += 1
    return inputs, outputs, gates, aliases


def _compute_metrics(path: Path, genlib_path: Path) -> McncMetrics:
    areas = _parse_genlib(genlib_path)
    inputs, outputs, gates, aliases = _parse_mapped_blif(path)
    drivers = {}
    fanout = Counter()
    gate_counts = Counter()
    total_area = 0.0

    def resolve(net: str) -> str:
        seen = set()
        while net in aliases and net not in seen:
            seen.add(net)
            net = aliases[net]
        return net

    for gate_index, gate in enumerate(gates):
        output_net = None
        input_nets = []
        for pin, net in gate["pins"].items():
            if pin.upper() in {"O", "Y", "ZN", "Z", "Q"}:
                output_net = net
            else:
                input_nets.append(net)
        if output_net is None:
            raise ValueError(f"mapped gate has no recognized output: {gate}")
        if gate["type"] not in areas:
            raise ValueError(f"mapped gate is missing from genlib: {gate['type']}")
        gate["output"] = output_net
        gate["inputs"] = [resolve(net) for net in input_nets]
        drivers[output_net] = gate_index
        gate_counts[gate["type"]] += 1
        total_area += areas[gate["type"]]
    for gate in gates:
        for source in gate["inputs"]:
            fanout[source] += 1
    for output in outputs:
        fanout[resolve(output)] += 1

    arrival = {input_name: 0.0 for input_name in inputs}

    def arrival_time(net: str) -> float:
        net = resolve(net)
        if net in arrival:
            return arrival[net]
        if net not in drivers:
            arrival[net] = 0.0
            return 0.0
        gate = gates[drivers[net]]
        gate_delay = 1.0 + 0.2 * fanout[net]
        arrival[net] = max(
            (arrival_time(source) for source in gate["inputs"]), default=0.0
        ) + gate_delay
        return arrival[net]

    delay = max((arrival_time(output) for output in outputs), default=0.0)
    nand2_area = areas["nand2"]
    nand2_delay = 1.2
    return McncMetrics(
        area=total_area,
        delay=delay,
        normalized_area=total_area / nand2_area,
        normalized_delay=delay / nand2_delay,
        mapped_gate_count=sum(gate_counts.values()),
        gate_counts=dict(sorted(gate_counts.items())),
        nand2_area=nand2_area,
        nand2_delay_fo1=nand2_delay,
    )


def evaluate_mcnc(
    aag_path: str | Path,
    abc_binary: str | Path,
    genlib_path: str | Path = DEFAULT_GENLIB,
) -> McncMetrics:
    """Map an AAG with ABC and return the paper's normalized hardware metrics."""

    aag_path = Path(aag_path).resolve()
    abc_binary = Path(abc_binary).resolve()
    genlib_path = Path(genlib_path).resolve()
    if not abc_binary.is_file():
        raise FileNotFoundError(f"ABC executable not found: {abc_binary}")
    with tempfile.TemporaryDirectory(prefix="nasco_mcnc_") as directory:
        temporary = Path(directory)
        binary_aig = temporary / "input.aig"
        mapped_blif = temporary / "mapped.blif"
        aag_to_aig(str(aag_path), str(binary_aig))
        script = (
            f"read_library {genlib_path}; read_aiger {binary_aig}; "
            f"strash; map; write_blif {mapped_blif}; quit"
        )
        result = subprocess.run(
            [str(abc_binary), "-c", script],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode:
            raise RuntimeError(f"ABC MCNC mapping failed: {result.stderr or result.stdout}")
        return _compute_metrics(mapped_blif, genlib_path)
