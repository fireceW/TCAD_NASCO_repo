#!/usr/bin/env python3
"""
对 NASCO 导出的 AIGER (.aag) 网表做逻辑综合优化，使用 ABC 或 Yosys。
ABC 只接受二进制 .aig，本脚本会自动把 .aag 转为 .aig 再调 ABC，输出再转回 .aag。
用法:
  python tools/optimize_aig.py input.aag -o optimized.aag
  python tools/optimize_aig.py output/example-5-3-3-5/4300_100acc.aag -o optimized.aag
"""
import argparse
import os
import subprocess
import sys
import tempfile


ABC_RECIPES = {
    "resyn2": (
        "balance; rewrite; refactor; balance; rewrite; rewrite -z; "
        "balance; refactor -z; rewrite -z; balance"
    ),
    "legacy": "balance; rewrite; refactor; balance",
}


def _aag_gate_count(path):
    """Read the A field from an ASCII or binary AIGER header."""
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as f:
            header = f.readline().decode("ascii", errors="strict").split()
        if len(header) < 6 or header[0] not in {"aig", "aag"}:
            return None
        return int(header[5])
    except Exception:
        return None

def _encode_uint7(x):
    """AIGER 7-bit 无符号编码，返回 bytes。"""
    buf = []
    while x > 0x7f:
        buf.append((x & 0x7f) | 0x80)
        x >>= 7
    buf.append(x & 0x7f)
    return bytes(buf)

def _encode_signed_diff(lit, lit_prev):
    """编码有符号差：存 2*d 或 2*|d|+1。"""
    d = lit - lit_prev
    if d >= 0:
        return _encode_uint7(2 * d)
    return _encode_uint7(-2 * d + 1)

def aag_to_aig(aag_path, aig_path):
    """将 ASCII .aag 转为 ABC 可读的 .aig（header + ASCII L+O 行 + 二进制 AND）。"""
    with open(aag_path, "r") as f:
        lines = [L.strip() for L in f if L.strip() and not L.strip().startswith("c")]
    head = lines[0].split()
    if head[0] != "aag":
        raise ValueError("Not an aag file")
    M, I, L, O, A = int(head[1]), int(head[2]), int(head[3]), int(head[4]), int(head[5])
    idx = 1
    inputs = [int(lines[idx + i]) for i in range(I)]
    idx += I
    latches = []
    for i in range(L):
        parts = lines[idx + i].split()
        latches.append((int(parts[0]), int(parts[1])))
    idx += L
    outputs = [int(lines[idx + i]) for i in range(O)]
    idx += O
    ands = []
    for i in range(A):
        parts = lines[idx + i].split()
        lhs, r0, r1 = int(parts[0]), int(parts[1]), int(parts[2])
        if r0 < r1:
            r0, r1 = r1, r0
        ands.append((lhs, r0, r1))
    ands.sort(key=lambda t: t[0])
    # 重编号：AND 的 LHS 在 aig 中必须为 2*(I+L+1), 2*(I+L+2), ...
    old_to_new = {}  # old_lit -> new_lit (只对 AND 输出重映射)
    for i, (lhs, _, _) in enumerate(ands):
        new_lit = 2 * (I + L + 1 + i)
        old_to_new[lhs] = new_lit
    def map_lit(lit):
        return old_to_new.get(lit, lit)
    with open(aig_path, "wb") as f:
        f.write(f"aig {M} {I} {L} {O} {A}\n".encode("ascii"))
        for _, ll in latches:
            f.write((str(map_lit(ll)) + "\n").encode("ascii"))
        for lit in outputs:
            f.write((str(map_lit(lit)) + "\n").encode("ascii"))
        for i, (lhs, r0, r1) in enumerate(ands):
            new_lhs = 2 * (I + L + 1 + i)
            r0, r1 = map_lit(r0), map_lit(r1)
            if r0 < r1:
                r0, r1 = r1, r0
            d0 = new_lhs - r0
            d1 = r0 - r1
            f.write(_encode_uint7(d0))
            f.write(_encode_uint7(d1))
    return True

def _decode_uint7(f):
    x, i = 0, 0
    while True:
        b = f.read(1)
        if not b:
            break
        ch = b[0]
        x |= (ch & 0x7f) << (7 * i)
        if not (ch & 0x80):
            break
        i += 1
    return x

def _decode_signed_diff(f, lit_prev):
    raw = _decode_uint7(f)
    if raw & 1:
        return lit_prev - (raw >> 1)
    return lit_prev + (raw >> 1)

def aig_to_aag(aig_path, aag_path):
    """将 ABC 输出的 .aig（header + ASCII L+O 行 + 二进制 AND）转回 .aag。"""
    with open(aig_path, "rb") as f:
        first = f.readline().decode("ascii").strip()
    parts = first.split()
    if parts[0] != "aig":
        raise ValueError("Not an aig file")
    M, I, L, O, A = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
    with open(aig_path, "rb") as f:
        f.readline()
        next_lits = []
        for _ in range(L + O):
            line = []
            while True:
                b = f.read(1)
                if not b or b in (b"\n", b"\r"):
                    break
                line.append(b.decode("ascii"))
            next_lits.append(int("".join(line)) if line else 0)
        ands = []
        lhs = 2 * (I + L + 1)
        for _ in range(A):
            d0 = _decode_uint7(f)
            d1 = _decode_uint7(f)
            r0 = lhs - d0
            r1 = r0 - d1
            ands.append((lhs, r0, r1))
            lhs += 2
    with open(aag_path, "w") as f:
        f.write(f"aag {M} {I} {L} {O} {A}\n")
        for i in range(I):
            f.write(f"{2*(i+1)}\n")
        for _ in range(L):
            f.write("0 0\n")
        for lit in next_lits[L:]:
            f.write(f"{lit}\n")
        for lhs, r0, r1 in ands:
            f.write(f"{lhs} {r0} {r1}\n")
    return True

def find_abc():
    cands = [
        os.environ.get("ABC_BIN"),
        os.path.join(os.path.dirname(__file__), "..", "abc", "abc"),
        os.path.expanduser("~/abc/abc"),
        "abc",
        "berkeley-abc",
    ]
    for p in cands:
        if not p:
            continue
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
        if p in ("abc", "berkeley-abc"):
            try:
                subprocess.run([p, "-h"], capture_output=True, timeout=2)
                return p
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass
    return None

def find_yosys():
    try:
        subprocess.run(["yosys", "-h"], capture_output=True, timeout=2)
        return "yosys"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None

def run_abc(input_path, output_path, abc_bin, recipe="resyn2"):
    """ABC 只接受二进制 .aig。若输入为 .aag，请先转成 .aig；输出为 .aig 时可再转回 .aag。"""
    inp = os.path.abspath(input_path)
    out = os.path.abspath(output_path)
    if os.path.sep in abc_bin:
        abc_bin = os.path.abspath(abc_bin)
    optimization = ABC_RECIPES[recipe]
    script = f"read_aiger {inp}; strash; {optimization}; write_aiger {out}; quit"
    cmd = [abc_bin, "-c", script]
    with tempfile.TemporaryDirectory(prefix="nasco_abc_") as work_dir:
        r = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
            cwd=work_dir,
        )
    if r.returncode != 0:
        raise RuntimeError(f"ABC failed: {r.stderr or r.stdout}")
    return True

def run_yosys(input_path, output_path):
    """Yosys: read_aiger -> opt -> write_aiger"""
    script = f"""
read_aiger -aig {os.path.abspath(input_path)}
opt
opt_clean
write_aiger {os.path.abspath(output_path)}
"""
    cmd = ["yosys", "-q", "-p", script.strip()]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"Yosys failed: {r.stderr or r.stdout}")
    return True

def main():
    ap = argparse.ArgumentParser(description="Optimize AIGER netlist with ABC or Yosys")
    ap.add_argument("input", help="Input .aag file")
    ap.add_argument("-o", "--output", default=None, help="Output .aag file (default: input_opt.aag)")
    ap.add_argument("--tool", choices=["auto", "abc", "yosys"], default="auto", help="Which tool to use")
    ap.add_argument("--abc-path", default=None, help="Path to ABC executable (if not in PATH)")
    ap.add_argument(
        "--abc-recipe",
        choices=sorted(ABC_RECIPES),
        default="resyn2",
        help="ABC optimization recipe (default: resyn2)",
    )
    args = ap.parse_args()

    if not os.path.isfile(args.input):
        print(f"Error: input file not found: {args.input}", file=sys.stderr)
        return 2
    out = args.output
    if not out:
        base, ext = os.path.splitext(args.input)
        out = base + "_opt.aag"
    out_dir = os.path.dirname(out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if args.tool == "abc" or args.tool == "auto":
        abc_bin = args.abc_path or find_abc()
        if abc_bin:
            print(f"Using ABC: {abc_bin}")
            try:
                inp = args.input
                out_final = out
                need_aig_convert = inp.lower().endswith(".aag")
                if need_aig_convert:
                    fd1, tmp_aig_in = tempfile.mkstemp(suffix=".aig")
                    os.close(fd1)
                    fd2, tmp_aig_out = tempfile.mkstemp(suffix=".aig")
                    os.close(fd2)
                    try:
                        aag_to_aig(inp, tmp_aig_in)
                        run_abc(tmp_aig_in, tmp_aig_out, abc_bin, args.abc_recipe)
                        aig_to_aag(tmp_aig_out, out_final)
                    finally:
                        for p in (tmp_aig_in, tmp_aig_out):
                            if os.path.isfile(p):
                                try:
                                    os.remove(p)
                                except Exception:
                                    pass
                else:
                    run_abc(inp, out_final, abc_bin, args.abc_recipe)
                gates_before = _aag_gate_count(args.input)
                gates_after = _aag_gate_count(out_final)
                before_s = str(gates_before) if gates_before is not None else "?"
                after_s = str(gates_after) if gates_after is not None else "?"
                print(f"AIG 优化: {os.path.basename(args.input)}  优化前门数={before_s}  优化后门数={after_s}  输出={os.path.basename(out_final)}")
                print(f"Wrote {out_final}")
                return 0
            except Exception as e:
                if args.tool == "abc":
                    print(f"ABC failed: {e}", file=sys.stderr)
                    return 1
                print(f"ABC failed: {e}, trying Yosys...")
        elif args.tool == "abc":
            print("ABC not found. Build with: cd abc && make", file=sys.stderr)
            return 1

    if args.tool == "yosys" or args.tool == "auto":
        if find_yosys():
            print("Using Yosys")
            try:
                gates_before = _aag_gate_count(args.input)
                run_yosys(args.input, out)
                gates_after = _aag_gate_count(out)
                before_s = str(gates_before) if gates_before is not None else "?"
                after_s = str(gates_after) if gates_after is not None else "?"
                print(f"AIG 优化: {os.path.basename(args.input)}  优化前门数={before_s}  优化后门数={after_s}  输出={os.path.basename(out)}")
                print(f"Wrote {out}")
                return 0
            except Exception as e:
                print(f"Yosys failed: {e}", file=sys.stderr)
                return 1
        elif args.tool == "yosys":
            print("Yosys not found. Install with: apt install yosys (or build from source)", file=sys.stderr)
            return 1

    print("No optimizer found. Install ABC (cd abc && make) or Yosys.", file=sys.stderr)
    return 1

if __name__ == "__main__":
    sys.exit(main())
