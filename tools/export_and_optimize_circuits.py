#!/usr/bin/env python3
"""
从 output/ 下各实验目录的 .pth 导出 AIG (.aag)，并用 ABC/Yosys 做逻辑门优化。
用法（在 NASCO 项目根目录下）:
  python tools/export_and_optimize_circuits.py
  python tools/export_and_optimize_circuits.py --output-dir ./output --dirs example-5-3-3-5 example-7-4-4-5 ex10-8-4-6-6
  python tools/export_and_optimize_circuits.py --export-only   # 只导出 .aag，不跑 ABC
"""
import argparse
import os
import re
import subprocess
import sys

# 保证能从项目根找到 experiments
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

def _best_pth_in_dir(dirpath):
    """在目录中选一个「最佳」checkpoint：优先 100acc，其次 1000，再按迭代号最大。"""
    files = [f for f in os.listdir(dirpath) if f.endswith(".pth")]
    if not files:
        return None
    def key(f):
        base = f[:-4]  # 去掉 .pth
        if base.endswith("_100acc"):
            iter_part = base.replace("_100acc", "")
            return (2, int(iter_part) if iter_part.isdigit() else 0)
        if base.endswith("_1000"):  # 99.99%
            iter_part = base.replace("_1000", "")
            return (1, int(iter_part) if iter_part.isdigit() else 0)
        # 纯数字迭代
        if base.isdigit():
            return (0, int(base))
        return (-1, 0)
    best = max(files, key=key)
    return os.path.join(dirpath, best)

def _count_aag_gates(aag_path):
    """读 .aag 第一行 aag M I L O A，返回 (and_gates, 即 A)。"""
    if not os.path.isfile(aag_path):
        return None
    with open(aag_path, "r") as f:
        line = f.readline()
    m = re.match(r"aag\s+\d+\s+\d+\s+\d+\s+\d+\s+(\d+)", line)
    return int(m.group(1)) if m else None

def main():
    ap = argparse.ArgumentParser(description="从 .pth 导出 .aag 并做逻辑综合优化")
    ap.add_argument("--output-dir", default=None, help="output 根目录，默认项目下 output")
    ap.add_argument("--dirs", nargs="*", default=None, help="只处理这些子目录名，默认处理全部")
    ap.add_argument("--export-only", action="store_true", help="只导出 .aag，不调用 ABC/Yosys")
    ap.add_argument("--summary", default=None, help="将优化前后门数写入该 CSV 文件")
    args = ap.parse_args()

    output_root = args.output_dir or os.path.join(ROOT, "output")
    if not os.path.isdir(output_root):
        print(f"目录不存在: {output_root}", file=sys.stderr)
        return 2

    if args.dirs:
        subdirs = [os.path.join(output_root, d) for d in args.dirs if os.path.isdir(os.path.join(output_root, d))]
    else:
        subdirs = [os.path.join(output_root, d) for d in os.listdir(output_root)
                   if os.path.isdir(os.path.join(output_root, d))]

    # 延迟导入，避免未在项目根运行时先报错
    import torch
    from model import NASCODifferentiableCircuit

    optimize_script = os.path.join(ROOT, "tools", "optimize_aig.py")
    results = []

    for subdir in sorted(subdirs):
        pth_path = _best_pth_in_dir(subdir)
        if not pth_path:
            print(f"[Skip] 无 .pth: {subdir}")
            continue
        base = os.path.splitext(os.path.basename(pth_path))[0]
        aag_path = os.path.join(subdir, base + ".aag")
        opt_path = os.path.join(subdir, base + "_opt.aag")
        name = os.path.basename(subdir)

        # 导出 .aag（加载后统一放到 CPU，避免 cuda/cpu 混用）
        try:
            model = torch.load(pth_path, map_location="cpu", weights_only=False)
            if not isinstance(model, NASCODifferentiableCircuit):
                print(f"[Skip] 非 NASCO 电路模型对象: {pth_path}", file=sys.stderr)
                continue
            model = model.cpu()
            if hasattr(model, "device"):
                model.device = "cpu"
            model.save_aiger_ascii(aag_path, comment=f"from {os.path.basename(pth_path)}")
            print(f"[Export] {name} -> {aag_path}")
        except Exception as e:
            print(f"[Error] 导出失败 {pth_path}: {e}", file=sys.stderr)
            continue

        gates_before = _count_aag_gates(aag_path)
        gates_after = None

        if not args.export_only and os.path.isfile(optimize_script):
            try:
                r = subprocess.run(
                    [sys.executable, optimize_script, aag_path, "-o", opt_path],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if r.returncode == 0:
                    gates_after = _count_aag_gates(opt_path)
                    print(f"[Optimize] {name} -> {opt_path}  (gates: {gates_before} -> {gates_after})")
                else:
                    print(f"[Warn] ABC/Yosys 失败 {name}: {r.stderr or r.stdout}", file=sys.stderr)
            except Exception as e:
                print(f"[Warn] 优化异常 {name}: {e}", file=sys.stderr)
        elif args.export_only:
            print(f"  gates: {gates_before}")

        results.append((name, base, pth_path, aag_path, opt_path if not args.export_only else None, gates_before, gates_after))

    if args.summary and results:
        with open(args.summary, "w") as f:
            f.write("dir,best_checkpoint,gates_before,gates_after,optimized_path\n")
            for name, base, _pth, _aag, opt, g0, g1 in results:
                g0s = str(g0) if g0 is not None else ""
                g1s = str(g1) if g1 is not None else ""
                f.write(f"{name},{base},{g0s},{g1s},{opt or ''}\n")
        print(f"\nSummary written to {args.summary}")

    return 0

if __name__ == "__main__":
    sys.exit(main())
