#!/usr/bin/env python3
"""Compare NASCO-Fixed with the complete NASCO-Search method.

Each benchmark runs twice: ``nasco_fixed`` uses the configured architecture,
whereas ``nasco_search`` applies MCTS before full training.
"""
import argparse as ap
import csv
import os
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime

LOG_DIR = "log"
# 多输出、真值表规模较大的 benchmark；ex22: 11in 11out 2048行
BENCHMARKS_DEFAULT = ["ex20", "ex21", "ex31", "ex37", "ex22"]
METHOD_TYPES = ["nasco_fixed", "nasco_search"]
NUM_ITERATIONS_DEFAULT = 25000
EVAL_FREQ_DEFAULT = 100
TIMEOUT_FIXED_DEFAULT = 10000
TIMEOUT_SEARCH_DEFAULT = 20000  # 搜索任务需要更长的超时时间


def get_available_gpus(memory_threshold_mb=500):
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return [0]
        available = []
        for line in r.stdout.strip().splitlines():
            parts = line.split(",")
            if len(parts) >= 2:
                try:
                    idx = int(parts[0].strip())
                    s = parts[1].strip()
                    mem_used = int(s.split()[0]) if s.split() else 0
                except (ValueError, IndexError):
                    continue
                if mem_used < memory_threshold_mb:
                    available.append(idx)
        return available if available else [0]
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        return [0]


def run_cmd_realtime(cmd, log_path, cwd, env, timeout=7200, tee_stdout=False):
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    full_out = []
    with open(log_path, "w") as logf:
        logf.write(f"# cmd: {cmd}\n# cwd: {cwd}\n# started: {datetime.now().isoformat()}\n")
        logf.write("=" * 60 + "\n")
        logf.flush()
        p = None
        timed_out = [False]
        def kill_on_timeout():
            if p is not None and p.poll() is None:
                timed_out[0] = True
                try:
                    p.kill()
                except Exception:
                    pass
        try:
            p = subprocess.Popen(
                cmd, shell=True, cwd=cwd, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            timer = threading.Timer(timeout, kill_on_timeout)
            timer.daemon = True
            timer.start()
            try:
                for line in iter(p.stdout.readline, ""):
                    full_out.append(line)
                    logf.write(line)
                    logf.flush()
                    if tee_stdout:
                        print(line, end="")
            finally:
                timer.cancel()
            p.wait()
            if timed_out[0]:
                logf.write("\n[TIMEOUT]\n")
                logf.flush()
                return -1, "".join(full_out)
            return p.returncode, "".join(full_out)
        except Exception as e:
            logf.write(f"\n[ERROR] {e}\n")
            logf.flush()
            return -1, "".join(full_out)


def parse_metrics(output):
    best_acc = 0.0
    final_acc = 0.0
    final_gates = None
    final_lev = None
    reached_100 = False
    iter_to_100 = None
    gates_at_100 = None
    lines = output.split("\n")
    current_iter = None
    current_acc = None
    for line in lines:
        if "Iteration:" in line:
            m = re.search(r"Iteration:\s*(\d+)", line)
            if m:
                current_iter = int(m.group(1))
        if "acc_eval_mode:" in line:
            m = re.search(r"acc_eval_mode:\s*([\d.]+)", line)
            if m:
                acc = float(m.group(1))
                current_acc = acc
                final_acc = acc
                if acc > best_acc:
                    best_acc = acc
        if "acc (element=row" in line:
            m = re.search(r"acc \(element=row[^=]*=\s*([\d.]+)", line)
            if m:
                acc = float(m.group(1))
                current_acc = acc
                final_acc = acc
                if acc > best_acc:
                    best_acc = acc
        if "total gates =" in line:
            m = re.search(r"total gates =\s*([\d.]+).*lev =\s*([\d.]+)", line)
            if m:
                g, lv = float(m.group(1)), float(m.group(2))
                final_gates = g
                final_lev = lv
                if current_acc is not None and current_acc >= 1.0 and iter_to_100 is None:
                    iter_to_100 = current_iter
                    gates_at_100 = g
        if "100acc" in line:
            reached_100 = True
    if final_acc >= 1.0 and "Finished Training" in output:
        reached_100 = True
    if reached_100:
        best_acc = max(best_acc, 1.0)
    return {
        "best_acc": best_acc,
        "final_acc": final_acc,
        "final_gates": final_gates if final_gates is not None else 9999,
        "final_lev": final_lev if final_lev is not None else -1,
        "reached_100": reached_100,
        "iter_to_100": iter_to_100,
        "gates_at_100": gates_at_100,
    }


def main():
    parser = ap.ArgumentParser(description="NASCO-Fixed vs NASCO-Search ablation")
    parser.add_argument("--benchmarks", type=str, nargs="+", default=None, help="benchmark 列表")
    parser.add_argument("--iters", type=int, default=NUM_ITERATIONS_DEFAULT)
    parser.add_argument("--eval-freq", type=int, default=EVAL_FREQ_DEFAULT)
    parser.add_argument("--timeout-fixed", type=int, default=TIMEOUT_FIXED_DEFAULT, help="NASCO-Fixed 单任务超时(秒)")
    parser.add_argument("--timeout-search", type=int, default=TIMEOUT_SEARCH_DEFAULT, help="NASCO-Search 单任务超时(秒)")
    parser.add_argument("--parallel", action="store_true", help="多 GPU 并行")
    parser.add_argument("--gpus", type=str, default=None)
    parser.add_argument("--gpu-memory-threshold", type=int, default=4000)
    parser.add_argument("--mcts-sims", type=int, default=20, help="MCTS simulations")
    parser.add_argument("--mcts-rollout-iters", type=int, default=8000, help="MCTS 每次 rollout 训练 iter (default 8000)")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--log-dir", type=str, default="log", help="本 run 的 log 根目录")
    args_cli = parser.parse_args()

    log_dir = os.path.abspath(args_cli.log_dir)
    benchmarks = args_cli.benchmarks or BENCHMARKS_DEFAULT
    num_iterations = args_cli.iters
    eval_freq = args_cli.eval_freq
    cwd = os.path.dirname(os.path.abspath(__file__))
    env_base = os.environ.copy()
    use_parallel = args_cli.parallel
    if not use_parallel:
        env_base["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(log_dir, f"nasco_ablation_{run_id}")
    os.makedirs(out_dir, exist_ok=True)
    run_info_path = os.path.join(out_dir, "run_info.txt")
    with open(run_info_path, "w") as f:
        f.write(f"run_id: {run_id}\n")
        f.write(f"started: {datetime.now().isoformat()}\n")
        f.write(f"benchmarks: {benchmarks}\n")
        f.write(f"methods: {METHOD_TYPES}\n")
        f.write(f"iters: {num_iterations} eval_freq: {eval_freq}\n")
        f.write(f"timeout_fixed: {args_cli.timeout_fixed} timeout_search: {args_cli.timeout_search}\n")
        f.write(f"parallel: {use_parallel}\n")

    py = f"{sys.executable} -u experiments/main.py"
    base_common = (
        f"--num_iterations {num_iterations} --eval_freq {eval_freq} "
        "--log_tb False --batch_size 10 --save_acc_threshold True --descent_tau True"
    )
    search_extra = (
        f" --use_mcts --mcts_simulations {args_cli.mcts_sims} "
        f"--mcts_rollout_iters {args_cli.mcts_rollout_iters}"
    )

    benches_to_run = []
    for bench in benchmarks:
        truth_path = os.path.join(cwd, "truthtable", f"{bench}.truth")
        if not os.path.isfile(truth_path):
            print(f"[Skip] {bench}: no truthtable/{bench}.truth")
            continue
        benches_to_run.append(bench)

    tasks = []
    for bench in benches_to_run:
        common = f"{base_common} --truthtable_file {bench}.txt"
        # NASCO-Fixed：使用 net_config 中的固定结构。
        cmd_fixed = f"{py} {common}"
        log_fixed = os.path.join(out_dir, f"{bench}_nasco_fixed.log")
        tasks.append((bench, "nasco_fixed", cmd_fixed.strip(), log_fixed, args_cli.timeout_fixed))
        # NASCO-Search：MCTS 搜索结构后进行完整训练。
        cmd_search = f"{py} {common}{search_extra}"
        log_search = os.path.join(out_dir, f"{bench}_nasco_search.log")
        tasks.append((bench, "nasco_search", cmd_search.strip(), log_search, args_cli.timeout_search))

    print(f"\n[NASCO-Fixed vs NASCO-Search] run_id={run_id}")
    print(f"  输出目录: {out_dir}")
    print(f"  benchmarks: {benches_to_run}, methods: {METHOD_TYPES}, 共 {len(tasks)} 个任务\n")

    def write_summary_and_csv():
        if not all_results:
            return
        n_tasks = len(tasks)
        partial_note = f"(部分结果: {len(all_results)}/{n_tasks} 任务)\n" if len(all_results) < n_tasks else ""
        by_bench = {}
        for r in all_results:
            b = r["benchmark"]
            if b not in by_bench:
                by_bench[b] = {}
            by_bench[b][r["method"]] = r
        lines = ([partial_note] if partial_note else []) + [
            f"NASCO-Fixed vs NASCO-Search run_id={run_id}",
            f"benchmarks: {benches_to_run}",
            f"methods: {METHOD_TYPES}",
            "",
            "--- 各 case 最佳准确率 / 是否到 100% / 最终门数 / 耗时(s) ---",
        ]
        for bench in benches_to_run:
            row = by_bench.get(bench, {})
            parts = [f"{bench}:"]
            for mt in METHOD_TYPES:
                r = row.get(mt, {})
                acc = r.get("best_acc", 0)
                ok = "100%" if r.get("reached_100") else f"{acc:.2%}"
                gates = r.get("final_gates", -1)
                sec = r.get("time_sec", 0)
                parts.append(f" {mt}={ok} gates={gates} ({sec:.0f}s)")
            lines.append("".join(parts))
        lines.extend(["", "--- 到 100% 的 case ---"])
        for bench in benches_to_run:
            row = by_bench.get(bench, {})
            reached = [mt for mt in METHOD_TYPES if row.get(mt, {}).get("reached_100")]
            if reached:
                lines.append(f"  {bench}: {reached}")
        summary_path = os.path.join(out_dir, "summary.txt")
        with open(summary_path, "w") as f:
            f.write("\n".join(lines))
        print(f"\n汇总: {summary_path}")
        csv_path = os.path.join(out_dir, "results.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["benchmark", "method", "best_acc", "final_acc", "final_gates", "reached_100", "iter_to_100", "time_sec"])
            for r in all_results:
                w.writerow([
                    r["benchmark"], r["method"], r["best_acc"], r["final_acc"], r["final_gates"],
                    r["reached_100"], r.get("iter_to_100"), r["time_sec"],
                ])
        print(f"CSV: {csv_path}")

    all_results = []
    try:
        if use_parallel:
            gpu_list = [x.strip() for x in args_cli.gpus.split(",")] if args_cli.gpus else [str(g) for g in get_available_gpus(getattr(args_cli, "gpu_memory_threshold", 4000))]
            if not gpu_list:
                gpu_list = ["0"]
            print(f"[Parallel] 使用 GPU: {gpu_list}")
            with open(run_info_path, "a") as f:
                f.write(f"gpus_used: {','.join(gpu_list)}\n")
            task_queue = queue.Queue()
            for t in tasks:
                task_queue.put(t)
            for _ in gpu_list:
                task_queue.put(None)
            result_queue = queue.Queue()

            def worker(gpu_id):
                env = env_base.copy()
                env["CUDA_VISIBLE_DEVICES"] = gpu_id
                while True:
                    try:
                        task = task_queue.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    if task is None:
                        break
                    bench, method, cmd, log_path, tmo = task
                    t0 = time.time()
                    code, out = run_cmd_realtime(cmd, log_path, cwd, env, timeout=tmo, tee_stdout=False)
                    elapsed = time.time() - t0
                    result_queue.put((bench, method, code, out, elapsed))

            workers = [threading.Thread(target=worker, args=(g,)) for g in gpu_list]
            for t in workers:
                t.start()
            for _ in range(len(tasks)):
                bench, method, code, out, elapsed = result_queue.get()
                m = parse_metrics(out)
                m["time_sec"] = elapsed
                m["exit_code"] = code
                m["benchmark"] = bench
                m["method"] = method
                all_results.append(m)
                print(f"  [Done] {bench} {method} best_acc={m['best_acc']:.4f} time={elapsed:.0f}s")
            for t in workers:
                t.join(timeout=2)
        else:
            for bench, method, cmd, log_path, tmo in tasks:
                print(f"\n>>> {bench} {method}")
                t0 = time.time()
                code, out = run_cmd_realtime(cmd, log_path, cwd, env_base, timeout=tmo, tee_stdout=not args_cli.quiet)
                elapsed = time.time() - t0
                m = parse_metrics(out)
                m["time_sec"] = elapsed
                m["exit_code"] = code
                m["benchmark"] = bench
                m["method"] = method
                all_results.append(m)
                print(f"  [Done] {bench} {method} best_acc={m['best_acc']:.4f} time={elapsed:.0f}s")
    finally:
        write_summary_and_csv()


if __name__ == "__main__":
    main()
