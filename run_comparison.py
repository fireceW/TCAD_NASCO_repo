#!/usr/bin/env python3
"""
多 case 对比：无 MCTS vs 有 MCTS，找出 MCTS 有效的 case。
- 支持多个 benchmark，可配置迭代数（默认较大，便于收敛）
- 实时将 stdout/stderr 写入 log（边跑边写）
- 支持命令行参数覆盖配置
- 解析 iter_to_100、gates_at_100，并导出 CSV 便于分析
"""
import argparse as ap
import csv
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime

# 默认配置（可通过命令行覆盖）
BENCHMARKS_DEFAULT = ["example", "ex10", "ex00", "ex16", "ex33"]
NUM_ITERATIONS_DEFAULT = 25000
EVAL_FREQ_DEFAULT = 100
MCTS_SIMS_DEFAULT = 14
MCTS_ROLLOUT_ITERS_DEFAULT = 2000  # rollout 过短时 reward 区分度不足；大规模 benchmark 可再提高到 2500–3000
LOG_DIR = "log"
# 以下在 main() 中按本次运行时间戳覆盖，避免多次运行互相覆盖
COMPARISON_DIR = "log/comparison"
RESULTS_FILE = "log/comparison_summary.txt"
CSV_FILE = "log/comparison_results.csv"
TIMEOUT_BASELINE_DEFAULT = 3600
TIMEOUT_MCTS_DEFAULT = 4800


def get_available_gpus(memory_threshold_mb=500):
    """
    用 nvidia-smi 查询当前显存占用低于阈值的 GPU，返回 id 列表。
    若解析失败或没有满足条件的 GPU，则返回 [0]。
    """
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return [0]
        available = []
        for line in r.stdout.strip().splitlines():
            parts = line.split(",")
            if len(parts) >= 2:
                try:
                    idx = int(parts[0].strip())
                except ValueError:
                    continue
                s = parts[1].strip()
                try:
                    mem_used = int(s.split()[0]) if s.split() else 0
                except (ValueError, IndexError):
                    mem_used = 0
                if mem_used < memory_threshold_mb:
                    available.append(idx)
        return available if available else [0]
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        return [0]


def run_cmd_realtime(cmd, log_path, cwd, env, timeout=7200, tee_stdout=True):
    """
    执行命令，实时把输出写入 log_path，并可选打印到 stdout。
    返回 (returncode, 完整输出文本).
    """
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
                cmd,
                shell=True,
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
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
    """从 main.py 输出解析：best_acc, final_acc, final_gates, final_lev, reached_100, iter_to_100, gates_at_100."""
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
    for i, line in enumerate(lines):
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
    parser = ap.ArgumentParser(description="MCTS vs 基线多 case 对比，实时写 log")
    parser.add_argument("--iters", type=int, default=NUM_ITERATIONS_DEFAULT, help=f"训练迭代数 (默认 {NUM_ITERATIONS_DEFAULT})")
    parser.add_argument("--eval-freq", type=int, default=EVAL_FREQ_DEFAULT, help="评估频率")
    parser.add_argument("--benchmarks", type=str, nargs="+", default=None, help="benchmark 列表，默认 example ex10 ex00 ex16 ex33")
    parser.add_argument("--mcts-sims", type=int, default=MCTS_SIMS_DEFAULT, help=f"MCTS 模拟次数 (默认 {MCTS_SIMS_DEFAULT})")
    parser.add_argument("--mcts-rollout", type=int, default=MCTS_ROLLOUT_ITERS_DEFAULT, help=f"MCTS 每次 rollout 迭代 (默认 {MCTS_ROLLOUT_ITERS_DEFAULT})")
    parser.add_argument("--timeout-baseline", type=int, default=TIMEOUT_BASELINE_DEFAULT, help="基线单次运行超时(秒)")
    parser.add_argument("--timeout-mcts", type=int, default=TIMEOUT_MCTS_DEFAULT, help="MCTS 单次运行超时(秒)")
    parser.add_argument("--no-csv", action="store_true", help="不导出 CSV")
    parser.add_argument("--quiet", action="store_true", help="不把子进程输出 tee 到终端，仅写 log")
    parser.add_argument("--gpu", type=str, default=None, help="单卡或串行时指定 GPU，如 6 或 0,1；默认用 CUDA_VISIBLE_DEVICES 或 0")
    parser.add_argument("--parallel", action="store_true", help="多 GPU 并行：用 nvidia-smi 找空闲 GPU，多个 workload 同时跑")
    parser.add_argument("--gpus", type=str, default=None, help="并行时使用的 GPU 列表，如 0,1,2,3；不填则自动检测显存空闲的 GPU")
    parser.add_argument("--gpu-memory-threshold", type=int, default=500, help="自动选 GPU 时，显存占用低于此值(MB)视为空闲 (默认 500)")
    parser.add_argument("--extra", type=str, default="", help="传给 main.py 的额外参数，如 --extra '--row_loss_weight 1.0 --use_bce' 以加快收敛到 100%%")
    args_cli = parser.parse_args()

    num_iterations = args_cli.iters
    eval_freq = args_cli.eval_freq
    benchmarks = args_cli.benchmarks or BENCHMARKS_DEFAULT
    mcts_sims = args_cli.mcts_sims
    mcts_rollout = args_cli.mcts_rollout
    timeout_baseline = args_cli.timeout_baseline
    timeout_mcts = args_cli.timeout_mcts
    export_csv = not args_cli.no_csv
    tee_stdout = not args_cli.quiet

    cwd = os.path.dirname(os.path.abspath(__file__))
    env_base = os.environ.copy()
    use_parallel = getattr(args_cli, "parallel", False)
    if not use_parallel:
        env_base["CUDA_VISIBLE_DEVICES"] = args_cli.gpu if args_cli.gpu is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "0")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    comparison_dir = os.path.join(LOG_DIR, f"comparison_{run_id}")
    results_file = os.path.join(comparison_dir, "summary.txt")
    csv_file = os.path.join(comparison_dir, "results.csv")
    os.makedirs(comparison_dir, exist_ok=True)
    run_info_path = os.path.join(comparison_dir, "run_info.txt")
    with open(run_info_path, "w") as f:
        f.write(f"run_id: {run_id}\n")
        f.write(f"started: {datetime.now().isoformat()}\n")
        f.write(f"benchmarks: {benchmarks}\n")
        f.write(f"iters: {num_iterations} eval_freq: {eval_freq}\n")
        f.write(f"mcts_sims: {mcts_sims} mcts_rollout: {mcts_rollout}\n")
        f.write(f"timeout_baseline: {timeout_baseline} timeout_mcts: {timeout_mcts}\n")
        f.write(f"parallel: {use_parallel}\n")
        f.write("gpus: (see below when parallel)\n")
    print(f"\n[本次运行] run_id={run_id}")
    print(f"  所有输出目录（仅此一次）: {comparison_dir}")
    print(f"  内含: *_baseline.log, *_mcts.log, summary.txt, results.csv, run_info.txt\n")

    py = "python -u experiments/main.py"
    extra_main = (getattr(args_cli, "extra", None) or "").strip()
    common_tpl = (
        "--num_iterations {num_iters} --eval_freq {eval_freq} "
        "--truthtable_file {benchmark}.txt --log_tb False --batch_size 10 "
        "--save_acc_threshold True --descent_tau True"
        + (" " + extra_main if extra_main else "")
    )

    benches_to_run = []
    for bench in benchmarks:
        truth_path = os.path.join(cwd, "truthtable", f"{bench}.truth")
        if not os.path.isfile(truth_path):
            print(f"[Skip] {bench}: no truthtable/{bench}.truth")
            continue
        benches_to_run.append(bench)

    all_results = []

    if use_parallel:
        gpus = args_cli.gpus
        if gpus is not None:
            gpu_list = [x.strip() for x in gpus.split(",") if x.strip()]
        else:
            gpu_list = [str(g) for g in get_available_gpus(getattr(args_cli, "gpu_memory_threshold", 500))]
        if not gpu_list:
            gpu_list = ["0"]
        print(f"[Parallel] 使用 GPU: {gpu_list}")
        with open(run_info_path, "a") as f:
            f.write(f"gpus_used: {','.join(gpu_list)}\n")
        tasks = []
        for bench in benches_to_run:
            common = common_tpl.format(num_iters=num_iterations, eval_freq=eval_freq, benchmark=bench)
            log_b = os.path.join(comparison_dir, f"{bench}_baseline.log")
            log_m = os.path.join(comparison_dir, f"{bench}_mcts.log")
            tasks.append((bench, "baseline", f"{py} {common}", log_b, timeout_baseline))
            tasks.append((bench, "mcts", f"{py} --use_mcts --mcts_simulations {mcts_sims} --mcts_rollout_iters {mcts_rollout} {common}", log_m, timeout_mcts))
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
                bench, method, cmd, log_path, timeout = task
                t0 = time.time()
                code, out = run_cmd_realtime(cmd, log_path, cwd, env, timeout=timeout, tee_stdout=False)
                elapsed = time.time() - t0
                result_queue.put((bench, method, code, out, elapsed))

        threads = [threading.Thread(target=worker, args=(g,)) for g in gpu_list]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for _ in range(len(tasks)):
            bench, method, code, out, elapsed = result_queue.get()
            m = parse_metrics(out)
            m["time_sec"] = elapsed
            m["exit_code"] = code
            m["benchmark"] = bench
            m["method"] = method
            all_results.append(m)
            print(f"  [Done] {bench} {method} best_acc={m['best_acc']:.4f} gates={m['final_gates']} time={elapsed:.0f}s")
    else:
        for bench in benches_to_run:
            common = common_tpl.format(
                num_iters=num_iterations,
                eval_freq=eval_freq,
                benchmark=bench,
            )
            print("\n" + "=" * 70)
            print(f"Benchmark: {bench}  (iters={num_iterations})")
            print("=" * 70)

            log_baseline = os.path.join(comparison_dir, f"{bench}_baseline.log")
            cmd_baseline = f"{py} {common}"
            print(f"\n>>> 基线（无 MCTS） log -> {log_baseline}")
            t0 = datetime.now()
            code1, out1 = run_cmd_realtime(cmd_baseline, log_baseline, cwd, env_base, timeout=timeout_baseline, tee_stdout=tee_stdout)
            t1 = datetime.now()
            m_baseline = parse_metrics(out1)
            m_baseline["time_sec"] = (t1 - t0).total_seconds()
            m_baseline["exit_code"] = code1
            m_baseline["benchmark"] = bench
            m_baseline["method"] = "baseline"
            all_results.append(m_baseline)
            print(f"    [Done] best_acc={m_baseline['best_acc']:.4f} gates={m_baseline['final_gates']} iter_to_100={m_baseline.get('iter_to_100')} time={m_baseline['time_sec']:.0f}s")

            log_mcts = os.path.join(comparison_dir, f"{bench}_mcts.log")
            cmd_mcts = f"{py} --use_mcts --mcts_simulations {mcts_sims} --mcts_rollout_iters {mcts_rollout} {common}"
            print(f"\n>>> MCTS (sims={mcts_sims}, rollout={mcts_rollout}) log -> {log_mcts}")
            t0 = datetime.now()
            code2, out2 = run_cmd_realtime(cmd_mcts, log_mcts, cwd, env_base, timeout=timeout_mcts, tee_stdout=tee_stdout)
            t2 = datetime.now()
            m_mcts = parse_metrics(out2)
            m_mcts["time_sec"] = (t2 - t0).total_seconds()
            m_mcts["exit_code"] = code2
            m_mcts["benchmark"] = bench
            m_mcts["method"] = "mcts"
            all_results.append(m_mcts)
            print(f"    [Done] best_acc={m_mcts['best_acc']:.4f} gates={m_mcts['final_gates']} iter_to_100={m_mcts.get('iter_to_100')} time={m_mcts['time_sec']:.0f}s")

    baselines = {r["benchmark"]: r for r in all_results if r["method"] == "baseline"}
    mcts_all = {r["benchmark"]: r for r in all_results if r["method"] == "mcts"}
    mcts_wins = []
    mcts_ties_better_gates = []
    baseline_wins = []

    for bench in baselines:
        if bench not in mcts_all:
            continue
        b, m = baselines[bench], mcts_all[bench]
        if m["best_acc"] > b["best_acc"]:
            mcts_wins.append((bench, b, m))
        elif m["best_acc"] == b["best_acc"]:
            if m["final_gates"] < b["final_gates"]:
                mcts_ties_better_gates.append((bench, b, m))
            elif m["final_gates"] > b["final_gates"]:
                baseline_wins.append((bench, b, m))
            else:
                # 门数相同：谁先到 100% 谁优
                mi = m.get("iter_to_100") or 999999
                bi = b.get("iter_to_100") or 999999
                if mi < bi:
                    mcts_ties_better_gates.append((bench, b, m))
                else:
                    baseline_wins.append((bench, b, m))
        else:
            baseline_wins.append((bench, b, m))

    lines = [
        "",
        "=" * 70,
        "多 Case 对比汇总 (MCTS vs 无 MCTS)",
        "=" * 70,
        f"run_id: {run_id}",
        f"Benchmarks: {benchmarks}",
        f"训练迭代数: {num_iterations}, eval_freq: {eval_freq}",
        f"MCTS: simulations={mcts_sims}, rollout_iters={mcts_rollout}",
        "",
        "--- 各 case 结果 ---",
    ]
    for bench in baselines:
        if bench not in mcts_all:
            continue
        b, m = baselines[bench], mcts_all[bench]
        lines.append(f"\n{bench}:")
        lines.append(f"  基线  best_acc={b['best_acc']:.4f}  gates={b['final_gates']}  lev={b['final_lev']}  100%={b['reached_100']}  iter_to_100={b.get('iter_to_100')}  gates_at_100={b.get('gates_at_100')}  time={b['time_sec']:.0f}s")
        lines.append(f"  MCTS  best_acc={m['best_acc']:.4f}  gates={m['final_gates']}  lev={m['final_lev']}  100%={m['reached_100']}  iter_to_100={m.get('iter_to_100')}  gates_at_100={m.get('gates_at_100')}  time={m['time_sec']:.0f}s")

    lines.extend([
        "",
        "--- MCTS 更优的 case（准确率更高）---",
        str([c[0] for c in mcts_wins]) if mcts_wins else "无",
        "",
        "--- 准确率相同但 MCTS 更优（门数更少或更快到 100%）---",
        str([c[0] for c in mcts_ties_better_gates]) if mcts_ties_better_gates else "无",
        "",
        "--- 基线更优或门数更少 ---",
        str([c[0] for c in baseline_wins]) if baseline_wins else "无",
        "",
        "=" * 70,
    ])
    report = "\n".join(lines)
    print(report)
    with open(results_file, "w") as f:
        f.write(report)
    print(f"\n汇总已写入 {comparison_dir}/summary.txt")

    if export_csv:
        with open(csv_file, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["benchmark", "method", "best_acc", "final_acc", "final_gates", "final_lev", "reached_100", "iter_to_100", "gates_at_100", "time_sec"])
            for r in all_results:
                w.writerow([
                    r["benchmark"], r["method"], r["best_acc"], r["final_acc"], r["final_gates"], r["final_lev"],
                    r["reached_100"], r.get("iter_to_100") or "", r.get("gates_at_100") or "", f"{r['time_sec']:.1f}",
                ])
        print(f"CSV 已写入 {comparison_dir}/results.csv")

    return 0


if __name__ == "__main__":
    sys.exit(main())
