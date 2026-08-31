#!/usr/bin/env python3
"""
把训练好的黑盒模型（如 RNN / Transformer）综合成真实 AIG 网表。
流程：
  1. 加载 checkpoint
  2. 枚举 2^n 个输入，导出预测真值表
  3. 若提供参考真值表，则做逐位精确校验；默认要求 100% 正确
  4. 调用 experiments/main.py 用 NASCO 综合该真值表
  5. 导出 .aag 并调用 ABC/Yosys 优化为 *_opt.aag

示例：
  python tools/synthesize_blackbox_to_aig.py \
    --checkpoint output/uint4_mul-rnn-256-2/1500_100acc.pth \
    --truth-table truthtable/uint4_mul.truth
"""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENTS = os.path.join(ROOT, "experiments")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if EXPERIMENTS not in sys.path:
    sys.path.insert(0, EXPERIMENTS)

import torch
from typing import Optional

from model_alt import export_truth_table


def _resolve_truth_table(path_or_name: Optional[str]) -> Optional[str]:
    if not path_or_name:
        return None
    path = path_or_name
    if not os.path.isabs(path):
        cand = os.path.join(ROOT, path)
        if os.path.isfile(cand):
            path = cand
        else:
            path = os.path.join(ROOT, "truthtable", path)
    if not path.endswith(".truth"):
        path += ".truth"
    return os.path.abspath(path)


def _read_truth(path: str):
    with open(path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    return lines


def _compare_truth(pred_path: str, ref_path: str):
    pred = _read_truth(pred_path)
    ref = _read_truth(ref_path)
    if len(pred) != len(ref):
        raise ValueError(f"output bits mismatch: pred={len(pred)} ref={len(ref)}")
    wrong_bits = 0
    wrong_rows = set()
    for row_idx, (p_line, r_line) in enumerate(zip(pred, ref)):
        if len(p_line) != len(r_line):
            raise ValueError(f"row width mismatch at output bit {row_idx}: pred={len(p_line)} ref={len(r_line)}")
        for col, (p, r) in enumerate(zip(p_line, r_line)):
            if p != r:
                wrong_bits += 1
                wrong_rows.add(col)
    return wrong_bits, len(wrong_rows)


def _best_synth_artifacts(synth_dir: str):
    if not os.path.isdir(synth_dir):
        return None, None
    files = [f for f in os.listdir(synth_dir) if f.endswith('.aag')]
    if not files:
        return None, None
    best = None
    best_key = (-1, -1)
    for f in files:
        base = f[:-4]
        score = 0
        it = 0
        if base.endswith('_100acc_opt'):
            score = 4
            it = int(base.replace('_100acc_opt', '') or 0)
        elif base.endswith('_100acc'):
            score = 3
            it = int(base.replace('_100acc', '') or 0)
        elif base.endswith('_opt'):
            score = 2
            m = re.match(r'(\d+)', base)
            it = int(m.group(1)) if m else 0
        else:
            m = re.match(r'(\d+)', base)
            score = 1 if m else 0
            it = int(m.group(1)) if m else 0
        key = (score, it)
        if key > best_key:
            best_key = key
            best = f
    best_path = os.path.join(synth_dir, best) if best else None
    opt_path = None
    if best_path and best_path.endswith('.aag'):
        base = best_path[:-4]
        if os.path.isfile(base + '_opt.aag'):
            opt_path = base + '_opt.aag'
    return best_path, opt_path


def main():
    ap = argparse.ArgumentParser(description="Synthesize a trained black-box model to real AIG via truth-table enumeration")
    ap.add_argument('--checkpoint', required=True, help='Path to .pth checkpoint')
    ap.add_argument('--truth-table', default=None, help='Reference .truth file; if provided, default requires exact match')
    ap.add_argument('--allow-inexact', action='store_true', help='Allow synthesis even when prediction is not 100%% exact')
    ap.add_argument('--batch-size-exp', type=int, default=10, help='NASCO synthesis batch_size exponent (default 10 -> 1024)')
    ap.add_argument('--num-iterations', type=int, default=50000, help='NASCO synthesis iterations')
    ap.add_argument('--eval-freq', type=int, default=100, help='NASCO synthesis eval frequency')
    ap.add_argument('--use-mcts', action='store_true', help='Use architecture search during NASCO synthesis')
    ap.add_argument('--mcts-simulations', type=int, default=20)
    ap.add_argument('--mcts-rollout-iters', type=int, default=2500)
    ap.add_argument('--output-dir', default=None, help='Directory for exported truth table and synthesized NASCO outputs')
    args = ap.parse_args()

    ckpt = os.path.abspath(args.checkpoint)
    if not os.path.isfile(ckpt):
        print(f"checkpoint not found: {ckpt}", file=sys.stderr)
        return 2

    model = torch.load(ckpt, map_location='cpu', weights_only=False)
    if not hasattr(model, 'in_dim') or not hasattr(model, 'out_dim'):
        print(f"unsupported model type for synthesis: {type(model)}", file=sys.stderr)
        return 2

    truth_ref = _resolve_truth_table(args.truth_table)
    out_root = os.path.abspath(args.output_dir or os.path.splitext(ckpt)[0] + '_synth')
    os.makedirs(out_root, exist_ok=True)

    pred_truth = os.path.join(out_root, 'predicted.truth')
    export_truth_table(model, model.in_dim, model.out_dim, pred_truth, device='cpu', truth_flip=True)
    print(f"[export] predicted truth table -> {pred_truth}")

    if truth_ref:
        wrong_bits, wrong_rows = _compare_truth(pred_truth, truth_ref)
        print(f"[compare] wrong_bits={wrong_bits} wrong_rows={wrong_rows}")
        if wrong_bits != 0 and not args.allow_inexact:
            print('[abort] prediction is not exact; refusing to synthesize inexact circuit. Use --allow-inexact to override.', file=sys.stderr)
            return 3

    synth_dir = os.path.join(out_root, 'synthesized_nasco')
    os.makedirs(synth_dir, exist_ok=True)
    cmd = [
        sys.executable,
        os.path.join(EXPERIMENTS, 'main.py'),
        '--truthtable_file', os.path.splitext(os.path.basename(truth_ref or pred_truth))[0],
        '--dataset_dir', pred_truth,
        '--save_dir_override', synth_dir,
        '--num_iterations', str(args.num_iterations),
        '--eval_freq', str(args.eval_freq),
        '--log_tb', 'False',
        '--batch_size', str(args.batch_size_exp),
        '--save_acc_threshold', 'True',
        '--descent_tau', 'True',
        '--stop_at_100', 'True',
        '--save_model', 'True',
        '--use_bce',
        '--optimize_aig',
    ]
    if args.use_mcts:
        cmd += [
            '--use_mcts',
            '--mcts_simulations', str(args.mcts_simulations),
            '--mcts_rollout_iters', str(args.mcts_rollout_iters),
        ]

    print('[synthesize] ' + ' '.join(cmd))
    r = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    print(r.stdout)
    if r.returncode != 0:
        if r.stderr:
            print(r.stderr, file=sys.stderr)
        print(f"[error] synthesis failed with exit code {r.returncode}", file=sys.stderr)
        return r.returncode

    best_aag, best_opt = _best_synth_artifacts(synth_dir)
    if best_aag:
        print(f"[result] synthesized_aag={best_aag}")
    if best_opt:
        print(f"[result] optimized_aag={best_opt}")
    if not best_aag:
        print('[warn] no synthesized .aag found in output directory', file=sys.stderr)
        return 4
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
