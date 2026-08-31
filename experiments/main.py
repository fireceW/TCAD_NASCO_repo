import argparse
import math
import os
import re
import random
import subprocess
import sys
import time as walltime

import numpy as np
import torch
import torch.nn.functional as F
import datetime
from torch.utils.tensorboard import SummaryWriter

from truth_table_datasets import TruthTableDataset
from model import NASCODifferentiableCircuit
from net_config import nasco_size


def str2bool(value):
    """Parse explicit true/false CLI values without bool('false') surprises."""
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {'1', 'true', 'yes', 'y', 'on'}:
        return True
    if normalized in {'0', 'false', 'no', 'n', 'off'}:
        return False
    raise argparse.ArgumentTypeError(f'expected a boolean value, got {value!r}')


def read_file_info(filename):
    try:
        with open(filename, 'r') as file:
            lines = file.readlines()
            if len(lines) == 0:
                print("None file content")
                return None, None
            first_line = lines[0].strip()
            m = len(first_line)
            n = len(lines)
            if not all(bit in '0' or '1' for line in lines for bit in line):
                print("Error in file content, only 0 and 1 are allowed")
                return None, None
            if m > 0 and (m & (m - 1)) == 0:
                return n, int(m.bit_length() - 1)
            else:
                print("Error in file content, the number of input bits should be a power of 2")
                return None, None
    except Exception as e:
        print(f"Read truthtable error: {e}")
        return None, None

def load_dataset(args):
    output_bits, input_bits = read_file_info(args.dataset_dir)
    args.input_bits = input_bits
    args.output_bits = output_bits
    print(f'data: {args.dataset_dir} \n in bit = {input_bits}, output_bits bit = {output_bits}')
    train_set = TruthTableDataset(input_nums=input_bits, truth_table_file = args.dataset_dir, truth_flip = args.truth_flip)
    test_set = train_set

    if input_bits <= args.batch_size:
        bs = 2 ** input_bits
    else:
        bs = 2 ** args.batch_size
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=bs, shuffle=True, pin_memory=True, drop_last=False, num_workers=4)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=2 ** input_bits, shuffle=False, pin_memory=True, drop_last=False)

    return train_loader, test_loader, test_set

def get_model(args):
    model_type = getattr(args, 'model_type', 'nasco')
    if model_type == 'nasco_rnn':
        from model import NASCORNN
        model = NASCORNN(
            in_dim=args.input_bits,
            out_dim=args.output_bits,
            hidden_size=getattr(args, 'nasco_rnn_hidden', 64),
            tau=getattr(args, 'tau_start', 0.7),
            device='cuda',
        )
    elif model_type == 'nasco_transformer':
        from model import NASCOTransformer
        model = NASCOTransformer(
            in_dim=args.input_bits,
            out_dim=args.output_bits,
            hidden_size=getattr(args, 'nasco_transformer_hidden', 64),
            tau=getattr(args, 'tau_start', 0.7),
            device='cuda',
        )
    elif model_type == 'logic_rnn':
        from model import LogicRNN
        model = LogicRNN(
            in_dim=args.input_bits,
            out_dim=args.output_bits,
            hidden_size=getattr(args, 'logic_rnn_hidden', 64),
            tau=getattr(args, 'tau_start', 0.7),
            device='cuda',
            reuse_bias=getattr(args, 'logic_rnn_reuse_bias', 1.0),
            readout_bias=getattr(args, 'logic_rnn_readout_bias', 0.2),
        )
    elif model_type == 'rnn':
        from model_alt import TruthTableRNN
        model = TruthTableRNN(
            in_dim=args.input_bits,
            out_dim=args.output_bits,
            hidden_size=getattr(args, 'rnn_hidden', 128),
            num_layers=getattr(args, 'rnn_layers', 2),
        )
    elif model_type == 'transformer':
        from model_alt import TruthTableTransformer
        model = TruthTableTransformer(
            in_dim=args.input_bits,
            out_dim=args.output_bits,
            d_model=getattr(args, 'transformer_d_model', 64),
            nhead=getattr(args, 'transformer_nhead', 4),
            num_encoder_layers=getattr(args, 'transformer_layers', 3),
            dim_feedforward=getattr(args, 'transformer_ff_dim', 128),
        )
    else:
        model = NASCODifferentiableCircuit(in_dim=args.input_bits,
            out_dim=args.output_bits,
            up_k=args.up_k,
            up_l=args.up_l,
            down_k=args.down_k,
            down_l=args.down_l,
            tau=1.0,
            descent_layer=args.regularized_skip_connection,
            descent_layer_in=args.regularized_skip_connection)

    print(model)
    model = model.to('cuda')
    return model

def cal_wrong_rate(model, train_loader):
    wrong_rate_sum = 0
    count = 0
    for _, (x_bs, y_bs) in enumerate(train_loader):
        x_bs = x_bs.to('cuda').to(torch.float32)
        y_bs = y_bs.to('cuda').to(torch.float32)
        model.train(False)
        x_out = model(x_bs)
        different_elements = (x_out != y_bs)
        wrong_items = torch.sum(different_elements)
        wrong_rate_sum += wrong_items / (y_bs.shape[0] * y_bs.shape[1])
        count += 1

    return wrong_rate_sum/count

def train(model, train_loader, loss_fn, optimizer, args, epoch, iteration=0, best_acc=0, runtime_stats=None):

    loss_acc_each_y = torch.zeros([args.output_bits], device='cuda')
    loss_acc_sum = 0
    batch_count = 0

    if args.boolean_hardness_aware_loss_2 and best_acc >= 0.99:
        wrong_rate = cal_wrong_rate(model, train_loader)

    for _, (x_bs, y_bs) in enumerate(train_loader):
        iteration += 1
        x_bs = x_bs.to('cuda').to(torch.float32)
        y_bs = y_bs.to('cuda').to(torch.float32)

        model.train()
        x = model(x_bs)

        if getattr(args, 'use_bce', False):
            x_clamp = torch.clamp(x, 1e-7, 1.0 - 1e-7)
            loss_acc_each_node = F.binary_cross_entropy(x_clamp, y_bs.float(), reduction='none')
        else:
            loss_acc_each_node = loss_fn(x, y_bs.float())
        o_y = torch.abs(x.detach()-y_bs)

        hardness_threshold = getattr(args, 'hardness_acc_threshold', 0.95)
        if args.boolean_hardness_aware_loss_1 and best_acc > hardness_threshold:
            o_y = torch.abs(x.detach()-y_bs)
            hard_example_weight = torch.exp(2 * (o_y - 0.3))
            loss_acc_each_node = hard_example_weight * loss_acc_each_node

        loss_acc_each_column = torch.sum(loss_acc_each_node, dim=0)
        loss_acc_each_y += loss_acc_each_column
        loss_acc = torch.sum(loss_acc_each_column)

        # Row-level loss: 每行取输出与标签差的最大绝对值，鼓励整行全对，提升 row_accuracy
        if getattr(args, 'row_loss_weight', 0.0) > 0:
            row_worst_error = torch.max(torch.abs(x - y_bs), dim=1)[0]  # (batch,)
            loss_row = row_worst_error.mean()
            loss_acc = loss_acc + args.row_loss_weight * loss_row

        if hasattr(model, 'gate_regularization') and getattr(args, 'logic_gate_loss_weight', 0.0) > 0:
            start_acc = getattr(args, 'logic_gate_loss_start_acc', 0.95)
            full_acc = max(start_acc, getattr(args, 'logic_gate_loss_full_acc', 0.999))
            if best_acc >= start_acc:
                if full_acc == start_acc:
                    gate_weight = args.logic_gate_loss_weight
                else:
                    progress = min(1.0, max(0.0, (best_acc - start_acc) / (full_acc - start_acc)))
                    gate_weight = args.logic_gate_loss_weight * progress
                loss_acc = loss_acc + gate_weight * model.gate_regularization()

        if args.boolean_hardness_aware_loss_2 and best_acc >=0.99:
            if wrong_rate > 0:
                loss_acc = loss_acc / (wrong_rate*args.boolean_hardness_aware_loss_beta)

        loss_acc_sum += loss_acc
        batch_count += 1

        optimizer.zero_grad()
        loss_acc.backward()
        # 用梯度范数裁剪替代逐参数 clamp，保留方向、避免梯度消失，利于 loss 持续下降
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=getattr(args, 'grad_clip_norm', 1.0))

        optimizer.step()

        if args.save_model and iteration % args.save_model_freq == 0:
            print(f"Save model")
            pth_path = os.path.join(args.save_dir, f"{iteration}.pth")
            torch.save(model, pth_path)
            try:
                aag_path = os.path.join(args.save_dir, f"{iteration}.aag")
                model.save_aiger_ascii(aag_path, comment=f"NASCO iter={iteration}")
                print(f"Save AIG: {aag_path}")
                if getattr(args, 'optimize_aig', False):
                    opt_elapsed = _run_aig_optimizer(aag_path, args.save_dir)
                    if runtime_stats is not None:
                        runtime_stats['optimize_aig_sec'] += opt_elapsed
            except Exception as e:
                print(f"Save AIG failed: {e}")


    loss_acc_each_y = loss_acc_each_y
    # 返回本 epoch 平均每 batch 的 loss，便于观察下降趋势（总和对 batch 数敏感、波动大）
    mean_loss = loss_acc_sum / max(1, batch_count)
    return mean_loss.item()

def eval(model, test_loader, mode, args):
    with torch.no_grad():
        model.train(mode=mode)

        wrong_elements = 0
        total_elements = 0
        correct_rows = 0
        total_rows = 0

        for _, (x_bs, y_bs) in enumerate(test_loader):
            x_bs = x_bs.to('cuda').to(torch.float32)
            y_bs = y_bs.to('cuda').to(torch.float32)

            x_out = model(x_bs)
            # 统一按 0.5 阈值二值化，使不同 NASCO 后端使用一致的评估语义。
            x_out = (x_out > 0.5).float()

            different_elements = (x_out != y_bs)

            wrong_elements += torch.sum(different_elements).item()
            total_elements += y_bs.numel()

            # calculation of row accuracy
            row_errors = torch.sum(x_out != y_bs, dim=1)
            row_correct = (row_errors == 0).to(torch.float32)
            correct_rows += torch.sum(row_correct).item()
            total_rows += x_bs.shape[0]

        element_accuracy = 1 - wrong_elements / total_elements
        row_accuracy = correct_rows / total_rows
        print(f"all_wrongs = {wrong_elements}")
        # 单输出时每行只有 1 个元素，行对等价于元素对，故二者必然相等
        if getattr(args, "output_bits", 1) == 1:
            print(f"acc (element=row, 单输出) = {element_accuracy}")
        else:
            print(f"element_accuracy={element_accuracy}, row_accuracy={row_accuracy}")

    return element_accuracy


def _aag_gate_count(aag_path):
    """读 .aag 首行 aag M I L O A，返回 AND 门数 A；文件不存在或格式错误返回 None。"""
    if not os.path.isfile(aag_path):
        return None
    try:
        with open(aag_path, "r") as f:
            line = f.readline()
        m = re.match(r"aag\s+\d+\s+\d+\s+\d+\s+\d+\s+(\d+)", line)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def _run_aig_optimizer(aag_path, save_dir):
    """调用 tools/optimize_aig.py 对刚保存的 .aag 做逻辑综合优化，生成 *_opt.aag，并记录优化前后门数。"""
    t0 = walltime.perf_counter()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(root, "tools", "optimize_aig.py")
    if not os.path.isfile(script):
        return 0.0
    base, ext = os.path.splitext(aag_path)
    out_path = base + "_opt.aag"
    gates_before = _aag_gate_count(aag_path)
    try:
        r = subprocess.run(
            [sys.executable, script, aag_path, "-o", out_path],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if r.returncode == 0:
            gates_after = _aag_gate_count(out_path)
            before_s = str(gates_before) if gates_before is not None else "?"
            after_s = str(gates_after) if gates_after is not None else "?"
            elapsed = walltime.perf_counter() - t0
            msg = (
                f"AIG 优化: {os.path.basename(aag_path)}  优化前门数={before_s}  "
                f"优化后门数={after_s}  输出={os.path.basename(out_path)}  wall_time={elapsed:.2f}s"
            )
            print(msg)
            log_file = os.path.join(save_dir, "optimize_aig.log")
            try:
                with open(log_file, "a") as f:
                    f.write(msg + "\n")
            except Exception:
                pass
            return elapsed
        elif r.stderr:
            print(f"Optimize AIG stderr: {r.stderr.strip()}")
    except Exception as e:
        print(f"Optimize AIG failed: {e}")
    return walltime.perf_counter() - t0


def _init_metrics_log(args):
    """Initialize a plain-text metrics log for later grep/aggregation."""
    if not getattr(args, 'log_metrics', True):
        return None

    log_path = getattr(args, 'metrics_log_file', None)
    if not log_path:
        log_path = os.path.join(args.save_dir, 'metrics.tsv')
    else:
        log_path = os.path.abspath(log_path)

    log_dir = os.path.dirname(log_path)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    if not os.path.exists(log_path) or os.path.getsize(log_path) == 0:
        with open(log_path, 'w') as f:
            f.write(
                "iteration\tepoch\tacc\tbest_acc\tloss\tlr\ttau\telapsed_sec\tconnected_gates\tdepth\ttotal_nodes\tsave_dir\ttruthtable\n"
            )
    return log_path


def _append_metrics_log(log_path, row):
    """Append one evaluation record to the metrics log."""
    if not log_path:
        return
    with open(log_path, 'a') as f:
        f.write(
            f"{row['iteration']}\t{row['epoch']}\t{row['acc']:.9f}\t{row['best_acc']:.9f}\t"
            f"{row['loss']:.9f}\t{row['lr']:.9f}\t{row['tau']:.9f}\t{row['elapsed_sec']:.6f}\t{row['connected_gates']}\t"
            f"{row['depth']:.9f}\t{row['total_nodes']}\t{row['save_dir']}\t{row['truthtable']}\n"
        )


def _flush_runtime_summary(args, runtime_stats, now=None):
    """Write stage-wise wall-clock runtime to <save_dir>/runtime_summary.tsv."""
    if not getattr(args, 'save_dir', None):
        return None

    if now is None:
        now = walltime.perf_counter()

    raw_training_loop_sec = 0.0
    if runtime_stats.get('training_wall_start_sec') is not None:
        raw_training_loop_sec = max(0.0, now - runtime_stats['training_wall_start_sec'])

    exactification_sec = (
        runtime_stats.get('optimize_aig_sec', 0.0)
        + runtime_stats.get('synthesize_nasco_sec', 0.0)
        + runtime_stats.get('continue_reinit_sec', 0.0)
    )
    training_sec = max(0.0, raw_training_loop_sec - exactification_sec)
    total_runtime_sec = max(0.0, now - runtime_stats.get('program_start_sec', now))

    rows = [
        ('dataset_load_sec', runtime_stats.get('dataset_load_sec', 0.0)),
        ('arch_search_sec', runtime_stats.get('arch_search_sec', 0.0)),
        ('model_build_sec', runtime_stats.get('model_build_sec', 0.0)),
        ('training_loop_sec_raw', raw_training_loop_sec),
        ('training_sec', training_sec),
        ('optimize_aig_sec', runtime_stats.get('optimize_aig_sec', 0.0)),
        ('synthesize_nasco_sec', runtime_stats.get('synthesize_nasco_sec', 0.0)),
        ('continue_reinit_sec', runtime_stats.get('continue_reinit_sec', 0.0)),
        ('exactification_sec', exactification_sec),
        ('total_runtime_sec', total_runtime_sec),
    ]

    summary_path = os.path.join(args.save_dir, 'runtime_summary.tsv')
    with open(summary_path, 'w') as f:
        f.write('stage\tseconds\n')
        for stage, seconds in rows:
            f.write(f'{stage}\t{seconds:.6f}\n')

    print(f'[Runtime] summary written to {summary_path}')
    for stage, seconds in rows:
        print(f'[Runtime] {stage}={seconds:.2f}s')
    return summary_path


def get_args():
    parser = argparse.ArgumentParser(description='Train logic gate network on the various datasets.')

    parser.add_argument('--truthtable_file', type=str)
    parser.add_argument('--arch_name', type=str, default=None, help='optional net_config key override; useful when dataset naming differs from the architecture-tuned benchmark naming')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--truth_flip', type=str2bool, default=True, help='flip the truth table from order "00 01 10 11" to "11 01 10 00", suit for "cec" in abc') #

    parser.add_argument('--batch_size', type=int, default=10, help='batch size (default: 2^10)')
    parser.add_argument('--learning_rate', type=float, default=0.02, help='learning rate')
    parser.add_argument('--num_iterations', type=int, default=100000)
    parser.add_argument('--eval_freq', type=int, default=100)

    parser.add_argument('--down_k', type=int, default=None, help='override NASCO down width')
    parser.add_argument('--down_l', type=int, default=None, help='override NASCO down depth')
    parser.add_argument('--up_k', type=int, default=None, help='override NASCO up width')
    parser.add_argument('--up_l', type=int, default=None, help='override NASCO up depth')

    parser.add_argument('--regularized_skip_connection', type=str2bool, default=True, help='promote connections to closer nodes')

    parser.add_argument('--boolean_hardness_aware_loss_1',type=str2bool, default=True, help='setup hardness aware loss part1 after acc=95')
    # parser.add_argument('--boolean_hardness_aware_loss_alpha', type=float, default=2)
    parser.add_argument('--boolean_hardness_aware_loss_2', type=str2bool, default=True, help='start hardness aware loss part2 after acc=99') #
    parser.add_argument('--boolean_hardness_aware_loss_beta', type=int, default=10)
    parser.add_argument('--row_loss_weight', type=float, default=0.0, help='weight for row-level loss (max error per row); >0 helps row_accuracy on multi-output benchmarks')
    parser.add_argument('--descent_tau', type=str2bool, default=True)
    parser.add_argument('--descent_tau_at', type=float, default=0.95, help='when acc >= this use acc-based tau; else use iteration-based tau')
    parser.add_argument('--tau_decay_iters', type=int, default=6000, help='tau 随 iter 衰减的尺度，越大 tau 降得越慢')
    parser.add_argument('--hardness_acc_threshold', type=float, default=0.95, help='start hard-example weighting when acc > this (default 0.95; try 0.9 for faster convergence)')
    parser.add_argument('--lr_scheduler', type=str2bool, default=True, help='use ReduceLROnPlateau to decay LR when acc plateaus (faster convergence to 100%%)')
    parser.add_argument('--lr_patience', type=int, default=10, help='patience (number of evals) before reducing LR')
    parser.add_argument('--lr_factor', type=float, default=0.5, help='factor to multiply LR when plateau')
    parser.add_argument('--min_lr', type=float, default=1e-3, help='minimum LR (default 1e-3 避免后期学习率过小难收敛)')
    parser.add_argument('--lr_scheduler_min_acc', type=float, default=0.6, help='only reduce LR when best_acc >= this (default 0.6, avoid killing LR at ~50%%)')
    parser.add_argument('--grad_clip_norm', type=float, default=1.0, help='clip_grad_norm_ max_norm (default 1.0)')
    parser.add_argument('--use_bce', action='store_true', help='use BCE loss instead of MSE for binary outputs (sharper gradients)')

    parser.add_argument('--stop_at_100', type=str2bool, default=True, help='stop training when acc=100')
    parser.add_argument('--save_model', type=str2bool, default=True)
    parser.add_argument('--save_model_freq', type=int, default=1000)
    parser.add_argument('--save_acc_threshold', type=str2bool, default=False, help='save results after acc=99')
    parser.add_argument('--log_tb', type=str2bool, default=True)
    parser.add_argument('--log_metrics', type=str2bool, default=True, help='write per-eval metrics to a plain-text TSV log')
    parser.add_argument('--metrics_log_file', type=str, default=None, help='optional plain-text metrics log path; default is <save_dir>/metrics.tsv')

    # MCTS 架构搜索：对 width_up/down、depth_up/down 进行搜索
    parser.add_argument('--use_mcts', action='store_true', help='use MCTS to search layer widths and depths before training')
    parser.add_argument('--mcts_simulations', type=int, default=20, help='number of MCTS simulations')
    parser.add_argument('--mcts_rollout_iters', type=int, default=8000, help='training iterations per MCTS rollout (default 8000 for stronger architecture discrimination)')
    parser.add_argument('--mcts_gate_penalty', type=float, default=1e-4, help='penalty on gate count in reward')
    parser.add_argument('--mcts_depth_penalty', type=float, default=5e-4, help='penalty on logic depth in reward')
    parser.add_argument('--mcts_iter_penalty', type=float, default=1e-5, help='penalty on iter_to_100 for solved-case reward')
    parser.add_argument('--mcts_unsolved_element_weight', type=float, default=0.05, help='auxiliary weight on element accuracy when row_acc < 1.0')
    parser.add_argument('--mcts_reward_mode', type=str, default='auto', choices=['auto', 'solved', 'near_correct', 'unsolved'], help='auto: infer solved/near-correct from baseline rollout; solved: solved-only lexicographic reward; near_correct: enforce accuracy floor before PPA; unsolved: accuracy-first fallback')
    parser.add_argument('--mcts_init_mode', type=str, default='baseline', choices=['baseline', 'suggested'], help='baseline: start search from net_config architecture when available; suggested: start from generic heuristic architecture')
    parser.add_argument('--mcts_near_correct_threshold', type=float, default=0.98, help='when reward_mode=auto, treat baseline rollout row_acc >= this value as near-correct')
    parser.add_argument('--mcts_accuracy_floor', type=float, default=None, help='absolute row-accuracy floor for near-correct NAS; default derives from baseline rollout')
    parser.add_argument('--mcts_accuracy_floor_abs', type=float, default=0.95, help='minimum allowed accuracy floor when reward_mode=near_correct/auto')
    parser.add_argument('--mcts_accuracy_floor_margin', type=float, default=0.01, help='derived floor = max(abs_floor, baseline_row_acc - margin)')
    parser.add_argument('--mcts_floor_violation_penalty', type=float, default=8.0, help='penalty weight when a near-correct candidate falls below the accuracy floor')
    parser.add_argument('--mcts_near_correct_row_weight', type=float, default=4.0, help='reward slope on row_acc above the near-correct floor')
    parser.add_argument('--mcts_solved_bonus', type=float, default=2.0, help='base reward bonus for candidates that hit 100%% during rollout')
    parser.add_argument('--mcts_near_correct_bonus', type=float, default=1.0, help='base reward bonus for candidates that satisfy the near-correct floor')
    parser.add_argument('--optimize_aig', action='store_true', help='after saving .aag, run ABC/Yosys to optimize and save *_opt.aag')
    parser.add_argument('--continue_from_opt_aag', action='store_true', help='after reaching 100%% and saving _opt.aag, re-init model from _opt.aag and continue training')
    parser.add_argument('--opt_aag_continue_iters', type=int, default=2000, help='extra training iters after re-init from optimized AAG (default 2000)')

    # 可选架构：nasco(MLP式) / nasco_rnn(基于RNN的可导出门) / rnn / transformer
    parser.add_argument('--model_type', type=str, default='nasco', choices=['nasco', 'nasco_rnn', 'nasco_transformer', 'logic_rnn', 'rnn', 'transformer'], help='nasco/nasco_rnn/nasco_transformer/logic_rnn: 有门可导出; rnn/transformer: 黑盒')
    parser.add_argument('--nasco_rnn_hidden', type=int, default=64, help='NASCORNN 每步 AND 门数 (默认 64 提升表达能力)')
    parser.add_argument('--nasco_transformer_hidden', type=int, default=64, help='NASCOTransformer 每步 AND 门数')
    parser.add_argument('--logic_rnn_hidden', type=int, default=64, help='LogicRNN 每步 NAND 门数')
    parser.add_argument('--logic_rnn_reuse_bias', type=float, default=1.0, help='bias toward reusing previous hidden nodes')
    parser.add_argument('--logic_rnn_readout_bias', type=float, default=0.2, help='bias toward earlier readout nodes to reduce connected gates')
    parser.add_argument('--logic_gate_loss_weight', type=float, default=0.0, help='weight of differentiable gate-usage regularization for logic_rnn')
    parser.add_argument('--logic_gate_loss_start_acc', type=float, default=0.95, help='start applying gate regularization after best_acc reaches this threshold')
    parser.add_argument('--logic_gate_loss_full_acc', type=float, default=0.999, help='gate regularization ramps to full weight by this accuracy')
    parser.add_argument('--tau_start', type=float, default=0.7, help='NASCORNN/NASCOTransformer 初始 tau (默认 0.7 更锐利利于收敛)')
    parser.add_argument('--rnn_hidden', type=int, default=128, help='RNN hidden size')
    parser.add_argument('--rnn_layers', type=int, default=2, help='RNN num layers')
    parser.add_argument('--transformer_d_model', type=int, default=64, help='Transformer d_model')
    parser.add_argument('--transformer_nhead', type=int, default=4, help='Transformer attention heads')
    parser.add_argument('--transformer_layers', type=int, default=3, help='Transformer encoder layers')
    parser.add_argument('--transformer_ff_dim', type=int, default=128, help='Transformer FFN dim')
    parser.add_argument('--dataset_dir', type=str, default=None, help='override path to .truth (for synthesis from RNN/Transformer)')
    parser.add_argument('--save_dir_override', type=str, default=None, help='override save_dir (for synthesis run)')
    parser.add_argument('--synthesize_to_nasco', action='store_true', help='when RNN/Transformer reaches 100%%, export its truth table and synthesize a NASCO circuit')
    parser.add_argument('--synthesize_timeout', type=int, default=7200, help='timeout (sec) for the NASCO synthesis subprocess (default 7200)')

    return parser.parse_args()

if __name__ == '__main__':

    ####################################################################################################################
    args = get_args()
    runtime_stats = {
        'program_start_sec': walltime.perf_counter(),
        'dataset_load_sec': 0.0,
        'arch_search_sec': 0.0,
        'model_build_sec': 0.0,
        'optimize_aig_sec': 0.0,
        'synthesize_nasco_sec': 0.0,
        'continue_reinit_sec': 0.0,
        'training_wall_start_sec': None,
    }

    args.truthtable_name = os.path.splitext(args.truthtable_file)[0]
    args.arch_name = args.arch_name or args.truthtable_name
    if getattr(args, 'dataset_dir', None):
        args.dataset_dir = os.path.abspath(args.dataset_dir)
    else:
        args.dataset_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'truthtable', f'{args.truthtable_name}.truth')

    # 提前加载数据集（MCTS 与正式训练共用）
    dataset_t0 = walltime.perf_counter()
    train_loader, test_loader, test_set = load_dataset(args)
    runtime_stats['dataset_load_sec'] = walltime.perf_counter() - dataset_t0

    model_type = getattr(args, 'model_type', 'nasco')
    # 网络尺寸：NASCO 核心模型使用 net_config；NASCORNN 使用 hidden_size。
    if model_type == 'nasco_rnn':
        args.up_k = args.down_k = args.up_l = args.down_l = 0
        args.save_dir = f"./output/{args.truthtable_name}-nasco_rnn-{getattr(args, 'nasco_rnn_hidden', 64)}/"
    elif model_type == 'nasco_transformer':
        args.up_k = args.down_k = args.up_l = args.down_l = 0
        args.save_dir = f"./output/{args.truthtable_name}-nasco_tf-{getattr(args, 'nasco_transformer_hidden', 64)}/"
    elif model_type == 'logic_rnn':
        args.up_k = args.down_k = args.up_l = args.down_l = 0
        args.save_dir = f"./output/{args.truthtable_name}-logic_rnn-{getattr(args, 'logic_rnn_hidden', 64)}/"
    elif model_type == 'nasco':
        manual_arch = (args.up_k, args.down_k, args.up_l, args.down_l)
        if any(v is not None for v in manual_arch):
            assert all(v is not None for v in manual_arch), 'please provide all of --up_k --down_k --up_l --down_l together'
            has_baseline_arch = True
            baseline_arch = manual_arch
        else:
            has_baseline_arch = nasco_size.__contains__(args.arch_name)
            if has_baseline_arch:
                baseline_arch = (
                    nasco_size[args.arch_name]['width_up'],
                    nasco_size[args.arch_name]['width_down'],
                    nasco_size[args.arch_name]['depth_up'],
                    nasco_size[args.arch_name]['depth_down'],
                )
            else:
                baseline_arch = None
        if getattr(args, 'use_mcts', False):
            from mcts_arch_search import MCTSArchSearch, suggest_initial_arch
            if args.mcts_init_mode == 'baseline' and baseline_arch is not None:
                initial_arch = baseline_arch
            else:
                initial_arch = suggest_initial_arch(args.input_bits, args.output_bits)
            print(
                f'[MCTS] Searching architecture (initial={initial_arch}, sims={args.mcts_simulations}, '
                f'rollout_iters={args.mcts_rollout_iters}, reward_mode={args.mcts_reward_mode}, init_mode={args.mcts_init_mode})'
            )
            arch_search_t0 = walltime.perf_counter()
            mcts = MCTSArchSearch(
                initial_arch,
                args,
                train_loader,
                test_loader,
                n_simulations=args.mcts_simulations,
                n_rollout_iters=args.mcts_rollout_iters,
                gate_penalty=args.mcts_gate_penalty,
            )
            best_arch = mcts.run(verbose=True)
            runtime_stats['arch_search_sec'] += walltime.perf_counter() - arch_search_t0
            args.up_k, args.down_k, args.up_l, args.down_l = best_arch
            print(f'[MCTS] Best architecture: width_up={args.up_k}, width_down={args.down_k}, depth_up={args.up_l}, depth_down={args.down_l}')
        else:
            assert has_baseline_arch, f'arch_name {args.arch_name} not in size dict. Please add size in net_config.py'
            args.up_k, args.down_k, args.up_l, args.down_l = baseline_arch
        args.save_dir = f"./output/{args.truthtable_name}-{args.down_k}-{args.down_l}-{args.up_k}-{args.up_l}/"
    else:
        args.up_k = args.down_k = args.up_l = args.down_l = 0
        suffix = model_type
        if model_type == 'rnn':
            suffix = f"rnn-{getattr(args, 'rnn_hidden', 128)}-{getattr(args, 'rnn_layers', 2)}"
        elif model_type == 'transformer':
            suffix = f"tf-{getattr(args, 'transformer_d_model', 64)}-{getattr(args, 'transformer_layers', 3)}"
        args.save_dir = f"./output/{args.truthtable_name}-{suffix}/"

    if getattr(args, 'save_dir_override', None):
        args.save_dir = os.path.abspath(args.save_dir_override)

    timestamp_str = datetime.datetime.now().strftime('%Y-%m-%d,%H:%M:%S')
    print(f'tb_log is {args.log_tb}')
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    writer = None
    if args.log_tb:
        tb_dir = f"./tb_log/{args.truthtable_name}-{args.down_k}-{args.down_l}/{args.seed}/{timestamp_str}"
        args.tb_dir = tb_dir
        txt_dir = os.path.join(tb_dir, 'args.txt')
        if not os.path.exists(tb_dir):
            os.makedirs(tb_dir)
        writer = SummaryWriter(tb_dir)
        print(f'created writer, {tb_dir}')

    metrics_log_path = _init_metrics_log(args)
    if metrics_log_path:
        print(f'plain metrics log: {metrics_log_path}')

    if args.save_acc_threshold:
        thresholds_to_save = [0.98,0.99,0.991,0.992,0.993,0.994,0.995,0.996,0.997,0.998,0.999,0.9993,0.9995,0.9997]
        current_threshold_index = 0

    ####################################################################################################################

    print(vars(args))
    assert args.num_iterations % args.eval_freq == 0, (
        f'iteration count ({args.num_iterations}) has to be divisible by evaluation frequency ({args.eval_freq})'
    )

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    # train_loader, test_loader 已在前面加载
    model_build_t0 = walltime.perf_counter()
    model = get_model(args)
    runtime_stats['model_build_sec'] = walltime.perf_counter() - model_build_t0
    loss_fn = torch.nn.MSELoss(reduce=False)
    optim = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = None
    if getattr(args, 'lr_scheduler', True):
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim, mode='max', factor=getattr(args, 'lr_factor', 0.5),
            patience=getattr(args, 'lr_patience', 10), min_lr=getattr(args, 'min_lr', 5e-4)
        )

    node, _, init_gates, init_inverters = model.count_connected_node()
    list_of_gates = [init_gates]
    if getattr(args, 'model_type', 'nasco') in ('rnn', 'transformer'):
        print(f'init params = {node} (circuit gates after --synthesize_to_nasco)')
    else:
        print(f'init node {node}, init inverters {init_inverters}')

    ####################################################################################################################

    best_acc = 0
    best_node = 1e10
    epoch = 0
    iteration = 0
    runtime_stats['training_wall_start_sec'] = walltime.perf_counter()

    while iteration < args.num_iterations:
        torch.cuda.empty_cache()
        loss = 0

        loss = train(
            model,
            train_loader,
            loss_fn,
            optim,
            args,
            epoch,
            iteration=iteration,
            best_acc=best_acc,
            runtime_stats=runtime_stats,
        )
        iteration += len(train_loader)

        if (epoch+1) % np.clip((args.eval_freq // len(train_loader)),1,None) == 0:
            torch.cuda.empty_cache()
            print("\nEpoch:",epoch+1)
            print("Iteration:",iteration)

            train_accuracy_eval_mode = eval(model, test_loader, False, args)

            print("loss:", loss)
            print('acc_eval_mode: ', train_accuracy_eval_mode)
            if scheduler is not None:
                print('lr:', optim.param_groups[0]['lr'])
            # 门数/层数（NASCO 核心模型直接给出；其他后端需综合后得到）。
            node, lev, gates, invs = model.count_connected_node()
            g = gates[args.input_bits : len(gates) - args.output_bits].sum().item() if gates.numel() > args.input_bits + args.output_bits else 0
            if getattr(args, 'model_type', 'nasco') in ('rnn', 'transformer') and g == 0:
                print('params = ', node, '(circuit gates: run with --synthesize_to_nasco after 100%%)  lev = ', lev)
            else:
                print('total gates = ', g, 'lev = ', lev)

            current_lr = optim.param_groups[0]['lr']
            current_tau = float(model.tau) if hasattr(model, 'tau') else -1.0
            _append_metrics_log(
                metrics_log_path,
                {
                    'iteration': iteration,
                    'epoch': epoch + 1,
                    'acc': train_accuracy_eval_mode,
                    'best_acc': max(best_acc, train_accuracy_eval_mode),
                    'loss': float(loss),
                    'lr': float(current_lr),
                    'tau': current_tau,
                    'elapsed_sec': walltime.perf_counter() - runtime_stats['training_wall_start_sec'],
                    'connected_gates': int(g),
                    'depth': float(lev),
                    'total_nodes': int(node),
                    'save_dir': os.path.abspath(args.save_dir),
                    'truthtable': os.path.abspath(args.dataset_dir),
                },
            )

            if args.log_tb:
                writer.add_scalar('acc', train_accuracy_eval_mode, iteration)
                writer.add_scalar('loss/loss_acc', loss, iteration)
                writer.add_scalar('nodes/nodes', node, iteration)
                writer.add_scalar('nodes/lev', lev, iteration)

            # 仅当 best_acc 达到阈值后才参与 LR 衰减，避免在 ~50% 时就把 LR 压死
            if scheduler is not None and best_acc >= getattr(args, 'lr_scheduler_min_acc', 0.6):
                scheduler.step(train_accuracy_eval_mode)

            # tau 随 iteration 衰减，使 train/eval 对齐，不依赖先到高 acc
            if getattr(args, 'descent_tau', True) and hasattr(model, 'tau'):
                tau_at = getattr(args, 'descent_tau_at', 0.95)
                if best_acc >= tau_at:
                    tau = max(0.2, 1.5 - math.exp(70 * (best_acc - 1)))
                else:
                    tau = max(0.2, 1.0 - iteration / getattr(args, 'tau_decay_iters', 6000))
                model.tau = tau

            if train_accuracy_eval_mode > best_acc:
                best_acc = train_accuracy_eval_mode
                print('IS THE BEST ACC UNTIL NOW.')

                if args.save_model:
                    best_pth_path = os.path.join(args.save_dir, "best_acc.pth")
                    torch.save(model, best_pth_path)
                    try:
                        best_aag_path = os.path.join(args.save_dir, "best_acc.aag")
                        model.save_aiger_ascii(best_aag_path, comment=f"NASCO best acc iter={iteration} acc={best_acc}")
                    except Exception as e:
                        print(f"Save best AIG failed: {e}")

                if args.save_acc_threshold and args.save_model and best_acc >= thresholds_to_save[current_threshold_index]:
                    acc_str = int(best_acc * 1000)
                    pth_path = os.path.join(args.save_dir, f"{iteration}_{acc_str}.pth")
                    torch.save(model, pth_path)
                    print(f"Save model")
                    try:
                        aag_path = os.path.join(args.save_dir, f"{iteration}_{acc_str}.aag")
                        model.save_aiger_ascii(aag_path, comment=f"NASCO iter={iteration} acc={best_acc}")
                        print(f"Save AIG: {aag_path}")
                        if getattr(args, 'optimize_aig', False):
                            runtime_stats['optimize_aig_sec'] += _run_aig_optimizer(aag_path, args.save_dir)
                    except Exception as e:
                        print(f"Save AIG failed: {e}")
                    if current_threshold_index < len(thresholds_to_save) - 1:
                        current_threshold_index += 1
                    else:
                        args.save_acc_threshold = False


        if best_acc == 1.0 and args.stop_at_100:
            print(f"Save model")
            pth_path = os.path.join(args.save_dir, f"{iteration}_100acc.pth")
            torch.save(model, pth_path)
            aag_path = None
            try:
                aag_path = os.path.join(args.save_dir, f"{iteration}_100acc.aag")
                model.save_aiger_ascii(aag_path, comment=f"NASCO 100% acc iter={iteration}")
                print(f"Save AIG: {aag_path}")
                if getattr(args, 'optimize_aig', False):
                    runtime_stats['optimize_aig_sec'] += _run_aig_optimizer(aag_path, args.save_dir)
            except Exception as e:
                print(f"Save AIG failed: {e}")

            # RNN/Transformer：综合成 NASCO 电路以得到门数与 .aag。
            if model_type in ('rnn', 'transformer') and getattr(args, 'synthesize_to_nasco', False):
                try:
                    from model_alt import export_truth_table
                    synth_t0 = walltime.perf_counter()
                    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    truth_export = os.path.join(os.path.abspath(args.save_dir), f"{args.truthtable_name}_from_nn.truth")
                    export_truth_table(model, args.input_bits, args.output_bits, truth_export, device=next(model.parameters()).device)
                    print(f"[Synthesize] Exported truth table -> {truth_export}")
                    synth_save = os.path.join(os.path.abspath(args.save_dir), "synthesized_nasco")
                    os.makedirs(synth_save, exist_ok=True)
                    cmd = [
                        sys.executable, os.path.join(os.path.dirname(__file__), "main.py"),
                        "--truthtable_file", args.truthtable_file,
                        "--dataset_dir", os.path.abspath(truth_export),
                        "--save_dir_override", synth_save,
                        "--num_iterations", "50000", "--eval_freq", "100",
                        "--log_tb", "False", "--batch_size", "10", "--save_acc_threshold", "True",
                        "--descent_tau", "True", "--stop_at_100", "True", "--save_model", "True",
                    ]
                    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=getattr(args, 'synthesize_timeout', 7200))
                    out = (r.stdout or "") + (r.stderr or "")
                    # 解析最后一次 total gates = X
                    gate_match = list(re.finditer(r"total gates =\s*([\d.]+)", out))
                    if gate_match:
                        gates = gate_match[-1].group(1)
                        print(f"[Synthesize] NASCO circuit gates = {gates}  (see {synth_save})")
                    if r.returncode != 0:
                        print(f"[Synthesize] NASCO training exit code {r.returncode}")
                    runtime_stats['synthesize_nasco_sec'] += walltime.perf_counter() - synth_t0
                except Exception as e:
                    print(f"[Synthesize] failed: {e}")

            if getattr(args, 'continue_from_opt_aag', False) and aag_path and getattr(args, 'optimize_aig', False):
                opt_aag_path = os.path.splitext(aag_path)[0] + "_opt.aag"
                if os.path.isfile(opt_aag_path):
                    try:
                        from aag_to_nasco import nasco_from_aag
                        reinit_t0 = walltime.perf_counter()
                        dev = next(model.parameters()).device
                        model = nasco_from_aag(
                            opt_aag_path,
                            args.input_bits,
                            args.output_bits,
                            args.down_k,
                            args.down_l,
                            args.up_k,
                            args.up_l,
                            device=dev,
                        )
                        model = model.to(dev)
                        optim = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
                        extra = getattr(args, 'opt_aag_continue_iters', 2000)
                        args.num_iterations = iteration + extra
                        runtime_stats['continue_reinit_sec'] += walltime.perf_counter() - reinit_t0
                        print(f"[Continue] Re-initialized from optimized AAG: {opt_aag_path}")
                        print(f"[Continue] Training {extra} more iters (until {args.num_iterations})")
                    except Exception as e:
                        print(f"[Continue] Re-init from AAG failed: {e}, finishing.")
                        _flush_runtime_summary(args, runtime_stats)
                        print('Finished Training')
                        exit()
                else:
                    _flush_runtime_summary(args, runtime_stats)
                    print('Finished Training')
                    exit()
            else:
                _flush_runtime_summary(args, runtime_stats)
                print('Finished Training')
                exit()

        epoch+=1

    _flush_runtime_summary(args, runtime_stats)
    print('Finished Training')

    ####################################################################################################################
