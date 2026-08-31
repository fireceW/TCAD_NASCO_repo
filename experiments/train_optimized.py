#!/usr/bin/env python3
"""
NASCO 优化版训练脚本
主要优化点：
1. 移除 torch.abs() - 直接使用 softmax（已在模型中处理）
2. 使用 Straight-Through Estimator (hard=True)
3. Focal Loss 支持
4. 余弦退火 tau 策略
5. 分层梯度裁剪
6. 早停机制
"""
import argparse
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import NASCODifferentiableCircuit
from truth_table_datasets import TruthTableDataset


def focal_bce_loss(pred, target, gamma=2.0, alpha=None):
    """标准 Focal Loss: (1-pt)^gamma * BCE"""
    pred = pred.clamp(1e-7, 1 - 1e-7)
    bce = F.binary_cross_entropy(pred, target, reduction='none')
    pt = torch.where(target == 1, pred, 1 - pred)
    focal_weight = (1 - pt) ** gamma
    if alpha is not None:
        alpha_t = torch.where(target == 1, alpha, 1 - alpha)
        focal_weight = alpha_t * focal_weight
    return focal_weight * bce


def compute_tau_cosine(epoch, total_epochs, tau_start, tau_end, warmup_ratio=0.1):
    """余弦退火 tau 策略"""
    warmup_epochs = int(total_epochs * warmup_ratio)
    if epoch < warmup_epochs:
        return tau_start
    progress = min(1.0, (epoch - warmup_epochs) / (total_epochs * 0.7))
    tau = tau_end + 0.5 * (tau_start - tau_end) * (1 + math.cos(math.pi * progress))
    return max(tau_end, tau)


def clip_grad_by_layer(model, max_norm_layers=1.0, max_norm_which=0.5):
    """分层梯度裁剪"""
    layer_params = [p for n, p in model.named_parameters() if 'layers.' in n and 'which' not in n]
    which_params = [p for n, p in model.named_parameters() if 'which_layers' in n]

    if layer_params:
        torch.nn.utils.clip_grad_norm_(layer_params, max_norm=max_norm_layers)
    if which_params:
        torch.nn.utils.clip_grad_norm_(which_params, max_norm=max_norm_which)


class EarlyStopping:
    def __init__(self, patience=50, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None

    def __call__(self, score):
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def train_epoch(model, loader, optimizer, args, tau, use_focal=False, focal_gamma=2.0):
    model.train()
    total_loss = 0
    batch_count = 0

    for x_bs, y_bs in loader:
        x_bs = x_bs.to('cuda').float()
        y_bs = y_bs.to('cuda').float()

        out = model(x_bs)

        # 损失计算
        if use_focal:
            loss_per_elem = focal_bce_loss(out, y_bs, gamma=focal_gamma)
        else:
            out_clamp = out.clamp(1e-7, 1 - 1e-7)
            loss_per_elem = F.binary_cross_entropy(out_clamp, y_bs, reduction='none')

        loss = loss_per_elem.mean()

        # 行级损失
        if args.row_loss_weight > 0:
            row_worst = loss_per_elem.max(dim=1)[0].mean()
            loss = loss + args.row_loss_weight * row_worst

        # 难样本加权
        if args.hard_example_weight and tau < 0.5:
            with torch.no_grad():
                pred = (out > 0.5).float()
                row_errors = (pred != y_bs).any(dim=1).float()
            if row_errors.sum() > 0:
                hard_loss = (loss_per_elem.mean(dim=1) * row_errors).sum() / (row_errors.sum() + 1e-8)
                loss = loss + 0.5 * hard_loss

        optimizer.zero_grad()
        loss.backward()

        # 分层梯度裁剪
        if args.layered_grad_clip:
            clip_grad_by_layer(model, max_norm_layers=args.grad_clip_norm, max_norm_which=args.grad_clip_norm * 0.5)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip_norm)

        optimizer.step()

        total_loss += loss.item()
        batch_count += 1

    return total_loss / max(1, batch_count)


def evaluate(model, loader, mode='eval'):
    model.train(mode=(mode == 'train'))

    with torch.no_grad():
        correct_elements = 0
        total_elements = 0
        correct_rows = 0
        total_rows = 0

        for x_bs, y_bs in loader:
            x_bs = x_bs.to('cuda').float()
            y_bs = y_bs.to('cuda').float()

            out = model(x_bs)
            pred = (out > 0.5).float()

            correct_elements += (pred == y_bs).sum().item()
            total_elements += y_bs.numel()

            row_correct = (pred == y_bs).all(dim=1)
            correct_rows += row_correct.sum().item()
            total_rows += x_bs.size(0)

        elem_acc = correct_elements / total_elements
        row_acc = correct_rows / total_rows

    return elem_acc, row_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--truthtable_file", type=str, required=True)
    parser.add_argument("--num_iterations", type=int, default=50000)
    parser.add_argument("--eval_freq", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=0.02)
    parser.add_argument("--min_lr", type=float, default=1e-5)

    # 网络结构
    parser.add_argument("--up_k", type=int, default=10)
    parser.add_argument("--up_l", type=int, default=30)
    parser.add_argument("--down_k", type=int, default=60)
    parser.add_argument("--down_l", type=int, default=10)

    # tau 相关
    parser.add_argument("--tau_start", type=float, default=1.0)
    parser.add_argument("--tau_end", type=float, default=0.1)
    parser.add_argument("--tau_schedule", type=str, default="cosine", choices=["linear", "cosine"])

    # 损失函数
    parser.add_argument("--use_focal", action="store_true", help="使用 Focal Loss")
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--row_loss_weight", type=float, default=0.3)
    parser.add_argument("--hard_example_weight", action="store_true", help="对难样本加权")

    # 梯度裁剪
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--layered_grad_clip", action="store_true", help="分层梯度裁剪")

    # 其他
    parser.add_argument("--descent_tau", action="store_true")
    parser.add_argument("--stop_at_100", action="store_true")
    parser.add_argument("--early_stop_patience", type=int, default=100, help="早停 patience，0 表示不用")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # 加载数据
    root = os.path.dirname(os.path.abspath(__file__))
    tt_path = os.path.join(root, "..", "truthtable", args.truthtable_file)
    if not tt_path.endswith(".truth"):
        tt_path += ".truth"

    # 读取真值表获取维度 (与 main.py 一致)
    with open(tt_path, 'r') as f:
        lines = f.readlines()
        first_line = lines[0].strip()
        m = len(first_line)  # 每行字符数 = 2^in_dim
        n = len(lines)       # 行数 = out_dim
        out_dim = n
        in_dim = int(math.log2(m))

    dataset = TruthTableDataset(input_nums=in_dim, truth_table_file=tt_path, truth_flip=True)
    print(f"Truth table: {tt_path} -> in={in_dim}, out={out_dim}, samples={len(dataset)}")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    eval_loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)

    # 创建模型
    model = NASCODifferentiableCircuit(
        in_dim=in_dim,
        out_dim=out_dim,
        up_k=args.up_k,
        up_l=args.up_l,
        down_k=args.down_k,
        down_l=args.down_l,
        device='cuda',
        tau=args.tau_start,
        descent_layer=args.descent_tau,
        descent_layer_in=args.descent_tau
    ).cuda()

    # 优化器 - 使用 Adam
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)

    # 学习率调度器 - 余弦退火
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.num_iterations, eta_min=args.min_lr
    )

    # 早停
    early_stopper = EarlyStopping(patience=args.early_stop_patience) if args.early_stop_patience > 0 else None

    best_row_acc = 0.0
    best_elem_acc = 0.0
    t_start = time.perf_counter()

    print(f"\n=== NASCO 优化版训练 ===")
    print(f"tau_schedule={args.tau_schedule}, use_focal={args.use_focal}, layered_grad_clip={args.layered_grad_clip}")
    print(f"row_loss_weight={args.row_loss_weight}, hard_example_weight={args.hard_example_weight}")
    print()

    for iteration in range(1, args.num_iterations + 1):
        # 计算 tau
        if args.tau_schedule == "cosine":
            tau = compute_tau_cosine(iteration, args.num_iterations, args.tau_start, args.tau_end)
        else:
            progress = min(1.0, iteration / (args.num_iterations * 0.7))
            tau = args.tau_start + (args.tau_end - args.tau_start) * progress
            tau = max(args.tau_end, tau)

        model.tau = tau

        # 训练
        use_focal = args.use_focal and iteration > args.num_iterations * 0.3  # 后 70% 使用 focal
        loss = train_epoch(model, loader, optimizer, args, tau, use_focal=use_focal, focal_gamma=args.focal_gamma)

        scheduler.step()

        # 评估
        if iteration % args.eval_freq == 0 or iteration == 1:
            elem_acc, row_acc = evaluate(model, eval_loader, mode='eval')

            elapsed = time.perf_counter() - t_start
            lr_now = optimizer.param_groups[0]['lr']

            # 统计门数
            try:
                n_gates, n_level, _, _ = model.count_connected_node()
            except:
                n_gates, n_level = 0, 0

            improved = ""
            if row_acc > best_row_acc:
                best_row_acc = row_acc
                best_elem_acc = elem_acc
                improved = " *"
                if args.save_dir:
                    os.makedirs(args.save_dir, exist_ok=True)
                    torch.save(model.state_dict(), os.path.join(args.save_dir, "best_model.pt"))

            print(f"iter {iteration:5d}  loss={loss:.4f}  elem_acc={elem_acc:.4f}  row_acc={row_acc:.4f}  "
                  f"tau={tau:.3f}  lr={lr_now:.2e}  gates={n_gates}  lev={n_level}  time={elapsed:.1f}s{improved}")

            # 早停检查
            if early_stopper and early_stopper(row_acc):
                print(f"\n早停触发 (patience={args.early_stop_patience})")
                break

            # 100% 停止
            if args.stop_at_100 and row_acc >= 1.0:
                print(f"\n达到 100% row_accuracy，停止训练")
                break

    print(f"\n=== 训练完成 ===")
    print(f"最佳 row_acc={best_row_acc:.4f}, elem_acc={best_elem_acc:.4f}")
    print(f"总时间: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
