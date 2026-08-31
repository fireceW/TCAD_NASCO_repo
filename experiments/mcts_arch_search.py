"""
MCTS 架构搜索：对电路每层宽度 (width_up, width_down) 与层数 (depth_up, depth_down) 进行搜索，
以收敛到更优的电路设计（在保证精度的前提下兼顾门数/深度）。
"""

import math
import random
import numpy as np
import torch

# 搜索空间边界（可根据 input_bits 再收紧）
WIDTH_UP_BOUNDS = (2, 14)    # width_up:  up_k
WIDTH_DOWN_BOUNDS = (3, 14)  # width_down: down_k
DEPTH_UP_BOUNDS = (2, 10)    # depth_up:  up_l
DEPTH_DOWN_BOUNDS = (2, 8)   # depth_down: down_l


def arch_to_tuple(up_k, down_k, up_l, down_l):
    return (int(up_k), int(down_k), int(up_l), int(down_l))


def _resolve_reward_mode(args, reference_metrics):
    reward_mode = getattr(args, 'mcts_reward_mode', 'auto')
    if reward_mode != 'auto':
        return reward_mode
    if reference_metrics is None:
        return 'unsolved'
    if reference_metrics.get('solved', False):
        return 'solved'
    near_threshold = getattr(args, 'mcts_near_correct_threshold', 0.98)
    if reference_metrics.get('row_acc', 0.0) >= near_threshold:
        return 'near_correct'
    return 'unsolved'


def _compute_accuracy_floor(args, reference_metrics):
    floor_override = getattr(args, 'mcts_accuracy_floor', None)
    if floor_override is not None:
        return float(floor_override)
    floor_abs = getattr(args, 'mcts_accuracy_floor_abs', 0.95)
    floor_margin = getattr(args, 'mcts_accuracy_floor_margin', 0.01)
    ref_row_acc = 0.0 if reference_metrics is None else float(reference_metrics.get('row_acc', 0.0))
    return max(float(floor_abs), ref_row_acc - float(floor_margin))


def _score_candidate(args, best_row_acc, best_element_acc, best_gate_count, best_depth, solved, iter_to_100, gates_at_100, depth_at_100, reference_metrics):
    gate_penalty = getattr(args, 'mcts_gate_penalty', 1e-4)
    depth_penalty = getattr(args, 'mcts_depth_penalty', 5e-4)
    iter_penalty = getattr(args, 'mcts_iter_penalty', 1e-5)
    unsolved_element_weight = getattr(args, 'mcts_unsolved_element_weight', 0.05)
    near_row_weight = getattr(args, 'mcts_near_correct_row_weight', 4.0)
    solved_bonus = getattr(args, 'mcts_solved_bonus', 2.0)
    near_bonus = getattr(args, 'mcts_near_correct_bonus', 1.0)
    floor_violation_penalty = getattr(args, 'mcts_floor_violation_penalty', 8.0)

    reward_mode = _resolve_reward_mode(args, reference_metrics)
    accuracy_floor = _compute_accuracy_floor(args, reference_metrics)

    if solved:
        reward = (
            solved_bonus
            - gate_penalty * float(gates_at_100)
            - depth_penalty * float(depth_at_100)
            - iter_penalty * float(iter_to_100)
        )
        return reward, reward_mode, accuracy_floor

    if reward_mode == 'solved':
        reward = (
            -1.0
            - floor_violation_penalty * (1.0 - best_row_acc)
            + unsolved_element_weight * best_element_acc
            - gate_penalty * float(best_gate_count)
            - depth_penalty * float(best_depth)
        )
        return reward, reward_mode, accuracy_floor

    if reward_mode == 'near_correct':
        if best_row_acc < accuracy_floor:
            reward = (
                -floor_violation_penalty * float(accuracy_floor - best_row_acc)
                + 0.1 * best_row_acc
                + unsolved_element_weight * best_element_acc
                - gate_penalty * float(best_gate_count)
                - depth_penalty * float(best_depth)
            )
        else:
            reward = (
                near_bonus
                + near_row_weight * float(best_row_acc - accuracy_floor)
                + unsolved_element_weight * best_element_acc
                - gate_penalty * float(best_gate_count)
                - depth_penalty * float(best_depth)
            )
        return reward, reward_mode, accuracy_floor

    reward = (
        best_row_acc
        + unsolved_element_weight * best_element_acc
        - gate_penalty * float(best_gate_count)
        - depth_penalty * float(best_depth)
    )
    return reward, reward_mode, accuracy_floor


def get_valid_actions(arch, input_bits=None, output_bits=None):
    """从当前架构得到所有合法动作 (dim, delta): dim=0,1,2,3 对应 up_k, down_k, up_l, down_l; delta=+1/-1."""
    up_k, down_k, up_l, down_l = arch
    actions = []
    if up_k < WIDTH_UP_BOUNDS[1]:
        actions.append((0, 1))
    if up_k > WIDTH_UP_BOUNDS[0]:
        actions.append((0, -1))
    if down_k < WIDTH_DOWN_BOUNDS[1]:
        actions.append((1, 1))
    if down_k > WIDTH_DOWN_BOUNDS[0]:
        actions.append((1, -1))
    if up_l < DEPTH_UP_BOUNDS[1]:
        actions.append((2, 1))
    if up_l > DEPTH_UP_BOUNDS[0]:
        actions.append((2, -1))
    if down_l < DEPTH_DOWN_BOUNDS[1]:
        actions.append((3, 1))
    if down_l > DEPTH_DOWN_BOUNDS[0]:
        actions.append((3, -1))
    return actions


def apply_action(arch, action):
    """action = (dim, delta). 返回新架构元组."""
    up_k, down_k, up_l, down_l = arch
    dim, delta = action
    if dim == 0:
        up_k = np.clip(up_k + delta, WIDTH_UP_BOUNDS[0], WIDTH_UP_BOUNDS[1])
    elif dim == 1:
        down_k = np.clip(down_k + delta, WIDTH_DOWN_BOUNDS[0], WIDTH_DOWN_BOUNDS[1])
    elif dim == 2:
        up_l = np.clip(up_l + delta, DEPTH_UP_BOUNDS[0], DEPTH_UP_BOUNDS[1])
    else:
        down_l = np.clip(down_l + delta, DEPTH_DOWN_BOUNDS[0], DEPTH_DOWN_BOUNDS[1])
    return arch_to_tuple(up_k, down_k, up_l, down_l)


def rollout_reward(
    arch,
    args,
    train_loader,
    test_loader,
    n_rollout_iters=8000,
    eval_freq=50,
    gate_penalty=1e-4,
    seed=None,
    early_stop_acc=1.0,
    min_rollout_before_stop=400,
    reference_metrics=None,
):
    """
    对给定架构做短时训练并评估，返回用于 MCTS 的 reward。

    目标分两种情况：
    1. 未达到 row_acc=1.0 时，优先优化 row accuracy，并用 element accuracy / gate / depth 作为次级信号。
    2. 达到 row_acc=1.0 时，切换为 solved-case 奖励，优先比较 gates / depth / iter_to_100。

    这样可以让 solved case 的搜索真正朝着 PPA 优化，而不是继续被 accuracy 主导。
    """
    from model import NASCODifferentiableCircuit
    up_k, down_k, up_l, down_l = arch
    print(f"[MCTS rollout] 网络初始化: width_up={up_k} width_down={down_k} depth_up={up_l} depth_down={down_l}")
    if seed is not None:
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

    args_rollout = argparse_copy(args)
    args_rollout.up_k = up_k
    args_rollout.down_k = down_k
    args_rollout.up_l = up_l
    args_rollout.down_l = down_l
    args_rollout.log_tb = False
    args_rollout.save_model = False
    args_rollout.save_acc_threshold = False

    model = NASCODifferentiableCircuit(
        in_dim=args_rollout.input_bits,
        out_dim=args_rollout.output_bits,
        up_k=up_k,
        up_l=up_l,
        down_k=down_k,
        down_l=down_l,
        tau=1.0,
        descent_layer=args_rollout.regularized_skip_connection,
        descent_layer_in=args_rollout.regularized_skip_connection,
    ).to("cuda")

    loss_fn = torch.nn.MSELoss(reduce=False)
    optim = torch.optim.Adam(model.parameters(), lr=args_rollout.learning_rate)

    best_element_acc = 0.0
    best_row_acc = 0.0
    best_gate_count = 1e10
    best_depth = 1e10
    solved = False
    iter_to_100 = None
    gates_at_100 = None
    depth_at_100 = None

    iteration = 0
    n_batches = len(train_loader)
    eval_every = max(1, eval_freq // n_batches) if n_batches else 1
    epoch = 0

    while iteration < n_rollout_iters:
        torch.cuda.empty_cache()
        model.train()
        for _, (x_bs, y_bs) in enumerate(train_loader):
            if iteration >= n_rollout_iters:
                break
            x_bs = x_bs.to("cuda").to(torch.float32)
            y_bs = y_bs.to("cuda").to(torch.float32)
            x = model(x_bs)
            loss_acc_each_node = loss_fn(x, y_bs.float())
            loss_acc = loss_acc_each_node.sum()
            optim.zero_grad()
            loss_acc.backward()
            for p in model.parameters():
                if p.requires_grad:
                    p.grad.data.clamp_(-1, 1)
            optim.step()
            iteration += 1

        epoch += 1
        if epoch % eval_every == 0 and iteration <= n_rollout_iters:
            torch.cuda.empty_cache()
            model.eval()
            with torch.no_grad():
                wrong_elements = 0
                total_elements = 0
                correct_rows = 0
                total_rows = 0
                for _, (x_bs, y_bs) in enumerate(test_loader):
                    x_bs = x_bs.to("cuda").to(torch.float32)
                    y_bs = y_bs.to("cuda").to(torch.float32)
                    x_out = model(x_bs)
                    x_out = (x_out > 0.5).float()
                    diff = (x_out != y_bs)
                    wrong_elements += diff.sum().item()
                    total_elements += y_bs.numel()
                    row_errors = diff.sum(dim=1)
                    correct_rows += (row_errors == 0).sum().item()
                    total_rows += x_bs.shape[0]
                element_acc = 1.0 - wrong_elements / total_elements if total_elements else 0.0
                row_acc = correct_rows / total_rows if total_rows else 0.0

            try:
                node, lev, gates, invs = model.count_connected_node()
                gate_count = gates[args_rollout.input_bits : -args_rollout.output_bits].sum().item()
                depth_val = float(max(lev)) if hasattr(lev, '__len__') else float(lev)
            except Exception:
                gate_count = 1e6
                depth_val = 1e6

            if row_acc > best_row_acc or (row_acc == best_row_acc and element_acc > best_element_acc):
                best_row_acc = row_acc
                best_element_acc = element_acc
                best_gate_count = gate_count
                best_depth = depth_val

            if row_acc >= early_stop_acc and iteration >= min_rollout_before_stop:
                solved = True
                if iter_to_100 is None:
                    iter_to_100 = iteration
                    gates_at_100 = gate_count
                    depth_at_100 = depth_val
                break

    reward, reward_mode, accuracy_floor = _score_candidate(
        args_rollout,
        best_row_acc=best_row_acc,
        best_element_acc=best_element_acc,
        best_gate_count=best_gate_count,
        best_depth=best_depth,
        solved=solved,
        iter_to_100=iter_to_100 if iter_to_100 is not None else n_rollout_iters,
        gates_at_100=gates_at_100 if gates_at_100 is not None else best_gate_count,
        depth_at_100=depth_at_100 if depth_at_100 is not None else best_depth,
        reference_metrics=reference_metrics,
    )

    report = {
        'row_acc': 1.0 if solved else best_row_acc,
        'element_acc': best_element_acc,
        'gates': float(gates_at_100 if solved else best_gate_count),
        'depth': float(depth_at_100 if solved else best_depth),
        'solved': solved,
        'iter_to_100': iter_to_100,
        'reward_mode': reward_mode,
        'accuracy_floor': accuracy_floor,
    }
    return reward, report


def argparse_copy(args):
    """简单拷贝 argparse 的 namespace，便于 rollout 里修改不影响外部."""
    import argparse
    n = argparse.Namespace()
    for k, v in vars(args).items():
        setattr(n, k, v)
    return n


class MCTSNode:
    def __init__(self, arch, parent=None, action_from_parent=None):
        self.arch = arch
        self.parent = parent
        self.action_from_parent = action_from_parent
        self.children = {}   # action -> MCTSNode
        self.N = 0
        self.Q = 0.0
        self.untried_actions = None  # 未扩展的动作列表，扩展后置空

    def is_fully_expanded(self):
        if self.untried_actions is None:
            self.untried_actions = get_valid_actions(
                self.arch, None, None
            )  # 不传 input_bits 时 get_valid_actions 不依赖它们
        return len(self.untried_actions) == 0

    def best_child(self, c=1.414):
        """UCB1: Q/N + c * sqrt(ln(parent.N) / N)."""
        best = None
        best_ucb = -1e18
        for action, child in self.children.items():
            if child.N == 0:
                ucb = 1e18
            else:
                ucb = child.Q / child.N + c * math.sqrt(math.log(self.N + 1) / (child.N + 1e-8))
            if ucb > best_ucb:
                best_ucb = ucb
                best = child
        return best

    def expand_one(self, input_bits, output_bits):
        if self.untried_actions is None:
            self.untried_actions = get_valid_actions(self.arch, input_bits, output_bits)
        if not self.untried_actions:
            return None
        action = self.untried_actions.pop()
        new_arch = apply_action(self.arch, action)
        child = MCTSNode(new_arch, parent=self, action_from_parent=action)
        self.children[action] = child
        return child


class MCTSArchSearch:
    def __init__(
        self,
        initial_arch,
        args,
        train_loader,
        test_loader,
        n_simulations=30,
        n_rollout_iters=8000,
        eval_freq=50,
        gate_penalty=1e-4,
        exploration_c=1.414,
        input_bits=None,
        output_bits=None,
    ):
        self.args = args
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.n_simulations = n_simulations
        self.n_rollout_iters = n_rollout_iters
        self.eval_freq = eval_freq
        self.gate_penalty = gate_penalty
        self.exploration_c = exploration_c
        self.input_bits = input_bits or args.input_bits
        self.output_bits = output_bits or args.output_bits
        self.root = MCTSNode(initial_arch)
        self.reference_metrics = None

    def _evaluate_reference_arch(self, verbose=True):
        reward, report = rollout_reward(
            self.root.arch,
            self.args,
            self.train_loader,
            self.test_loader,
            n_rollout_iters=self.n_rollout_iters,
            eval_freq=self.eval_freq,
            gate_penalty=self.gate_penalty,
            seed=self.args.seed,
            reference_metrics=None,
        )
        report = dict(report)
        report['reward'] = reward
        if verbose:
            wu, wd, du, dd = self.root.arch
            print(
                f"[MCTS ref] width_up={wu} width_down={wd} depth_up={du} depth_down={dd} "
                f"-> mode={_resolve_reward_mode(self.args, report)} floor={_compute_accuracy_floor(self.args, report):.4f} "
                f"row_acc={report['row_acc']:.4f} gates={report['gates']:.1f} reward={reward:.4f}"
            )
        return report

    def run(self, verbose=True):
        if self.reference_metrics is None:
            self.reference_metrics = self._evaluate_reference_arch(verbose=verbose)
        for sim in range(self.n_simulations):
            node = self._select()
            if node.is_fully_expanded() and node.children:
                node = node.best_child(self.exploration_c)
            child = node.expand_one(self.input_bits, self.output_bits)
            if child is not None:
                node = child
            reward, report = rollout_reward(
                node.arch,
                self.args,
                self.train_loader,
                self.test_loader,
                n_rollout_iters=self.n_rollout_iters,
                eval_freq=self.eval_freq,
                gate_penalty=self.gate_penalty,
                seed=self.args.seed + sim,
                reference_metrics=self.reference_metrics,
            )
            self._backpropagate(node, reward)
            if verbose:
                wu, wd, du, dd = node.arch
                print(
                    f"[MCTS sim {sim+1}/{self.n_simulations}] width_up={wu} width_down={wd} "
                    f"depth_up={du} depth_down={dd} -> mode={report['reward_mode']} "
                    f"floor={report['accuracy_floor']:.4f} reward={reward:.4f} "
                    f"row_acc={report['row_acc']:.4f} gates={report['gates']:.1f}"
                )

        best_node = self._best_node_in_tree()
        return best_node.arch

    def _best_node_in_tree(self):
        """返回整棵树中 Q/N 最大的已访问节点（N>0），而非仅根的直接子节点。"""
        best = self.root
        best_mean = -1e18

        def visit(n):
            nonlocal best, best_mean
            if n.N > 0:
                mean = n.Q / n.N
                if mean > best_mean:
                    best_mean = mean
                    best = n
            for ch in n.children.values():
                visit(ch)

        visit(self.root)
        return best

    def _select(self):
        node = self.root
        while node.is_fully_expanded() and node.children:
            node = node.best_child(self.exploration_c)
        return node

    def _backpropagate(self, node, reward):
        while node is not None:
            node.N += 1
            node.Q += reward
            node = node.parent


def suggest_initial_arch(input_bits, output_bits):
    """根据 input_bits 给出一个合理初始架构."""
    if input_bits <= 4:
        return arch_to_tuple(4, 6, 5, 4)
    elif input_bits <= 6:
        return arch_to_tuple(6, 8, 6, 4)
    elif input_bits <= 8:
        return arch_to_tuple(8, 10, 8, 5)
    else:
        return arch_to_tuple(10, 12, 8, 6)
