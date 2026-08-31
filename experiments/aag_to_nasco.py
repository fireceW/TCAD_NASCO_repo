"""
从 AIGER ASCII (.aag) 网表初始化 NASCO 参数，使神经电路实现该 AIG。
用于：逻辑门优化后的网表 -> 初始化为 NASCO -> 继续训练以追求更好性能。
"""
import os
import sys

def parse_aag(path):
    """
    解析 .aag 文件。
    返回: (I, O, and_list, output_lits)
      - I, O: 输入/输出数
      - and_list: [(lhs_var, r0_lit, r1_lit), ...]，AAG 变量编号（1..I 输入，I+1..I+A 为 AND 输出）
      - output_lits: [lit, ...] 每个输出的驱动 literal
    """
    with open(path, "r") as f:
        lines = [L.strip() for L in f if L.strip() and not L.strip().startswith("c")]
    head = lines[0].split()
    if head[0] != "aag":
        raise ValueError(f"Not an aag file: {path}")
    M, I, L, O, A = int(head[1]), int(head[2]), int(head[3]), int(head[4]), int(head[5])
    if L != 0:
        raise ValueError("Only combinational AAG (L=0) is supported")
    idx = 1
    idx += I + L  # skip inputs and latches
    output_lits = [int(lines[idx + i]) for i in range(O)]
    idx += O
    and_list = []
    for i in range(A):
        parts = lines[idx + i].split()
        lhs = int(parts[0])  # even literal -> var = lhs // 2
        r0, r1 = int(parts[1]), int(parts[2])
        lhs_var = lhs // 2
        and_list.append((lhs_var, r0, r1))
    return I, O, and_list, output_lits


def topological_order_and_list(I, O, and_list):
    """
    对 and_list 做拓扑排序，使每个 AND 的输入对应的变量在其之前。
    AAG 变量: 1..I 输入, I+1..I+A 为 AND 输出（and_list 中 lhs_var 即此）。
    返回: 排序后的 [(lhs_var, r0_lit, r1_lit), ...]，以及 var -> 排序后 AND 下标 (0..A-1)
    """
    A = len(and_list)
    var_to_and_idx = {}  # lhs_var -> index in and_list
    for i, (lhs_var, _, _) in enumerate(and_list):
        var_to_and_idx[lhs_var] = i
    order = []
    seen_idx = set()

    def visit(var):
        if var <= I:
            return
        if var not in var_to_and_idx:
            return
        idx = var_to_and_idx[var]
        if idx in seen_idx:
            return
        seen_idx.add(idx)
        _, r0, r1 = and_list[idx]
        r0_var, r1_var = r0 // 2, r1 // 2
        visit(r0_var)
        visit(r1_var)
        order.append(idx)

    for i in range(A):
        visit(and_list[i][0])
    ordered = [and_list[i] for i in order]
    # var -> new index in ordered (0..A-1)
    var_to_order = {}
    for i, (lhs_var, _, _) in enumerate(ordered):
        var_to_order[lhs_var] = i
    return ordered, var_to_order


def _assign_and_gates_to_nodes(ordered_ands, I, groups, in_dim):
    """
    按拓扑序将每个 AND 分配到 NASCO 的某一层，使得该层能引用其两个输入。
    返回: list of (gate_node_id, layer_idx, node_in_layer) 与 and_var -> gate_node_id 的映射。
    """
    def var_to_group(var):
        if var <= I:
            return 0
        return None  # 稍后由 and_var_to_gate 得到

    and_var_to_gate = {}  # AAG var (I+1..) -> NASCO node id，按拓扑序填
    assignment = []  # (gate, layer_idx, node_in_layer)
    # 每层已用节点数
    n_groups = len(groups) - 1
    used_in_layer = [0] * (n_groups - 1)

    def group_for_node(node_id):
        for g in range(len(groups) - 1):
            if groups[g] <= node_id < groups[g + 1]:
                return g
        return n_groups - 1

    for lhs_var, r0_lit, r1_lit in ordered_ands:
        r0_var, r1_var = r0_lit // 2, r1_lit // 2
        c1 = 0 if r0_var == 0 else (r0_var - 1 if r0_var <= I else and_var_to_gate[r0_var])
        c2 = 0 if r1_var == 0 else (r1_var - 1 if r1_var <= I else and_var_to_gate[r1_var])
        g1 = group_for_node(c1)
        g2 = group_for_node(c2)
        need_layer = max(g1, g2) + 1
        if need_layer >= n_groups:
            need_layer = n_groups - 1
        layer_idx = need_layer - 1
        layer_size = groups[layer_idx + 2] - groups[layer_idx + 1]
        while used_in_layer[layer_idx] >= layer_size and layer_idx + 1 < n_groups - 1:
            layer_idx += 1
            layer_size = groups[layer_idx + 2] - groups[layer_idx + 1]
        node_in_layer = used_in_layer[layer_idx]
        gate = groups[layer_idx + 1] + node_in_layer
        used_in_layer[layer_idx] += 1
        and_var_to_gate[lhs_var] = gate
        assignment.append((gate, layer_idx, node_in_layer))
    return assignment, and_var_to_gate


def nasco_from_aag(aag_path, in_dim, out_dim, down_k, down_l, up_k, up_l, device="cuda"):
    """
    从 .aag 创建 NASCO 电路，并设置参数使 eval 时实现的 AIG 与该 AAG 一致。
    架构 (down_k, down_l, up_k, up_l) 必须满足: 内部节点数 >= AAG 的 AND 数 A。
    若 A 超过内部节点数则抛错；否则按依赖关系将 AND 分配到各层，其余节点保持零/随机。
    """
    import torch
    from model import NASCODifferentiableCircuit

    I, O, and_list, output_lits = parse_aag(aag_path)
    if I != in_dim or O != out_dim:
        raise ValueError(f"AAG has I={I} O={O}, requested in_dim={in_dim} out_dim={out_dim}")
    A = len(and_list)
    n_internal = down_k * down_l + up_k * up_l
    if A > n_internal:
        raise ValueError(f"AAG has A={A} ANDs but architecture has only {n_internal} internal nodes")

    ordered_ands, var_to_order = topological_order_and_list(I, O, and_list)
    model = NASCODifferentiableCircuit(
        in_dim=in_dim,
        out_dim=out_dim,
        up_k=up_k,
        up_l=up_l,
        down_k=down_k,
        down_l=down_l,
        device=device,
        tau=1.0,
        descent_layer=False,
        descent_layer_in=False,
    )
    groups = model.groups.cpu().tolist()
    n_groups = len(groups) - 1

    def group_for_node(node_id):
        for g in range(len(groups) - 1):
            if groups[g] <= node_id < groups[g + 1]:
                return g
        return n_groups - 1

    assignment, and_var_to_gate = _assign_and_gates_to_nodes(ordered_ands, I, groups, in_dim)

    def var_to_node(var):
        if var == 0:
            return 0
        if var <= I:
            return var - 1
        return and_var_to_gate[var]

    def lit_to_node_inv(lit):
        var = lit // 2
        inv = lit % 2
        return var_to_node(var), inv

    for layer_idx in range(len(model.layers)):
        model.layers[layer_idx].data.zero_()
        model.which_layers[layer_idx].data.zero_()

    for (gate, layer_idx, node_in_layer), (lhs_var, r0_lit, r1_lit) in zip(assignment, ordered_ands):
        c1, inv1 = lit_to_node_inv(r0_lit)
        c2, inv2 = lit_to_node_inv(r1_lit)
        g1 = group_for_node(c1)
        g2 = group_for_node(c2)
        if g1 <= layer_idx and g2 <= layer_idx:
            model.which_layers[layer_idx].data[0, node_in_layer, g1] = 10.0
            model.which_layers[layer_idx].data[1, node_in_layer, g2] = 10.0
        model.layers[layer_idx].data[0, node_in_layer, c1, inv1] = 10.0
        model.layers[layer_idx].data[1, node_in_layer, c2, inv2] = 10.0

    out_layer_idx = len(model.layers) - 1
    for o in range(out_dim):
        lit = output_lits[o]
        gate, inv = lit_to_node_inv(lit)
        g = group_for_node(gate)
        if g <= out_layer_idx:
            model.which_layers[out_layer_idx].data[0, o, g] = 10.0
        model.layers[out_layer_idx].data[0, o, gate, inv] = 10.0

    return model
