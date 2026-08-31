import torch

class NASCODifferentiableCircuit(torch.nn.Module):
    def __init__(self,
            in_dim: int,
            out_dim: int,
            up_k: int = 10,
            up_l: int = 30,
            down_k: int = 60,
            down_l: int = 10,
            device: str = 'cuda',
            tau: float = 1.,
            descent_layer : bool = False,
            descent_layer_in : bool = False):
        super().__init__()

        self.descent_layer = descent_layer
        self.descent_layer_in = descent_layer_in

        self.in_dim = in_dim
        self.out_dim = out_dim

        self.up_layer_node = up_k
        self.up_layer_num = up_l
        self.down_layer_node = down_k
        self.down_layer_num = down_l

        self.device = device
        self.tau = tau
        self.layer_attention = False

        self.layer_nodenum_list = [self.in_dim]+[self.down_layer_node for _ in range(self.down_layer_num)]+[self.up_layer_node for _ in range(self.up_layer_num)]

        # layers
        self.layer_flatten = torch.nn.Flatten()

        self.layer_list = self.layer_nodenum_list + [self.out_dim]
        self.layers = self.generate_layer(self.layer_list)

        # node num of layers
        self.layer_sum_list = self.layer_list.copy()
        for i in range(len(self.layer_list)):
            self.layer_sum_list[i] = sum(self.layer_list[:i+1])
        self.register_buffer('groups', torch.tensor([0]+self.layer_sum_list, dtype=torch.long))

    def generate_layer(self, layer_list):
        layers = torch.nn.ParameterList([])
        self.which_layers = torch.nn.ParameterList([])
        for num in range(len(layer_list)-1):
            layers.append(torch.nn.parameter.Parameter(torch.randn(2, layer_list[num+1], sum(layer_list[0:num+1]), 2, device=self.device)))
            self.which_layers.append(torch.nn.parameter.Parameter(torch.randn(2, layer_list[num+1], num+1, device=self.device)))
        return layers

    def forward(self, x):
        x = self.layer_flatten(x)
        x_in = x
        if self.training:
            for i in range(len(self.layers)):
                ab = self.layers[i]
                which_layer = self.which_layers[i] # 2 * out * sum(in) * 2

                input_layer = torch.abs(ab[:,:,:self.layer_list[0],:]).flatten(start_dim=-2,end_dim=-1)
                input_layer = torch.nn.functional.gumbel_softmax(input_layer, tau=self.tau, hard=False).view(2, -1, self.layer_list[0], 2) # 2 * out * sum(in) * 2

                down_body_layer = torch.abs(ab[:,:,self.layer_sum_list[0]:self.layer_sum_list[self.down_layer_num],:]) # 2*out*sum(down_layer)*2
                down_body_layer = down_body_layer.view(2, ab.size(1), -1, self.down_layer_node, 2)
                down_body_layer = torch.nn.functional.gumbel_softmax(down_body_layer.flatten(start_dim=-2,end_dim=-1), tau=self.tau, hard=False) #2*out*down_layer*(down_node*2)
                down_body_layer = down_body_layer.view(2, ab.size(1),-1,2) #2*out*(down_layer*down_node)

                up_body_layer = torch.abs(ab[:,:,self.layer_sum_list[self.down_layer_num]:,:])
                up_body_layer = up_body_layer.view(2, ab.size(1), -1, self.up_layer_node, 2) # 2 * out * sum(up) * 2
                up_body_layer = torch.nn.functional.gumbel_softmax(up_body_layer.flatten(start_dim=-2,end_dim=-1), tau=self.tau, hard=False)
                up_body_layer = up_body_layer.view(2, ab.size(1),-1,2)

                ab = torch.cat([input_layer, down_body_layer, up_body_layer], dim = -2)

                a_unit = (x_in.unsqueeze(2) * ab[0,:,:,0].t().unsqueeze(0) + ab[0,:,:,1].t().unsqueeze(0) * (1-x_in.unsqueeze(2))).transpose(dim0=-1, dim1=-2)
                b_unit = (x_in.unsqueeze(2) * ab[1,:,:,0].t().unsqueeze(0) + (1-x_in.unsqueeze(2)) * ab[1,:,:,1].t().unsqueeze(0)).transpose(dim0=-1, dim1=-2)

                groups_ = self.layer_list[:i+1]

                if self.descent_layer > 0 and i > 4 :
                    # regularized_skip_connection weight
                    decent = torch.linspace(0.1, 1, which_layer.size(-1), device='cuda')
                    which_layer = torch.abs(which_layer) * decent
                elif self.descent_layer_in and 0 < i <= 4:
                    decent = torch.linspace(1, 0.1, which_layer.size(-1), device='cuda')
                    which_layer = torch.abs(which_layer) * decent

                which_layer = torch.nn.functional.gumbel_softmax(which_layer, tau=self.tau, hard=False)
                which_layer_ = torch.repeat_interleave(which_layer, torch.tensor(groups_ ,device = 'cuda'), -1) # 10*8

                a = (a_unit * which_layer_[0]).sum(dim = -1)
                b = (b_unit * which_layer_[1]).sum(dim = -1)

                # last layer output
                if i == len(self.layers)-1:
                    x_out = a
                    break

                x_out = 1 - a * b
                x_in = torch.cat([x_in,x_out],dim=-1)
        else:
            for i in range(len(self.layers)):
                ab = self.layers[i]
                which_layer = self.which_layers[i]

                if self.descent_layer > 0 and i > 4 :
                    decent = torch.linspace(0.1, 1, which_layer.size(-1), device='cuda')
                    which_layer = torch.abs(which_layer) * decent
                elif self.descent_layer_in and 0 < i <= 4:
                    decent = torch.linspace(1, 0.1, which_layer.size(-1), device='cuda')
                    which_layer = torch.abs(which_layer) * decent

                which_layer_ = which_layer.argmax(-1)

                start_unit_a, end_unit_a = self.groups[which_layer_[0]], self.groups[which_layer_[0]+1]
                start_unit_b, end_unit_b = self.groups[which_layer_[1]], self.groups[which_layer_[1]+1]

                unit = torch.zeros(4,start_unit_a.size(0), dtype=torch.int64, device = 'cuda') # unit_a, inverter_a, unit_b, inverter_b

                for j, (ai, start_a, end_a, bi, start_b, end_b) in enumerate(zip(ab[0], start_unit_a, end_unit_a, ab[1], start_unit_b, end_unit_b)):

                    index_a = torch.abs(ai[start_a:end_a])

                    if hasattr(self, 'reuse_node') and self.reuse_node and which_layer_[0][j].item() <= self.down_layer_num:
                        index_a = index_a * (self.reuse_node_alpha + (1-self.reuse_node_alpha) * self.used_node[start_a:end_a]).unsqueeze(1).repeat(1,2)

                    index_a = index_a.flatten(start_dim=0).argmax()

                    unit[0][j] = index_a//2 + start_a
                    unit[1][j] = index_a % 2
                    # print(f"layer {i}, out {j}, gate {self.groups[i+1]+j}: child1 {unit[0][j]},inv {unit[1][j]}")

                    index_b = torch.abs(bi[start_b:end_b])
                    index_b = index_b.flatten(start_dim=0).argmax()

                    unit[2][j] = index_b//2 + start_b
                    unit[3][j] = index_b % 2
                    # print(f"layer {i}, out {j}, gate {self.groups[i+1]+j}: child2 {unit[2][j]},inv {unit[3][j]}")

                a = (1-unit[1]) * x_in[..., unit[0]] + unit[1] * (1-x_in[..., unit[0]])
                b = (1-unit[3]) * x_in[..., unit[2]] + unit[3] * (1-x_in[..., unit[2]])

                if i == len(self.layers)-1:
                    x_out = a
                    break

                x_out = 1 - a * b
                x_in = torch.cat([x_in,x_out],dim=-1)

        return x_out

    def find_first_node(self): # find the first node of each output, not used in main.py
        first_node = torch.zeros(self.out_dim, dtype=torch.int64, device = 'cuda')
        first_node_layer = torch.zeros(self.out_dim, dtype=torch.int64, device = 'cuda')
        for node_num in range(self.out_dim):
            which_layer_param = self.which_layers[-1][0][node_num]

            if self.descent_layer > 0 : # only suit for layer_num > 5
                decent = torch.linspace(0.1, 1,  which_layer_param.size(-1), device='cuda')
                which_layer_param = torch.abs(which_layer_param) * decent

            which_layer = which_layer_param.argmax(-1).item() # layer index
            first_node_layer[node_num]=which_layer
            start_unit, end_unit = self.groups[which_layer], self.groups[which_layer+1]
            gate_index = torch.abs(self.layers[-1][0][node_num][start_unit:end_unit])
            gate_index = gate_index.flatten(start_dim=0).argmax().item() # unit index

            gate = gate_index//2 + start_unit
            inv = gate_index % 2

            first_node[node_num] = gate

        return first_node, first_node_layer

    def count_connected_node(self):
        gates = torch.zeros(self.layer_sum_list[-1], device = 'cuda') # 0 for not visited, 1 for visited
        self.level = torch.zeros_like(gates, device = 'cuda') # record the level of each node
        self.invs = torch.zeros_like(gates).repeat(2,1).t() # record the number of inverters of each node
        max_level = 0
        for node_num in range(self.out_dim): # depth first search for each output
            which_layer_param = self.which_layers[-1][0][node_num] # choose the first layer of each output

            if self.descent_layer  > 0: # only suit for layer_num > 5
                decent = torch.linspace(0.1, 1, which_layer_param.size(-1), device='cuda')
                which_layer_param = torch.abs(which_layer_param) * decent

            which_layer = which_layer_param.argmax(-1).item() # layer index
            start_unit, end_unit = self.groups[which_layer], self.groups[which_layer+1]
            gate_index = torch.abs(self.layers[-1][0][node_num][start_unit:end_unit])

            gate_index = gate_index.flatten(start_dim=0).argmax().item()
            gate = gate_index//2 + start_unit
            inv = gate_index % 2
            # print(f"out {node_num}:{gate},inv {inv}")

            if inv == 1:
                self.invs[self.layer_sum_list[-1]-self.out_dim+node_num,0] = 1

            if gate >= self.layer_sum_list[0]:
                gates, level = self.count_connected_node_self(gate, gates) # depth first search
                max_level = max(max_level, level)

        # print('total gates = ', gates.sum().item(), 'lev = ', max_level)
        # print(f'total inverters = {self.invs.sum().item()}')

        return gates[self.in_dim:].sum().item(),max_level, gates, self.invs.sum().item()

    def count_connected_node_self(self, gate, gates): # depth first search
        if gates[gate] == 1:
            return gates, self.level[gate].item()

        layer, node = self.find_gate_position(gate)

        which_layer_a = self.which_layers[layer][0][node]
        if self.descent_layer > 0 and layer > 4 :
            decent = torch.linspace(0.1, 1, which_layer_a.size(-1), device='cuda')
            which_layer_a = torch.abs(which_layer_a) * decent
        elif self.descent_layer_in and 0 < layer <= 4:
            decent = torch.linspace(1, 0.1, which_layer_a.size(-1), device='cuda')
            which_layer_a = torch.abs(which_layer_a) * decent

        which_layer_a = which_layer_a.argmax(-1).item()
        start_unit_a, end_unit_a = self.groups[which_layer_a], self.groups[which_layer_a+1]

        a = torch.abs(self.layers[layer][0][node][start_unit_a:end_unit_a])
        a = a.flatten(start_dim=0)

        which_layer_b = self.which_layers[layer][1][node]
        if self.descent_layer > 0 and layer > 4 :
            decent = torch.linspace(0.1, 1, which_layer_b.size(-1), device='cuda')
            which_layer_b = torch.abs(which_layer_b) * decent
        elif self.descent_layer_in and 0 < layer <= 4:
            decent = torch.linspace(1, 0.1, which_layer_b.size(-1), device='cuda')
            which_layer_b = torch.abs(which_layer_b) * decent

        which_layer_b = which_layer_b.argmax(-1).item()
        start_unit_b, end_unit_b = self.groups[which_layer_b], self.groups[which_layer_b+1]

        b = torch.abs(self.layers[layer][1][node][start_unit_b:end_unit_b])
        b = b.flatten(start_dim=0)

        child1 = a.argmax().item()
        inv1 = child1 % 2
        if inv1 == 1:
            self.invs[gate,0] = 1
        child1 = torch.div(child1, 2, rounding_mode='floor') + start_unit_a
        child2 = b.argmax().item()
        inv2 = child2 % 2
        if inv2 == 1:
            self.invs[gate,1] = 1
        child2 = torch.div(child2, 2, rounding_mode='floor') + start_unit_b

        if child1 >= self.layer_sum_list[0]:
            flag1 = 1
            gates, level1 = self.count_connected_node_self(child1, gates)
        else:
            gates[child1]=1
            flag1 = 0
        if child2 >= self.layer_sum_list[0]:
            flag2 = 1
            gates, level2 = self.count_connected_node_self(child2, gates)
        else:
            gates[child2]=1
            flag2 = 0

        gates[gate]=1

        # calculate the level of each node
        if flag1 == 0 and flag2 ==0:
            level = 1
        elif flag1 == 1 and flag2 == 1:
            level = max(level1, level2)+1
        elif flag1 == 0 and flag2 == 1:
            level = level2+1
        elif flag1 == 1 and flag2 == 0:
            level = level1 + 1

        self.level[gate] = level

        return gates, level

    def find_gate_position(self, gate):
        assert gate >= self.layer_sum_list[0], 'gate has no input'
        for i in self.layer_sum_list:
            if gate+1 <= i:
                layer = self.layer_sum_list.index(i)-1
                node = gate - self.layer_sum_list[layer]
                break
        return layer, node

    def get_aig_graph(self):
        """
        从训练好的模型中提取 AIG 图结构（仅 eval 模式下的离散选择）。
        返回:
          and_edges: dict, gate_id -> (left_child_id, inv_left, right_child_id, inv_right)，仅内部节点
          output_info: list of (driver_node_id, inv) 每个输出的驱动节点与是否取反
        """
        self.eval()
        and_edges = {}
        output_info = []
        invs_out = torch.zeros(self.layer_sum_list[-1], 2, dtype=torch.long, device=self.device)

        def collect_gate(gate):
            gate = int(gate)
            if gate < self.layer_sum_list[0]:
                return
            if gate in and_edges:
                return
            layer, node = self.find_gate_position(gate)
            which_layer_a = self.which_layers[layer][0][node]
            if self.descent_layer > 0 and layer > 4:
                decent = torch.linspace(0.1, 1, which_layer_a.size(-1), device=self.device)
                which_layer_a = torch.abs(which_layer_a) * decent
            elif self.descent_layer_in and 0 < layer <= 4:
                decent = torch.linspace(1, 0.1, which_layer_a.size(-1), device=self.device)
                which_layer_a = torch.abs(which_layer_a) * decent
            which_layer_a = which_layer_a.argmax(-1).item()
            start_unit_a, end_unit_a = self.groups[which_layer_a].item(), self.groups[which_layer_a + 1].item()
            a = torch.abs(self.layers[layer][0][node][start_unit_a:end_unit_a]).flatten(start_dim=0)
            child1_flat = a.argmax().item()
            inv1 = child1_flat % 2
            child1 = (child1_flat // 2) + start_unit_a
            if inv1 == 1:
                invs_out[gate, 0] = 1

            which_layer_b = self.which_layers[layer][1][node]
            if self.descent_layer > 0 and layer > 4:
                decent = torch.linspace(0.1, 1, which_layer_b.size(-1), device=self.device)
                which_layer_b = torch.abs(which_layer_b) * decent
            elif self.descent_layer_in and 0 < layer <= 4:
                decent = torch.linspace(1, 0.1, which_layer_b.size(-1), device=self.device)
                which_layer_b = torch.abs(which_layer_b) * decent
            which_layer_b = which_layer_b.argmax(-1).item()
            start_unit_b, end_unit_b = self.groups[which_layer_b].item(), self.groups[which_layer_b + 1].item()
            b = torch.abs(self.layers[layer][1][node][start_unit_b:end_unit_b]).flatten(start_dim=0)
            child2_flat = b.argmax().item()
            inv2 = child2_flat % 2
            child2 = (child2_flat // 2) + start_unit_b
            if inv2 == 1:
                invs_out[gate, 1] = 1

            child1, child2 = int(child1), int(child2)
            and_edges[gate] = (child1, int(inv1), child2, int(inv2))
            collect_gate(child1)
            collect_gate(child2)

        for node_num in range(self.out_dim):
            which_layer_param = self.which_layers[-1][0][node_num]
            if self.descent_layer > 0:
                decent = torch.linspace(0.1, 1, which_layer_param.size(-1), device=self.device)
                which_layer_param = torch.abs(which_layer_param) * decent
            which_layer = which_layer_param.argmax(-1).item()
            start_unit, end_unit = self.groups[which_layer].item(), self.groups[which_layer + 1].item()
            gate_index = torch.abs(self.layers[-1][0][node_num][start_unit:end_unit]).flatten(start_dim=0).argmax().item()
            gate = int(gate_index // 2 + start_unit)
            inv = int(gate_index % 2)
            output_info.append((gate, inv))
            collect_gate(gate)

        return and_edges, output_info

    def save_aiger_ascii(self, path, comment=None):
        """
        将当前模型对应的 AIG 导出为 AIGER ASCII 格式 (.aag)。
        """
        in_dim = self.in_dim
        out_dim = self.out_dim
        and_edges, output_info = self.get_aig_graph()
        used_internal = sorted(and_edges.keys())
        n_and = len(used_internal)
        # AIGER: 常量 0/1, 输入变量 1..I, AND 变量 I+1..I+A, M = I + A
        M = in_dim + n_and
        I, L, O, A = in_dim, 0, out_dim, n_and

        def node_to_var(n):
            if n < in_dim:
                return n + 1
            return in_dim + 1 + used_internal.index(n)

        def node_to_lit(n, inv):
            v = node_to_var(n)
            lit = 2 * v
            return lit + (1 if inv else 0)

        with open(path, 'w') as f:
            f.write(f"aag {M} {I} {L} {O} {A}\n")
            for i in range(in_dim):
                f.write(f"{2 * (i + 1)}\n")
            for driver, inv in output_info:
                f.write(f"{node_to_lit(driver, inv)}\n")
            for g in used_internal:
                c1, inv1, c2, inv2 = and_edges[g]
                lit_lhs = 2 * node_to_var(g)
                lit_r0 = node_to_lit(c1, inv1)
                lit_r1 = node_to_lit(c2, inv2)
                f.write(f"{lit_lhs} {lit_r0} {lit_r1}\n")
            if comment:
                f.write("c\n")
                f.write(comment.strip() + "\n")


class NASCORNN(torch.nn.Module):
    """
    基于 RNN 的 NASCO 电路：每步用核心模型相同的软 AND 门更新隐状态，门数可数、可导出 AIG。
    输入按步喂入 x_1..x_n，每步 h_t = AND_layer(h_{t-1}, x_t)，最后从 h_n 读出 out_dim 个输出。
    """
    def __init__(self, in_dim, out_dim, hidden_size=32, tau=1.0, device='cuda'):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_size = hidden_size
        self.tau = tau
        self.device = device
        # 每步一层 AND：两个操作数从 [h_{t-1}, x_t] 中软选择。step0 只有 x_0，故 (2, H, 1, 2)
        self.step0 = torch.nn.parameter.Parameter(torch.randn(2, hidden_size, 1, 2, device=device))
        self.steps = torch.nn.ParameterList([
            torch.nn.parameter.Parameter(torch.randn(2, hidden_size, hidden_size + 1, 2, device=device))
            for _ in range(in_dim - 1)
        ])
        # 读出：从 (in_dim + in_dim*hidden_size) 个节点中每输出选一个+取反
        self.readout = torch.nn.parameter.Parameter(torch.randn(out_dim, in_dim + in_dim * hidden_size, 2, device=device))
        # 节点数：输入 in_dim，每步 hidden_size 个 AND，共 in_dim 步；末尾 out_dim 与 main 切片兼容
        self.num_and_gates = in_dim * hidden_size
        self.total_nodes = in_dim + self.num_and_gates + out_dim

    def forward(self, x):
        B = x.size(0)
        h = torch.zeros(B, self.hidden_size, device=x.device, dtype=x.dtype)
        h_list = []
        for t in range(self.in_dim):
            x_t = x[:, t : t + 1]
            if t == 0:
                inp = x_t
                ab = self.step0
            else:
                inp = torch.cat([h, x_t], dim=1)
                ab = self.steps[t - 1]
            if self.training:
                a_sel = torch.nn.functional.gumbel_softmax(torch.abs(ab[0]).flatten(-2), tau=self.tau, hard=False).view(ab[0].shape)
                b_sel = torch.nn.functional.gumbel_softmax(torch.abs(ab[1]).flatten(-2), tau=self.tau, hard=False).view(ab[1].shape)
                a = (inp.unsqueeze(1) * a_sel[..., 0] + (1 - inp.unsqueeze(1)) * a_sel[..., 1]).sum(dim=-1)
                b = (inp.unsqueeze(1) * b_sel[..., 0] + (1 - inp.unsqueeze(1)) * b_sel[..., 1]).sum(dim=-1)
            else:
                stack = torch.stack([inp, 1 - inp], dim=-1).view(B, 1, -1).expand(B, self.hidden_size, inp.size(1) * 2)
                idx_a = ab[0].flatten(-2).argmax(dim=-1)
                idx_b = ab[1].flatten(-2).argmax(dim=-1)
                idx_a = idx_a.unsqueeze(0).unsqueeze(-1).expand(B, self.hidden_size, 1)
                idx_b = idx_b.unsqueeze(0).unsqueeze(-1).expand(B, self.hidden_size, 1)
                a = torch.gather(stack, -1, idx_a).squeeze(-1)
                b = torch.gather(stack, -1, idx_b).squeeze(-1)
            h = 1 - a * b
            h_list.append(h)
        all_vals = torch.cat([x] + h_list, dim=1)
        N = all_vals.size(1)
        if self.training:
            # 单次 softmax  over (N*2)，使输出在 [0,1]，避免 sum 导致 [0,N] 崩掉
            ro_flat = torch.nn.functional.gumbel_softmax(torch.abs(self.readout).view(self.out_dim, -1), tau=self.tau, hard=False)
            all_vals_expanded = torch.stack([all_vals, 1 - all_vals], dim=-1).view(B, N * 2)
            out = (all_vals_expanded.unsqueeze(1) * ro_flat).sum(dim=-1)
        else:
            flat = self.readout.view(self.out_dim, -1).argmax(dim=-1)
            node_id = flat // 2
            inv = flat % 2
            out = (1 - inv.float()) * all_vals[:, node_id] + inv.float() * (1 - all_vals[:, node_id])
        return out

    def count_connected_node(self):
        gates = torch.zeros(self.total_nodes, device=self.device)
        self._level = torch.zeros(self.total_nodes, device=self.device)
        for o in range(self.out_dim):
            flat = self.readout[o].view(-1).argmax().item()
            node_id = flat // 2
            if node_id >= self.in_dim:
                self._collect_gates_rnn(node_id, gates)
        n_and = int(gates[self.in_dim:].sum().item())
        lev = int(self._level.max().item()) if self._level.numel() else 0
        return n_and, lev, gates, 0

    def _collect_gates_rnn(self, gate, gates):
        if gates[gate] == 1:
            return
        t = (gate - self.in_dim) // self.hidden_size
        j = (gate - self.in_dim) % self.hidden_size
        if t == 0:
            ab = self.step0
        else:
            ab = self.steps[t - 1]
        idx_a = ab[0, j].flatten().argmax().item()
        idx_b = ab[1, j].flatten().argmax().item()
        c1 = idx_a // 2
        inv1 = idx_a % 2
        c2 = idx_b // 2
        inv2 = idx_b % 2
        if t == 0:
            node_a = 0
            node_b = 0
        else:
            node_a = self.in_dim + (t - 1) * self.hidden_size + c1 if c1 < self.hidden_size else t
            node_b = self.in_dim + (t - 1) * self.hidden_size + c2 if c2 < self.hidden_size else t
        for n in (node_a, node_b):
            if n >= self.in_dim and gates[n] == 0:
                self._collect_gates_rnn(n, gates)
            elif n < self.in_dim:
                gates[n] = 1
        gates[gate] = 1
        lv = 1
        if node_a >= self.in_dim:
            lv = max(lv, 1 + int(self._level[node_a].item()))
        if node_b >= self.in_dim:
            lv = max(lv, 1 + int(self._level[node_b].item()))
        self._level[gate] = lv

    def get_aig_graph(self):
        self.eval()
        and_edges = {}
        output_info = []
        gates = torch.zeros(self.total_nodes, device=self.device)
        self._level = torch.zeros(self.total_nodes, device=self.device)
        self._invs = torch.zeros(self.total_nodes, 2, dtype=torch.long, device=self.device)

        def collect(gate):
            gate = int(gate)
            if gate < self.in_dim or gate in and_edges:
                return
            t = (gate - self.in_dim) // self.hidden_size
            j = (gate - self.in_dim) % self.hidden_size
            if t == 0:
                ab = self.step0
            else:
                ab = self.steps[t - 1]
            idx_a = ab[0, j].flatten().argmax().item()
            idx_b = ab[1, j].flatten().argmax().item()
            inv1 = idx_a % 2
            inv2 = idx_b % 2
            c1 = idx_a // 2
            c2 = idx_b // 2
            if t == 0:
                node_a = node_b = 0
            else:
                node_a = self.in_dim + (t - 1) * self.hidden_size + c1 if c1 < self.hidden_size else t
                node_b = self.in_dim + (t - 1) * self.hidden_size + c2 if c2 < self.hidden_size else t
            and_edges[gate] = (node_a, inv1, node_b, inv2)
            self._invs[gate, 0] = inv1
            self._invs[gate, 1] = inv2
            collect(node_a)
            collect(node_b)

        for o in range(self.out_dim):
            flat = self.readout[o].view(-1).argmax().item()
            node_id = flat // 2
            inv = flat % 2
            output_info.append((node_id, inv))
            collect(node_id)

        return and_edges, output_info

    def save_aiger_ascii(self, path, comment=None):
        in_dim = self.in_dim
        out_dim = self.out_dim
        and_edges, output_info = self.get_aig_graph()
        used = sorted(and_edges.keys())
        n_and = len(used)
        M = in_dim + n_and
        I, L, O, A = in_dim, 0, out_dim, n_and

        def node_to_var(n):
            if n < in_dim:
                return n + 1
            return in_dim + 1 + used.index(n)

        def node_to_lit(n, inv):
            v = node_to_var(n)
            return 2 * v + (1 if inv else 0)

        with open(path, 'w') as f:
            f.write(f"aag {M} {I} {L} {O} {A}\n")
            for i in range(in_dim):
                f.write(f"{2 * (i + 1)}\n")
            for driver, inv in output_info:
                f.write(f"{node_to_lit(driver, inv)}\n")
            for g in used:
                c1, inv1, c2, inv2 = and_edges[g]
                f.write(f"{2 * node_to_var(g)} {node_to_lit(c1, inv1)} {node_to_lit(c2, inv2)}\n")
            if comment:
                f.write("c\n" + comment.strip() + "\n")


class LogicRNN(torch.nn.Module):
    """
    AIG-oriented recurrent circuit model.
    Each recurrent update is a differentiable NAND gate whose fanins are
    selected from the previous hidden state or the current input bit.
    The model is directly exportable to AIG and adds lightweight biases and
    regularization to prefer gate reuse and earlier readout nodes.
    """
    def __init__(self, in_dim, out_dim, hidden_size=32, tau=1.0, device='cuda', reuse_bias=1.0, readout_bias=0.2):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_size = hidden_size
        self.tau = tau
        self.device = device
        self.reuse_bias = reuse_bias
        self.readout_bias = readout_bias

        self.step0 = torch.nn.parameter.Parameter(torch.randn(2, hidden_size, 1, 2, device=device))
        self.steps = torch.nn.ParameterList([
            torch.nn.parameter.Parameter(torch.randn(2, hidden_size, hidden_size + 1, 2, device=device))
            for _ in range(in_dim - 1)
        ])
        self.readout = torch.nn.parameter.Parameter(torch.randn(out_dim, in_dim + in_dim * hidden_size, 2, device=device))
        self.num_and_gates = in_dim * hidden_size
        self.total_nodes = in_dim + self.num_and_gates + out_dim

    def _step_param(self, t):
        if t == 0:
            return self.step0
        ab = self.steps[t - 1]
        if self.reuse_bias == 0:
            return ab
        bias = torch.zeros_like(ab)
        bias[:, :, : self.hidden_size, :] = self.reuse_bias
        return ab + bias

    def _readout_param(self):
        if self.readout_bias == 0:
            return self.readout
        node_bias = torch.linspace(1.0, 0.2, self.in_dim + self.in_dim * self.hidden_size, device=self.readout.device)
        return self.readout + self.readout_bias * node_bias.view(1, -1, 1)

    def gate_regularization(self):
        reg = torch.zeros((), device=self.readout.device)
        if self.in_dim > 1:
            fresh = []
            for step in self.steps:
                probs = torch.nn.functional.gumbel_softmax(torch.abs(step).flatten(-2), tau=self.tau, hard=False)
                probs = probs.view(step.size(0), step.size(1), step.size(2), 2).sum(dim=-1)
                fresh.append(probs[:, :, -1].mean())
            reg = reg + torch.stack(fresh).mean()
        ro = torch.nn.functional.gumbel_softmax(torch.abs(self._readout_param()).view(self.out_dim, -1), tau=self.tau, hard=False)
        ro = ro.view(self.out_dim, self.in_dim + self.in_dim * self.hidden_size, 2).sum(dim=-1)
        node_cost = torch.linspace(0.0, 1.0, self.in_dim + self.in_dim * self.hidden_size, device=ro.device)
        reg = reg + (ro * node_cost.view(1, -1)).sum(dim=-1).mean()
        return reg

    def forward(self, x):
        B = x.size(0)
        h = torch.zeros(B, self.hidden_size, device=x.device, dtype=x.dtype)
        h_list = []
        for t in range(self.in_dim):
            x_t = x[:, t : t + 1]
            if t == 0:
                inp = x_t
            else:
                inp = torch.cat([h, x_t], dim=1)
            ab = self._step_param(t)
            if self.training:
                a_sel = torch.nn.functional.gumbel_softmax(torch.abs(ab[0]).flatten(-2), tau=self.tau, hard=False).view(ab[0].shape)
                b_sel = torch.nn.functional.gumbel_softmax(torch.abs(ab[1]).flatten(-2), tau=self.tau, hard=False).view(ab[1].shape)
                a = (inp.unsqueeze(1) * a_sel[..., 0] + (1 - inp.unsqueeze(1)) * a_sel[..., 1]).sum(dim=-1)
                b = (inp.unsqueeze(1) * b_sel[..., 0] + (1 - inp.unsqueeze(1)) * b_sel[..., 1]).sum(dim=-1)
            else:
                stack = torch.stack([inp, 1 - inp], dim=-1).view(B, 1, -1).expand(B, self.hidden_size, inp.size(1) * 2)
                idx_a = ab[0].flatten(-2).argmax(dim=-1).unsqueeze(0).unsqueeze(-1).expand(B, self.hidden_size, 1)
                idx_b = ab[1].flatten(-2).argmax(dim=-1).unsqueeze(0).unsqueeze(-1).expand(B, self.hidden_size, 1)
                a = torch.gather(stack, -1, idx_a).squeeze(-1)
                b = torch.gather(stack, -1, idx_b).squeeze(-1)
            h = 1 - a * b
            h_list.append(h)

        all_vals = torch.cat([x] + h_list, dim=1)
        N = all_vals.size(1)
        readout = self._readout_param()
        if self.training:
            ro_flat = torch.nn.functional.gumbel_softmax(torch.abs(readout).view(self.out_dim, -1), tau=self.tau, hard=False)
            all_vals_expanded = torch.stack([all_vals, 1 - all_vals], dim=-1).view(B, N * 2)
            out = (all_vals_expanded.unsqueeze(1) * ro_flat).sum(dim=-1)
        else:
            flat = readout.view(self.out_dim, -1).argmax(dim=-1)
            node_id = flat // 2
            inv = flat % 2
            out = (1 - inv.float()) * all_vals[:, node_id] + inv.float() * (1 - all_vals[:, node_id])
        return out

    def count_connected_node(self):
        gates = torch.zeros(self.total_nodes, device=self.device)
        self._level = torch.zeros(self.total_nodes, device=self.device)
        for o in range(self.out_dim):
            flat = self._readout_param()[o].view(-1).argmax().item()
            node_id = flat // 2
            if node_id >= self.in_dim:
                self._collect_gates_logic(node_id, gates)
        n_and = int(gates[self.in_dim:].sum().item())
        lev = int(self._level.max().item()) if self._level.numel() else 0
        return n_and, lev, gates, 0

    def _collect_gates_logic(self, gate, gates):
        if gates[gate] == 1:
            return
        t = (gate - self.in_dim) // self.hidden_size
        j = (gate - self.in_dim) % self.hidden_size
        ab = self._step_param(t)
        idx_a = ab[0, j].flatten().argmax().item()
        idx_b = ab[1, j].flatten().argmax().item()
        c1 = idx_a // 2
        c2 = idx_b // 2
        if t == 0:
            node_a = 0
            node_b = 0
        else:
            node_a = self.in_dim + (t - 1) * self.hidden_size + c1 if c1 < self.hidden_size else t
            node_b = self.in_dim + (t - 1) * self.hidden_size + c2 if c2 < self.hidden_size else t
        for n in (node_a, node_b):
            if n >= self.in_dim and gates[n] == 0:
                self._collect_gates_logic(n, gates)
            elif n < self.in_dim:
                gates[n] = 1
        gates[gate] = 1
        lv = 1
        if node_a >= self.in_dim:
            lv = max(lv, 1 + int(self._level[node_a].item()))
        if node_b >= self.in_dim:
            lv = max(lv, 1 + int(self._level[node_b].item()))
        self._level[gate] = lv

    def get_aig_graph(self):
        self.eval()
        and_edges = {}
        output_info = []

        def collect(gate):
            gate = int(gate)
            if gate < self.in_dim or gate in and_edges:
                return
            t = (gate - self.in_dim) // self.hidden_size
            j = (gate - self.in_dim) % self.hidden_size
            ab = self._step_param(t)
            idx_a = ab[0, j].flatten().argmax().item()
            idx_b = ab[1, j].flatten().argmax().item()
            inv1 = idx_a % 2
            inv2 = idx_b % 2
            c1 = idx_a // 2
            c2 = idx_b // 2
            if t == 0:
                node_a = node_b = 0
            else:
                node_a = self.in_dim + (t - 1) * self.hidden_size + c1 if c1 < self.hidden_size else t
                node_b = self.in_dim + (t - 1) * self.hidden_size + c2 if c2 < self.hidden_size else t
            and_edges[gate] = (node_a, inv1, node_b, inv2)
            collect(node_a)
            collect(node_b)

        readout = self._readout_param()
        for o in range(self.out_dim):
            flat = readout[o].view(-1).argmax().item()
            node_id = flat // 2
            inv = flat % 2
            output_info.append((node_id, inv))
            collect(node_id)

        return and_edges, output_info

    def save_aiger_ascii(self, path, comment=None):
        in_dim = self.in_dim
        out_dim = self.out_dim
        and_edges, output_info = self.get_aig_graph()
        used = sorted(and_edges.keys())
        n_and = len(used)
        M = in_dim + n_and
        I, L, O, A = in_dim, 0, out_dim, n_and

        def node_to_var(n):
            if n < in_dim:
                return n + 1
            return in_dim + 1 + used.index(n)

        def node_to_lit(n, inv):
            v = node_to_var(n)
            return 2 * v + (1 if inv else 0)

        with open(path, 'w') as f:
            f.write(f"aag {M} {I} {L} {O} {A}\n")
            for i in range(in_dim):
                f.write(f"{2 * (i + 1)}\n")
            for driver, inv in output_info:
                f.write(f"{node_to_lit(driver, inv)}\n")
            for g in used:
                c1, inv1, c2, inv2 = and_edges[g]
                f.write(f"{2 * node_to_var(g)} {node_to_lit(c1, inv1)} {node_to_lit(c2, inv2)}\n")
            if comment:
                f.write("c\n" + comment.strip() + "\n")


class NASCOTransformer(torch.nn.Module):
    """
    基于 Transformer 风格的 NASCO 电路：每步用全历史作为上下文，门数可数、可导出 AIG。
    步 t 的可用节点 = 输入 0..t + 前面各步的 hidden；每步 H 个 AND，共 in_dim 步。
    """
    def __init__(self, in_dim, out_dim, hidden_size=32, tau=1.0, device='cuda'):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_size = hidden_size
        self.tau = tau
        self.device = device
        self.step_layers = torch.nn.ParameterList()
        for t in range(in_dim):
            ctx_size = (t + 1) + t * hidden_size
            self.step_layers.append(torch.nn.parameter.Parameter(torch.randn(2, hidden_size, ctx_size, 2, device=device)))
        self.num_and_gates = in_dim * hidden_size
        self.total_nodes = in_dim + self.num_and_gates + out_dim
        self.readout = torch.nn.parameter.Parameter(torch.randn(out_dim, in_dim + self.num_and_gates, 2, device=device))

    def _inp_at_step(self, x, h_list, t):
        B = x.size(0)
        inp_inputs = x[:, : t + 1]
        if t == 0:
            return inp_inputs
        inp_h = torch.cat(h_list[:t], dim=1)
        return torch.cat([inp_inputs, inp_h], dim=1)

    def forward(self, x):
        B = x.size(0)
        h_list = []
        for t in range(self.in_dim):
            inp = self._inp_at_step(x, h_list, t)
            ab = self.step_layers[t]
            if self.training:
                a_sel = torch.nn.functional.gumbel_softmax(torch.abs(ab[0]).flatten(-2), tau=self.tau, hard=False).view(ab[0].shape)
                b_sel = torch.nn.functional.gumbel_softmax(torch.abs(ab[1]).flatten(-2), tau=self.tau, hard=False).view(ab[1].shape)
                a = (inp.unsqueeze(1) * a_sel[..., 0] + (1 - inp.unsqueeze(1)) * a_sel[..., 1]).sum(dim=-1)
                b = (inp.unsqueeze(1) * b_sel[..., 0] + (1 - inp.unsqueeze(1)) * b_sel[..., 1]).sum(dim=-1)
            else:
                stack = torch.stack([inp, 1 - inp], dim=-1).view(B, 1, -1).expand(B, self.hidden_size, inp.size(1) * 2)
                idx_a = ab[0].flatten(-2).argmax(dim=-1).unsqueeze(0).unsqueeze(-1).expand(B, self.hidden_size, 1)
                idx_b = ab[1].flatten(-2).argmax(dim=-1).unsqueeze(0).unsqueeze(-1).expand(B, self.hidden_size, 1)
                a = torch.gather(stack, -1, idx_a).squeeze(-1)
                b = torch.gather(stack, -1, idx_b).squeeze(-1)
            h = 1 - a * b
            h_list.append(h)
        all_vals = torch.cat([x] + h_list, dim=1)
        N = all_vals.size(1)
        if self.training:
            ro_flat = torch.nn.functional.gumbel_softmax(torch.abs(self.readout).view(self.out_dim, -1), tau=self.tau, hard=False)
            all_vals_expanded = torch.stack([all_vals, 1 - all_vals], dim=-1).view(B, N * 2)
            out = (all_vals_expanded.unsqueeze(1) * ro_flat).sum(dim=-1)
        else:
            flat = self.readout.view(self.out_dim, -1).argmax(dim=-1)
            node_id = flat // 2
            inv = flat % 2
            out = (1 - inv.float()) * all_vals[:, node_id] + inv.float() * (1 - all_vals[:, node_id])
        return out

    def _idx_to_node(self, t, flat_idx):
        ctx_size = (t + 1) + t * self.hidden_size
        if flat_idx < 0 or flat_idx >= ctx_size * 2:
            return 0, 0
        node_local = flat_idx // 2
        inv = flat_idx % 2
        if node_local < t + 1:
            return node_local, inv
        gate_idx = node_local - (t + 1)
        node_id = self.in_dim + gate_idx
        return node_id, inv

    def count_connected_node(self):
        gates = torch.zeros(self.total_nodes, device=self.device)
        self._level = torch.zeros(self.total_nodes, device=self.device)
        for o in range(self.out_dim):
            flat = self.readout[o].view(-1).argmax().item()
            node_id = flat // 2
            if node_id >= self.in_dim:
                self._collect_tf(node_id, gates)
        n_and = int(gates[self.in_dim:].sum().item())
        lev = int(self._level.max().item()) if self._level.numel() else 0
        return n_and, lev, gates, 0

    def _collect_tf(self, gate, gates):
        if gates[gate] == 1:
            return
        t = (gate - self.in_dim) // self.hidden_size
        j = (gate - self.in_dim) % self.hidden_size
        ab = self.step_layers[t]
        idx_a = ab[0, j].flatten().argmax().item()
        idx_b = ab[1, j].flatten().argmax().item()
        node_a, inv1 = self._idx_to_node(t, idx_a)
        node_b, inv2 = self._idx_to_node(t, idx_b)
        for n in (node_a, node_b):
            if n >= self.in_dim and gates[n] == 0:
                self._collect_tf(n, gates)
            elif n < self.in_dim:
                gates[n] = 1
        gates[gate] = 1
        lv = 1
        if node_a >= self.in_dim:
            lv = max(lv, 1 + int(self._level[node_a].item()))
        if node_b >= self.in_dim:
            lv = max(lv, 1 + int(self._level[node_b].item()))
        self._level[gate] = lv

    def get_aig_graph(self):
        self.eval()
        and_edges = {}
        output_info = []

        def collect(gate):
            gate = int(gate)
            if gate < self.in_dim or gate in and_edges:
                return
            t = (gate - self.in_dim) // self.hidden_size
            j = (gate - self.in_dim) % self.hidden_size
            ab = self.step_layers[t]
            idx_a = ab[0, j].flatten().argmax().item()
            idx_b = ab[1, j].flatten().argmax().item()
            node_a, inv1 = self._idx_to_node(t, idx_a)
            node_b, inv2 = self._idx_to_node(t, idx_b)
            and_edges[gate] = (node_a, inv1, node_b, inv2)
            collect(node_a)
            collect(node_b)

        for o in range(self.out_dim):
            flat = self.readout[o].view(-1).argmax().item()
            node_id = flat // 2
            inv = flat % 2
            output_info.append((node_id, inv))
            collect(node_id)

        return and_edges, output_info

    def save_aiger_ascii(self, path, comment=None):
        in_dim, out_dim = self.in_dim, self.out_dim
        and_edges, output_info = self.get_aig_graph()
        used = sorted(and_edges.keys())
        n_and = len(used)
        M = in_dim + n_and
        I, L, O, A = in_dim, 0, out_dim, n_and

        def node_to_var(n):
            if n < in_dim:
                return n + 1
            return in_dim + 1 + used.index(n)

        def node_to_lit(n, inv):
            v = node_to_var(n)
            return 2 * v + (1 if inv else 0)

        with open(path, 'w') as f:
            f.write(f"aag {M} {I} {L} {O} {A}\n")
            for i in range(in_dim):
                f.write(f"{2 * (i + 1)}\n")
            for driver, inv in output_info:
                f.write(f"{node_to_lit(driver, inv)}\n")
            for g in used:
                c1, inv1, c2, inv2 = and_edges[g]
                f.write(f"{2 * node_to_var(g)} {node_to_lit(c1, inv1)} {node_to_lit(c2, inv2)}\n")
            if comment:
                f.write("c\n" + comment.strip() + "\n")


class NASCOTransformer(torch.nn.Module):
    """基于 Transformer 风格的 NASCO 电路，门数可数并可导出 AIG。"""
    def __init__(self, in_dim, out_dim, hidden_size=32, tau=1.0, device='cuda'):
        super().__init__()
        self.in_dim, self.out_dim, self.hidden_size, self.tau, self.device = in_dim, out_dim, hidden_size, tau, device
        self.step_layers = torch.nn.ParameterList()
        for t in range(in_dim):
            ctx_size = (t + 1) + t * hidden_size
            self.step_layers.append(torch.nn.parameter.Parameter(torch.randn(2, hidden_size, ctx_size, 2, device=device)))
        self.num_and_gates = in_dim * hidden_size
        self.total_nodes = in_dim + self.num_and_gates + out_dim
        self.readout = torch.nn.parameter.Parameter(torch.randn(out_dim, in_dim + self.num_and_gates, 2, device=device))

    def _inp_at_step(self, x, h_list, t):
        inp_inputs = x[:, : t + 1]
        if t == 0:
            return inp_inputs
        return torch.cat([inp_inputs, torch.cat(h_list[:t], dim=1)], dim=1)

    def forward(self, x):
        B = x.size(0)
        h_list = []
        for t in range(self.in_dim):
            inp = self._inp_at_step(x, h_list, t)
            ab = self.step_layers[t]
            if self.training:
                a_sel = torch.nn.functional.gumbel_softmax(torch.abs(ab[0]).flatten(-2), tau=self.tau, hard=False).view(ab[0].shape)
                b_sel = torch.nn.functional.gumbel_softmax(torch.abs(ab[1]).flatten(-2), tau=self.tau, hard=False).view(ab[1].shape)
                a = (inp.unsqueeze(1) * a_sel[..., 0] + (1 - inp.unsqueeze(1)) * a_sel[..., 1]).sum(dim=-1)
                b = (inp.unsqueeze(1) * b_sel[..., 0] + (1 - inp.unsqueeze(1)) * b_sel[..., 1]).sum(dim=-1)
            else:
                stack = torch.stack([inp, 1 - inp], dim=-1).view(B, 1, -1).expand(B, self.hidden_size, inp.size(1) * 2)
                idx_a = ab[0].flatten(-2).argmax(dim=-1).unsqueeze(0).unsqueeze(-1).expand(B, self.hidden_size, 1)
                idx_b = ab[1].flatten(-2).argmax(dim=-1).unsqueeze(0).unsqueeze(-1).expand(B, self.hidden_size, 1)
                a = torch.gather(stack, -1, idx_a).squeeze(-1)
                b = torch.gather(stack, -1, idx_b).squeeze(-1)
            h_list.append(1 - a * b)
        all_vals = torch.cat([x] + h_list, dim=1)
        N = all_vals.size(1)
        if self.training:
            ro_flat = torch.nn.functional.gumbel_softmax(torch.abs(self.readout).view(self.out_dim, -1), tau=self.tau, hard=False)
            all_vals_expanded = torch.stack([all_vals, 1 - all_vals], dim=-1).view(B, N * 2)
            out = (all_vals_expanded.unsqueeze(1) * ro_flat).sum(dim=-1)
        else:
            flat = self.readout.view(self.out_dim, -1).argmax(dim=-1)
            out = (1 - (flat % 2).float()) * all_vals[:, flat // 2] + (flat % 2).float() * (1 - all_vals[:, flat // 2])
        return out

    def _idx_to_node(self, t, flat_idx):
        ctx_size = (t + 1) + t * self.hidden_size
        if flat_idx < 0 or flat_idx >= ctx_size * 2:
            return 0, 0
        node_local = flat_idx // 2
        inv = flat_idx % 2
        if node_local < t + 1:
            return node_local, inv
        return self.in_dim + (node_local - (t + 1)), inv

    def count_connected_node(self):
        gates = torch.zeros(self.total_nodes, device=self.device)
        self._level = torch.zeros(self.total_nodes, device=self.device)
        for o in range(self.out_dim):
            node_id = self.readout[o].view(-1).argmax().item() // 2
            if node_id >= self.in_dim:
                self._collect_tf(node_id, gates)
        return int(gates[self.in_dim:].sum().item()), int(self._level.max().item()) if self._level.numel() else 0, gates, 0

    def _collect_tf(self, gate, gates):
        if gates[gate] == 1:
            return
        t = (gate - self.in_dim) // self.hidden_size
        j = (gate - self.in_dim) % self.hidden_size
        ab = self.step_layers[t]
        idx_a, idx_b = ab[0, j].flatten().argmax().item(), ab[1, j].flatten().argmax().item()
        node_a, inv1 = self._idx_to_node(t, idx_a)
        node_b, inv2 = self._idx_to_node(t, idx_b)
        for n in (node_a, node_b):
            if n >= self.in_dim and gates[n] == 0:
                self._collect_tf(n, gates)
            elif n < self.in_dim:
                gates[n] = 1
        gates[gate] = 1
        lv = 1
        if node_a >= self.in_dim:
            lv = max(lv, 1 + int(self._level[node_a].item()))
        if node_b >= self.in_dim:
            lv = max(lv, 1 + int(self._level[node_b].item()))
        self._level[gate] = lv

    def get_aig_graph(self):
        self.eval()
        and_edges = {}
        output_info = []

        def collect(gate):
            gate = int(gate)
            if gate < self.in_dim or gate in and_edges:
                return
            t = (gate - self.in_dim) // self.hidden_size
            j = (gate - self.in_dim) % self.hidden_size
            ab = self.step_layers[t]
            idx_a = ab[0, j].flatten().argmax().item()
            idx_b = ab[1, j].flatten().argmax().item()
            node_a, inv1 = self._idx_to_node(t, idx_a)
            node_b, inv2 = self._idx_to_node(t, idx_b)
            and_edges[gate] = (node_a, inv1, node_b, inv2)
            collect(node_a)
            collect(node_b)

        for o in range(self.out_dim):
            flat = self.readout[o].view(-1).argmax().item()
            output_info.append((flat // 2, flat % 2))
            collect(flat // 2)

        return and_edges, output_info

    def save_aiger_ascii(self, path, comment=None):
        and_edges, output_info = self.get_aig_graph()
        used = sorted(and_edges.keys())
        n_and = len(used)
        M = self.in_dim + n_and
        I, L, O, A = self.in_dim, 0, self.out_dim, n_and

        def node_to_var(n):
            return (n + 1) if n < self.in_dim else (self.in_dim + 1 + used.index(n))

        def node_to_lit(n, inv):
            return 2 * node_to_var(n) + (1 if inv else 0)

        with open(path, 'w') as f:
            f.write(f"aag {M} {I} {L} {O} {A}\n")
            for i in range(self.in_dim):
                f.write(f"{2 * (i + 1)}\n")
            for driver, inv in output_info:
                f.write(f"{node_to_lit(driver, inv)}\n")
            for g in used:
                c1, inv1, c2, inv2 = and_edges[g]
                f.write(f"{2 * node_to_var(g)} {node_to_lit(c1, inv1)} {node_to_lit(c2, inv2)}\n")
            if comment:
                f.write("c\n" + comment.strip() + "\n")

########################################################################################################################
