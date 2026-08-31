"""
可选架构：RNN、Transformer，用于真值表学习，目标更快收敛到 100% 准确率；
最终可综合为 NASCO 电路（见 synthesize_to_nasco）以得到门数与 .aag。
与 NASCO 核心模型接口兼容：forward(x) -> (B, out_dim)，count_connected_node()，save_aiger_ascii()。
"""
import math
import os
import torch
import torch.nn as nn


def _device(module):
    return next(module.parameters()).device


def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class TruthTableRNN(nn.Module):
    """把输入看作序列，用 LSTM/GRU 编码后线性映射到 out_dim 个二值输出。"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        bidirectional: bool = False,
        rnn_type: str = "lstm",
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.embed = nn.Linear(1, hidden_size)  # 每步输入 1 维 (0/1)
        rnn_cls = nn.LSTM if rnn_type.lower() == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            hidden_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )
        out_hidden = hidden_size * self.num_directions
        self.fc = nn.Sequential(
            nn.Linear(out_hidden, out_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(out_hidden, out_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: (B, in_dim)
        B = x.size(0)
        x = x.unsqueeze(-1)  # (B, in_dim, 1)
        x = self.embed(x)    # (B, in_dim, hidden_size)
        out, _ = self.rnn(x) # (B, in_dim, hidden_size * num_directions)
        last = out[:, -1]    # (B, hidden_size * num_directions)
        return self.fc(last) # (B, out_dim)

    def count_connected_node(self):
        """返回 (参数量, 0, gates_tensor, 0)，门数需通过综合成 NASCO 电路得到。"""
        dev = _device(self)
        gates = torch.zeros(self.in_dim + self.out_dim, device=dev)
        nparams = count_parameters(self)
        return nparams, 0, gates, 0

    def save_aiger_ascii(self, path, comment=None):
        with open(path, "w") as f:
            f.write("aag 0 0 0 0 0\n")
            if comment:
                f.write(f"c\nc {comment}\n")
                f.write("c (RNN: run --synthesize_to_nasco to get circuit with gate count)\n")


class TruthTableTransformer(nn.Module):
    """把输入看作 token 序列，Transformer 编码后 pool 再映射到 out_dim。"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_encoder_layers: int = 3,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.d_model = d_model

        self.input_proj = nn.Linear(1, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, in_dim, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.fc = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, out_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: (B, in_dim)
        B = x.size(0)
        x = x.unsqueeze(-1).float()           # (B, in_dim, 1)
        x = self.input_proj(x) + self.pos_embed  # (B, in_dim, d_model)
        # TransformerEncoder expects (B, S, E); mask not needed for full sequence
        x = self.transformer(x)               # (B, in_dim, d_model)
        x = x.mean(dim=1)                     # (B, d_model)
        return self.fc(x)                     # (B, out_dim)

    def count_connected_node(self):
        """返回 (参数量, 0, gates_tensor, 0)，门数需通过综合成 NASCO 电路得到。"""
        dev = _device(self)
        gates = torch.zeros(self.in_dim + self.out_dim, device=dev)
        nparams = count_parameters(self)
        return nparams, 0, gates, 0

    def save_aiger_ascii(self, path, comment=None):
        with open(path, "w") as f:
            f.write("aag 0 0 0 0 0\n")
            if comment:
                f.write(f"c\nc {comment}\n")
                f.write("c (Transformer: run --synthesize_to_nasco to get circuit with gate count)\n")


def export_truth_table(model, input_bits, output_bits, path, device="cuda", truth_flip=True):
    """
    用训练好的 RNN/Transformer 枚举 2^input_bits 个输入，得到输出并写成 .truth 文件。
    格式：output_bits 行，每行 2^input_bits 个 0/1 字符（与 TruthTableDataset 读取格式一致）。
    输入顺序与 TruthTableDataset.generate_binary_array(truth_flip=truth_flip) 一致。
    """
    model.eval()
    import numpy as np
    n = 1 << input_bits
    bit_size = input_bits
    result = []
    for i in range(n):
        row = [int(x) for x in bin(i)[2:].zfill(bit_size)]
        result.append(row)
    if truth_flip:
        result = np.flip(np.array(result), axis=(0, 1)).tolist()
    else:
        result = np.array(result)
    data = np.array(result, dtype=np.float32)
    with torch.no_grad():
        x = torch.from_numpy(data).to(device)
        out = model(x)
        out = (out > 0.5).float().cpu().numpy()  # (n, output_bits)
    # .truth: 每行一个输出位，该行是 2^n 个输入对应的该位输出
    out = out.T  # (output_bits, n)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for j in range(output_bits):
            line = "".join(str(int(b)) for b in out[j])
            f.write(line + "\n")
