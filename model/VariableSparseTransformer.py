import torch
import torch.nn as nn
import torch.nn.functional as F
from config import QUANTILES

class GFFN(nn.Module):
    """门控前馈网络"""

    def __init__(self, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        out = self.dropout(out)
        return self.norm(x + out)


class VariableSelection(nn.Module):
    """变量选择"""

    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        self.var_gffns = nn.ModuleList([GFFN(hidden_size, dropout) for _ in range(input_size)])
        self.weight_gffn = GFFN(hidden_size, dropout)
        self.weight_fc = nn.Linear(hidden_size, 1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor):
        batch_size, seq_len, _ = x.shape
        var_features = []
        for i in range(self.input_size):
            single_var = x[:, :, i:i + 1].repeat(1, 1, self.hidden_size)
            var_out = self.var_gffns[i](single_var)
            var_features.append(var_out.unsqueeze(-1))

        var_features = torch.cat(var_features, dim=-1)
        global_feat = var_features.sum(dim=-1)

        weight_feat = self.weight_gffn(global_feat)
        var_weights = self.weight_fc(weight_feat).repeat(1, 1, self.input_size)
        var_weights = self.softmax(var_weights)

        output = (var_features * var_weights.unsqueeze(2)).sum(dim=-1)
        return output, var_weights


class SparseMultiHeadAttention(nn.Module):
    """稀疏注意力"""

    def __init__(self, hidden_size: int, num_heads: int, top_k: int = 10, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.top_k = top_k

        self.qkv_proj = nn.Linear(hidden_size, hidden_size * 3)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        B, L, _ = x.shape
        qkv = self.qkv_proj(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.view(B, L, self.num_heads, self.head_dim).transpose(1, 2), qkv)

        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))
        if self.top_k < L:
            top_vals, top_idx = torch.topk(scores, self.top_k, dim=-1)
            sparse_scores = torch.full_like(scores, -float('inf'))
            sparse_scores.scatter_(-1, top_idx, top_vals)
        else:
            sparse_scores = scores

        attn = F.softmax(sparse_scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, self.hidden_size)
        return self.out_proj(out), attn


class EncoderLayer(nn.Module):
    """编码器层"""

    def __init__(self, hidden_size, num_heads, top_k=10, dropout=0.1):
        super().__init__()
        self.attn = SparseMultiHeadAttention(hidden_size, num_heads, top_k, dropout)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.gffn = GFFN(hidden_size, dropout)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_out, attn_w = self.attn(x)
        x = self.norm1(x + self.dropout(attn_out))
        x = self.norm2(x + self.gffn(x))
        return x, attn_w


class VariableSparseTransformer(nn.Module):
    def __init__(
            self, input_size, hidden_size, num_heads, pred_len,
            num_layers=1,
            top_k=10, dropout=0.1, use_quantile_output=False
    ):
        super().__init__()
        self.use_quantile = use_quantile_output

        # 输入投影
        self.proj = nn.Linear(input_size, hidden_size)
        # 变量选择
        self.var_select = VariableSelection(input_size, hidden_size, dropout)
        # 编码器
        self.encoder = EncoderLayer(hidden_size, num_heads, top_k, dropout)
        # 输出层
        self.out = nn.Linear(hidden_size, pred_len * len(QUANTILES) if use_quantile_output else pred_len)

    def forward(self, x):
        # 特征投影
        x = self.proj(x)
        # 变量选择
        feat, weights = self.var_select(x)
        # 编码
        feat, attn_weights = self.encoder(feat)
        # 预测
        out = self.out(feat[:, -1])

        if self.use_quantile:
            out = out.view(x.shape[0], -1, len(QUANTILES))
        return out, weights, attn_weights