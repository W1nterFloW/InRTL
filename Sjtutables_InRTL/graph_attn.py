import sys

sys.path.append("./")
sys.path.append("../")
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rllm.nn.models import GraphEncoder


class LinearAttentionLayer(nn.Module):
    def __init__(self, in_channels, out_channels, num_heads):
        super().__init__()
        self.q_proj = nn.Linear(in_channels, out_channels * num_heads)
        self.k_proj = nn.Linear(in_channels, out_channels * num_heads)
        self.v_proj = nn.Linear(in_channels, out_channels * num_heads)

        self.out_channels = out_channels
        self.num_heads = num_heads

    def reset_parameters(self):
        self.q_proj.reset_parameters()
        self.k_proj.reset_parameters()
        self.v_proj.reset_parameters()

    def forward(self, query, key, value):
        N = query.shape[0]
        H, D = self.num_heads, self.out_channels
        # feature projection
        q = self.q_proj(query).reshape(
            -1, self.num_heads, self.out_channels
        )  # [N, H, D]
        k = self.k_proj(key).reshape(-1, self.num_heads, self.out_channels)  # [N, H, D]
        v = self.v_proj(value).reshape(
            -1, self.num_heads, self.out_channels
        )  # [N, H, D]

        # compute linear attention
        norm_q = torch.norm(q, p=2, dim=2, keepdim=True)
        norm_k = torch.norm(k, p=2, dim=2, keepdim=True)
        qh = q / norm_q
        kh = k / norm_k

        # compute dominator
        sum_k = kh.sum(dim=0)  # [H, D]
        D = torch.einsum("nhd,hd->nh", qh, sum_k)
        D = D.unsqueeze(-1)  # [N, H, 1]
        D = D + torch.ones_like(D) * N  # [N, H, 1]

        # compute numerator
        ctx = torch.einsum("nhd,nhe->hde", kh, v)
        agg = torch.einsum("nhd,hde->nhe", qh, ctx)  # [N, H, D]
        sum_v = v.sum(dim=0, keepdim=True)
        agg = agg + sum_v

        output = agg / D  # [N, H, D]
        final_output = output.mean(dim=1)

        return final_output


# LinearAttentionEncoder
class LinearAttentionEncoder(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        num_layers=1,
        num_heads=4,
        beta=0.5,
        dropout=0.5,
    ):
        super().__init__()
        self.fc = nn.Linear(in_channels, hidden_channels)
        self.bns = nn.ModuleList()
        self.bns.append(nn.LayerNorm(hidden_channels))
        self.attns = nn.ModuleList()
        for _ in range(num_layers):
            self.attns.append(
                LinearAttentionLayer(
                    hidden_channels,
                    hidden_channels,
                    num_heads=num_heads,
                )
            )
            self.bns.append(nn.LayerNorm(hidden_channels))

        self.dropout = dropout
        self.activation = nn.LeakyReLU(negative_slope=0.01)
        # self.activation = nn.ReLU()
        self.beta = beta

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()
        for fc in self.fcs:
            fc.reset_parameters()

    def forward(self, x):
        # input MLP layer
        x = self.fc(x)
        x = self.bns[0](x)
        x = self.activation(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # store previous residual
        prev_x = x

        for i, attn in enumerate(self.attns):
            # graph convolution with full attention aggregation
            x = attn(x, x, x)
            x = self.beta * x + (1 - self.beta) * prev_x
            x = self.bns[i + 1](x)
            x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            prev_x = x

        return x


class GNNWithLinearAttention(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        attn_num_layers=1,
        attn_num_heads=4,
        attn_dropout=0.5,
        gnn_num_layers=2,
        gnn_dropout=0.5,
        alpha = 0.8,
        beta = 0.5,
        aggegate = "add",
        use_orig_x = False
    ):
        super().__init__()
        self.attn = LinearAttentionEncoder(
            in_channels= in_channels,
            hidden_channels=hidden_channels,
            num_layers=attn_num_layers,
            num_heads=attn_num_heads,
            beta=beta,
            dropout=attn_dropout,
        )
        self.gnn = GraphEncoder(
            in_dim=in_channels,
            out_dim=hidden_channels,
            dropout=gnn_dropout,
            num_layers=gnn_num_layers,
        )
        self.alpha = alpha
        self.aggregate = aggegate
        self.use_orig_x = use_orig_x
        if aggegate == "add":
            self.fc = nn.Linear(hidden_channels, out_channels)
        elif aggegate == "concat":
            if use_orig_x:
                self.fc = nn.Linear(3 * hidden_channels, out_channels)
            else:
                self.fc = nn.Linear(2 * hidden_channels, out_channels)

    def forward(self, x, adj=None):
        if self.use_orig_x:
            x_orig = x
        attn_out = self.attn(x)
        gnn_out = self.gnn(x, adj)
        if self.aggregate == "add":
            if self.use_orig_x:
                out = self.alpha * gnn_out + (1 - self.alpha) * attn_out + x_orig
            else:
                out = self.alpha * gnn_out + (1 - self.alpha) * attn_out
        elif self.aggregate == "concat":
            if self.use_orig_x:
                out = torch.cat([attn_out, gnn_out, x_orig], dim=1)
            else:
                out = torch.cat([attn_out, gnn_out], dim=1)
        
        out = self.fc(out)
        return out


if __name__ == "__main__":

    in_channels, out_channels, num_heads = 8, 16, 4
    layer = LinearAttentionEncoder(in_channels, out_channels, num_heads)

    N = 10
    query = torch.randn(N, in_channels)

    output = layer(query)
    print("", output.shape)

    # expected: torch.Size([10, 16])
