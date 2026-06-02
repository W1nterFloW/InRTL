import sys

sys.path.append("./")
sys.path.append("../")
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttention(nn.Module):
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
        q = self.q_proj(query).reshape(-1, self.num_heads, self.out_channels)  # [N, H, D]
        k = self.k_proj(key).reshape(-1, self.num_heads, self.out_channels)  # [N, H, D]
        v = self.v_proj(value).reshape(-1, self.num_heads, self.out_channels)  # [N, H, D]

        # compute dot product attention (QK^T)
        qk_dot = torch.einsum('nhd,nhd->nh', q, k)  # [N, H]

        # Scale the dot product by sqrt(d_k)
        scale_factor = torch.sqrt(torch.tensor(self.out_channels, dtype=torch.float32))
        qk_dot_scaled = qk_dot / scale_factor  # [N, H]

        # Apply softmax to get attention weights
        attention_weights = F.softmax(qk_dot_scaled, dim=-1)  # [N, H]

        # Compute weighted sum of values
        output = torch.einsum('nhd,nh->nd', v, attention_weights)  # [N, D]
        
        return output


class LinearAttentionLayerWithKthOrder(nn.Module):
    def __init__(self, in_channels, out_channels, num_heads, order=2):
        super().__init__()
        self.q_proj = nn.Linear(in_channels, out_channels * num_heads)
        self.k_proj = nn.Linear(in_channels, out_channels * num_heads)
        self.v_proj = nn.Linear(in_channels, out_channels * num_heads)

        self.out_channels = out_channels
        self.num_heads = num_heads
        self.order = order  # Control the order you want to expand to

    def reset_parameters(self):
        self.q_proj.reset_parameters()
        self.k_proj.reset_parameters()
        self.v_proj.reset_parameters()

    def forward(self, query, key, value):
        N = query.shape[0]
        H, D = self.num_heads, self.out_channels
        
        # feature projection
        q = self.q_proj(query).reshape(-1, self.num_heads, self.out_channels)  # [N, H, D]
        k = self.k_proj(key).reshape(-1, self.num_heads, self.out_channels)  # [N, H, D]
        v = self.v_proj(value).reshape(-1, self.num_heads, self.out_channels)  # [N, H, D]

        # compute dot product attention (QK^T)
        qk_dot = torch.einsum('nhd,nhd->nh', q, k)  # [N, H]

        # Apply Taylor expansion based on the specified order
        qk_exp = torch.ones_like(qk_dot)  # Initialize with ones (zero-order term)
        for i in range(1, self.order + 1):
            qk_exp += (qk_dot ** i) / torch.tensor(math.factorial(i))

        # Compute the attention weights using the Taylor expansion
        sum_qk_exp = qk_exp.sum(dim=-1, keepdim=True)  # [N, 1]
        
        # Normalize attention weights
        attention_weights = qk_exp / sum_qk_exp  # [N, H]
        
        # Compute weighted sum of values
        output = torch.einsum('nhd,nh->nd', v, attention_weights)  # [N, D]
        
        return output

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
        for attn in self.attns:
            attn.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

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


if __name__ == "__main__":

    in_channels, out_channels, num_heads = 8, 16, 4
    layer = LinearAttentionEncoder(in_channels, out_channels, num_heads)

    N = 10
    query = torch.randn(N, in_channels)

    output = layer(query)
    print("output_shape:", output.shape)
    # expected: torch.Size([10, 16])
    q = torch.rand(2, 3, 4)
    print(q)
    norm_q = torch.norm(q, p=2, dim=2, keepdim=True)
    print(norm_q)
