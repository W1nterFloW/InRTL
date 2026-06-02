import torch

import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super(MultiHeadAttention, self).__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        B, L, _ = query.size()
        q = self.q_proj(query).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, -1, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, L, self.embed_dim)
        output = self.out_proj(attn_output)
        return output

class EncoderLayer(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, q, k, v, src_mask=None):
        src = q
        attn_output = self.self_attn(q, k, v, src_mask)
        src = self.norm1(src + attn_output)
        ff_output = self.ff(src)
        src = self.norm2(src + ff_output)
        return src

import torch
import torch.nn as nn

class SGFormerMultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0, eps=1e-6):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.eps = eps
        

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.beta = nn.Parameter(torch.ones(num_heads))

    def forward(self, query, key, value, mask=None):
        # print("query.shape:", query.shape)
        # print("key.shape:", key.shape)
        # exit(0)
        B, L, _ = query.shape
        _, S, _ = key.shape
        h, d_h = self.num_heads, self.head_dim


        Q = self.q_proj(query).view(B, L, h, d_h).transpose(1, 2)  # [B,h,L,d_h]
        K = self.k_proj(key).view(B, S, h, d_h).transpose(1, 2)    # [B,h,S,d_h]
        V = self.v_proj(value).view(B, S, h, d_h).transpose(1, 2)  # [B,h,S,d_h]


        norm_Q = Q.norm(dim=(2,3), keepdim=True).clamp_min(self.eps)
        print(Q.shape)
        print(norm_Q.shape)
        print("norm_Q:", norm_Q)
        exit(0)
        norm_K = K.norm(dim=(2,3), keepdim=True).clamp_min(self.eps)
        Qh = Q / norm_Q    # [B,h,L,d_h]
        Kh = K / norm_K    # [B,h,S,d_h]


        # sum_k: [B,h,1,d_h]
        sum_k = Kh.sum(dim=2, keepdim=True)

        Diag = 1 + (Qh * sum_k).sum(dim=3, keepdim=True) / L
        D_inv = 1.0 / Diag

        # ctx = Qh^T @ V → [B,h,d_h,d_h]
        ctx = torch.matmul(Kh.transpose(-2,-1), V)
        # agg = Qh @ ctx → [B,h,L,d_h]
        agg = torch.matmul(Qh, ctx)

        print("agg.shape:", agg.shape)
        print("V.shape:", V.shape)
        A = agg / L    # [B,h,L,d_h]


        β = self.beta.view(1, h, 1, 1)
        Zh = β * D_inv * A
        Zh = self.dropout(Zh)


        Z = Zh.transpose(1, 2).contiguous().view(B, L, self.embed_dim)
        return self.out_proj(Z)


class LinearAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0, eps=1e-6):
        super().__init__()
        self.embed_dim = embed_dim
        self.eps = eps
        

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)


    def forward(self, query, key, value, mask=None):
        B, N1, _ = query.shape
        _, N2, _ = key.shape


        Q = self.q_proj(query)
        K = self.k_proj(key)
        V = self.v_proj(value)


        norm_Q = torch.norm(Q, p='fro')
        norm_K = torch.norm(K, p='fro')


        Qh = Q / norm_Q    # [B,h,L,d_h]
        Kh = K / norm_K    # [B,h,S,d_h]

 


        # sum_k: [B,N2,1]
        sum_k = Kh.sum(dim=1, keepdim=True).transpose(1, 2)  # [B,N2,1]



        Diag = 1 + (Qh @ sum_k) / N2
        D_inv = 1.0 / Diag

        # ctx = Qh^T @ V → [B,h,d_h,d_h]
        ctx = torch.matmul(Kh.transpose(-2,-1), V)
        # agg = Qh @ ctx → [B,h,L,d_h]
        agg = torch.matmul(Qh, ctx)

        sum_V = V.sum(dim=1, keepdim=True)
        agg = agg + sum_V

        A = agg / N2    # [B,h,L,d_h]


        Zh = D_inv * A
        Zh = self.dropout(Zh)


        return self.out_proj(Zh)


class EncoderLayer3(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super(EncoderLayer3, self).__init__()
        self.self_attn = LinearAttention(embed_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, q, k, v, src_mask=None):
        src = q
        attn_output = self.self_attn(q, k, v, src_mask)
        src = self.norm1(src + attn_output)
        ff_output = self.ff(src)
        src = self.norm2(src + ff_output)
        return src

class Encoder(nn.Module):
    def __init__(self, num_layers, embed_dim, num_heads, ff_dim, dropout=0.1):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, src, mask=None):
        output = src
        for layer in self.layers:
            output = layer(output, output, output, mask)
        return output

class Encoder2(nn.Module):
    def __init__(self, num_layers, embed_dim, num_heads, ff_dim, dropout=0.5):
        super(Encoder2, self).__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, query, key, value, mask=None):
        
        for layer in self.layers:
            query = layer(query, key, value, mask)
        return query

class Encoder3(nn.Module):
    def __init__(self, num_layers, embed_dim, num_heads, ff_dim, dropout=0.5):
        super(Encoder3, self).__init__()
        self.layers = nn.ModuleList([
            EncoderLayer3(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, query, key, value, mask=None):
        
        for layer in self.layers:
            query = layer(query, key, value, mask)
        return query

class ISAB(nn.Module):
    def __init__(self, embed_dim, num_heads, num_inducing_points, ff_dim, dropout=0.1):
        super(ISAB, self).__init__()
        self.I = nn.Parameter(torch.randn(1, num_inducing_points, embed_dim))
        self.mha1 = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.mha2 = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.ln3 = nn.LayerNorm(embed_dim)

    def forward(self, X, mask=None):
        B = X.size(0)
        I = self.I.expand(B, -1, -1)
        # print(I.shape)
        # print(X.shape)
        # exit(0)
        # Inducing points attend to input
        H = self.mha1(I, X, X, mask)
        H = self.ln1(I + H)
        # Input attends to inducing points
        O = self.mha2(X, H, H)
        O = self.ln2(X + O)
        O_ff = self.ff(O)
        O = self.ln3(O + O_ff)
        return O

class ISABEncoder(nn.Module):
    def __init__(self, num_layers, embed_dim, num_heads, num_inducing_points, ff_dim, dropout=0.1):
        super(ISABEncoder, self).__init__()
        self.layers = nn.ModuleList([
            ISAB(embed_dim, num_heads, num_inducing_points, ff_dim, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, x, mask=None):
        output = x
        for layer in self.layers:
            output = layer(output, mask)
        return output

if __name__ == "__main__":

    batch_size = 2
    seq_len = 5
    embed_dim = 16
    num_heads = 4


    query = torch.randn(1, 5, 16)
    key = torch.randn(1, 7, 16)
    value = torch.randn(1, 7, 16)


    mask = None


    mha = MultiHeadAttention(embed_dim, num_heads, dropout=0.1)


    output, attn_weights = mha(query, key, value, mask)

    print("Output shape:", output.shape)
    print("Attention weights shape:", attn_weights.shape)
