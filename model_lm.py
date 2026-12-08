"""
재귀 깊이 언어 모델 — M1 실험체.

스도쿠 RecursiveReasoner의 언어판:
  - 트랜스포머 블록 1조(2층)를 모든 깊이에서 공유 (가중치 재사용)
  - 깊이 = 실행 시간에 결정되는 루프 횟수. 메모리는 상수, 사고는 시간.
  - 매 반복마다 출력 헤드를 통과시켜 deep supervision 가능

구조:
  토큰/위치 임베딩 -> [prelude 1층] -> [공유 블록 2층] x n_steps -> [coda 1층] -> 헤드
  prelude/coda는 비재귀 부품이 최소한으로 필요하다는 선행 연구를 반영한 안전장치.
  파라미터 대부분은 여전히 공유 블록에 있음.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """표준 pre-norm 트랜스포머 디코더 층 (인과 마스크)."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.n_heads = n_heads

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, C // self.n_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # 각 (B, H, T, D)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).reshape(B, T, C)
        x = x + self.proj(att)
        x = x + self.mlp(self.ln2(x))
        return x


class RecursiveLM(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_heads=4, n_layers=2,
                 max_len=256, n_pre=1, n_coda=1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.pre = nn.ModuleList([Block(d_model, n_heads) for _ in range(n_pre)])
        self.blocks = nn.ModuleList([Block(d_model, n_heads) for _ in range(n_layers)])
        self.coda = nn.ModuleList([Block(d_model, n_heads) for _ in range(n_coda)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.embed.weight  # 가중치 묶음 (파라미터 절약)
        self.max_len = max_len

    def forward(self, idx, n_steps, return_all=False):
        B, T = idx.shape
        x = self.embed(idx) + self.pos.weight[:T][None, :, :]
        for blk in self.pre:
            x = blk(x)
        outs = []
        for _ in range(n_steps):
            for blk in self.blocks:
                x = blk(x)
            if return_all:
                h = x
                for blk in self.coda:
                    h = blk(h)
                outs.append(self.head(self.ln_f(h)))
        if return_all:
            return torch.stack(outs, dim=0)  # (steps, B, T, V)
        h = x
        for blk in self.coda:
            h = blk(h)
        return self.head(self.ln_f(h))

    @torch.no_grad()
    def generate(self, idx, n_steps, max_new, temperature=0.8, top_k=50):
        """고정 깊이로 자기회귀 생성."""
        for _ in range(max_new):
            ctx = idx[:, -self.max_len:]
            logits = self(ctx, n_steps=n_steps)[:, -1, :]
            logits = logits / temperature
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
