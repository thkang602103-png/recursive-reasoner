"""형태 조합용 재귀 추론 커널 — RecursiveReasoner의 형태소 판."""
import torch
import torch.nn as nn

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
    def forward(self, x):
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x

class MorphoReasoner(nn.Module):
    """10개 위치: 특성5+어간1+슬롯4. 슬롯 위치에서만 출력."""
    def __init__(self, n_pos=10, n_in=40, n_out=24, d_model=256, n_heads=4, n_layers=2, n_steps=16):
        super().__init__()
        d_ff = 4 * d_model
        self.n_pos = n_pos; self.n_steps = n_steps
        self.embed = nn.Embedding(n_in, d_model)
        self.pos = nn.Embedding(n_pos, d_model)
        self.z_init = nn.Parameter(torch.zeros(1, 1, d_model))
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_out)
        for p in self.parameters():
            if p.dim() > 1: nn.init.xavier_uniform_(p)

    def forward(self, x, n_steps=None):
        if n_steps is None: n_steps = self.n_steps
        B = x.shape[0]
        pos_ids = torch.arange(self.n_pos, device=x.device)
        x_emb = self.embed(x) + self.pos(pos_ids)
        z = self.z_init.expand(B, self.n_pos, -1)
        all_logits = []
        for _ in range(n_steps):
            h = z + x_emb
            for blk in self.blocks: h = blk(h)
            z = h
            all_logits.append(self.head(self.norm_out(z)))
        return torch.stack(all_logits)  # (steps, B, pos, n_out)
