"""
재귀 추론 커널 (Recursive Reasoning Kernel) — 이 프로젝트의 핵심 연구 대상.

일반 트랜스포머와의 차이:
- 일반 트랜스포머: 서로 다른 가중치를 가진 층을 N개 쌓는다.
  -> 깊이 = 메모리. 층을 늘리면 파라미터가 늘어난다.
- 이 모델: 가중치를 '공유'하는 블록 하나를 루프처럼 반복 실행한다.
  -> 깊이 = 계산 시간. 메모리는 그대로인 채 사고를 깊게 할 수 있다.

이것이 "4GB에서 제미나이급" 목표의 첫 번째 기둥이다.
파라미터 수는 고정된 채 추론(recursion) 스텝을 늘리면
실질적인 계산 깊이가 깊어지는지를 실험으로 검증한다.
"""

import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    """표준 pre-norm 트랜스포머 블록 (self-attention + MLP)."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                          batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class RecursiveReasoner(nn.Module):
    """
    구조:
        입력 퍼즐 -> 토큰 임베딩 + 위치 임베딩 (x)
        잠재 상태 z를 학습된 초기값으로 시작
        n_steps회 반복:
            z에 입력을 주입 (매 스텝 입력을 '다시 봄')
            공유 트랜스포머 블록들을 통과
            그때그때의 z에서 답을 예측 -> 스텝별 로짓 기록

    스텝별 로짓을 전부 반환하는 이유:
        1) 학습 시 매 스텝에 손실을 걸어 깊은 재귀에서도 기울기가 잘 흐르게 함
        2) 평가 시 '몇 스텝에서 정답에 도달하는가'를 측정 — 핵심 연구 데이터
    """

    def __init__(self, n_cells=81, d_model=256, n_heads=4, d_ff=None,
                 n_layers=2, n_steps=16):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model
        self.n_cells = n_cells
        self.d_model = d_model
        self.n_steps = n_steps

        # 입력: 숫자 0~9 (0은 빈칸). 출력: 정답 숫자 1~9.
        self.embed = nn.Embedding(10, d_model)
        self.pos = nn.Embedding(n_cells, d_model)

        # 잠재 상태의 초기값 (학습되는 파라미터)
        self.z_init = nn.Parameter(torch.zeros(1, 1, d_model))

        # 재귀 시 반복 실행되는 공유 블록들 (이것이 '커널')
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )

        self.norm_out = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 10)  # 숫자 1~9를 예측 (인덱스 1~9 사용)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x, n_steps=None):
        """
        x: (B, 81) 정수 텐서 — 퍼즐 (0=빈칸, 1~9=주어진 숫자)
        반환: (n_steps, B, 81, 10) — 스텝별 예측 로짓
        """
        if n_steps is None:
            n_steps = self.n_steps

        B = x.shape[0]
        pos_ids = torch.arange(self.n_cells, device=x.device)

        x_emb = self.embed(x) + self.pos(pos_ids)  # (B, 81, d)
        z = self.z_init.expand(B, self.n_cells, -1)  # (B, 81, d)

        all_logits = []
        for _ in range(n_steps):
            # 입력 주입: 잠재 상태가 매 스텝 퍼즐 정보를 다시 참조하게 함
            h = z + x_emb
            for blk in self.blocks:
                h = blk(h)
            z = h
            logits = self.head(self.norm_out(z))
            all_logits.append(logits)

        return torch.stack(all_logits)  # (n_steps, B, 81, 10)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
