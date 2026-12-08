"""
평가 스크립트 — 재귀 깊이 실험.

핵심 연구 측정: 학습 때보다 추론 스텝을 늘리거나 줄이면 어떻게 되는가?
- 스텝을 늘렸을 때 정확도가 오르면: '사고를 오래하면 더 잘 푼다'
  -> 테스트타임 컴퓨트 스케일링의 증거 (연구의 핵심 주장)
- 스텝을 줄여도 유지되면: 커널이 이미 효율적
- 오히려 떨어지면: 루프가 불안정하거나 과적합된 깊이에 고정됨
  -> Phase 1/2 연구가 필요한 지점

사용법:
    python evaluate.py --ckpt checkpoints/best.pt --data data/xxx.npz \
        --step_list 1 2 4 8 16 24 32 48
"""

import argparse

import numpy as np
import torch

from model import RecursiveReasoner


@torch.no_grad()
def measure(model, puzzles, solutions, device, n_steps, batch_size=256):
    """주어진 재귀 스텝 수로 정확도 측정."""
    n = puzzles.shape[0]
    correct_cells = 0
    blank_cells = 0
    exact = 0
    for i in range(0, n, batch_size):
        p = torch.tensor(puzzles[i:i + batch_size], dtype=torch.long, device=device)
        s = torch.tensor(solutions[i:i + batch_size], dtype=torch.long, device=device)
        blank = p == 0
        logits = model(p, n_steps=n_steps)
        preds = logits[-1].argmax(dim=-1)
        correct_cells += ((preds == s) & blank).sum().item()
        blank_cells += blank.sum().item()
        exact += ((preds == s) | ~blank).all(dim=1).sum().item()
    return correct_cells / blank_cells, exact / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--step_list", type=int, nargs="+",
                    default=[1, 2, 4, 8, 12, 16, 24, 32, 48])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    model = RecursiveReasoner(
        d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"], n_steps=cfg["n_steps"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"체크포인트 로드: step {ckpt['step']}")

    data = np.load(args.data)
    te_p, te_s = data["test_puzzles"], data["test_solutions"]

    print(f"\n재귀 스텝 수에 따른 정확도 (학습 시 스텝: {cfg['n_steps']})")
    print(f"{'steps':>6} | {'cell_acc':>8} | {'puzzle_acc':>10}")
    print("-" * 36)
    for ns in args.step_list:
        cell_acc, puzzle_acc = measure(model, te_p, te_s, device, ns)
        print(f"{ns:>6} | {cell_acc:>8.3f} | {puzzle_acc:>10.3f}")


if __name__ == "__main__":
    main()
