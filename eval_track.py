"""
EXP-013 판정 측정: 재귀 깊이 × 교환 횟수(M) 분층 정확도.

H1의 예측: M이 클수록(추론이 깊을수록) 얕은 재귀는 붕괴하고
           깊은 재귀만 살아남는다 -> 최적 깊이가 M에 따라 이동.
정확도 기준: 정답 이름 토큰 전체 일치 (teacher-forced).

사용법: python eval_track.py --ckpt checkpoints_track/best.pt
"""

import argparse
from collections import defaultdict

import numpy as np
import torch

from model_lm import RecursiveLM


@torch.no_grad()
def measure(model, data, device, n_steps, batch_size=128):
    """깊이 n_steps로 M별 정확도 측정."""
    model.eval()
    ids = torch.tensor(data["ids"], device=device)
    mask = torch.tensor(data["mask"], device=device)
    swaps = data["n_swaps"]
    x, y, m = ids[:, :-1], ids[:, 1:], mask[:, 1:]

    correct = defaultdict(int)
    total = defaultdict(int)
    for i in range(0, len(ids), batch_size):
        xb, yb, mb = x[i:i + batch_size], y[i:i + batch_size], m[i:i + batch_size]
        swb = swaps[i:i + batch_size]
        logits = model(xb, n_steps=n_steps)
        preds = logits.argmax(dim=-1)
        # 정답 토큰 '전부' 맞아야 정답 처리
        all_hit = (((preds == yb) | (mb == 0)).all(dim=1)).cpu().numpy()
        has_ans = (mb.sum(dim=1) > 0).cpu().numpy()
        for j in range(len(xb)):
            if not has_ans[j]:
                continue
            m_key = int(swb[j])
            total[m_key] += 1
            correct[m_key] += int(all_hit[j])
    return {k: correct[k] / total[k] for k in sorted(total)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--step_list", type=int, nargs="+",
                    default=[1, 2, 3, 4, 6, 8, 12, 16])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = RecursiveLM(cfg["vocab"], d_model=cfg["d_model"],
                        n_layers=cfg["n_layers"]).to(device)
    model.load_state_dict(ckpt["model_state"])

    va = np.load("data_track/val.npz")
    ms = sorted(set(va["n_swaps"].tolist()))

    # 헤더
    print(f"\n재귀 깊이(행) × 교환 횟수 M(열) 정확도 표")
    header = "depth |" + "|".join(f" M={m} " for m in ms) + "| 전체"
    print(header)
    print("-" * len(header))
    for ns in args.step_list:
        accs = measure(model, va, device, ns)
        row = f"{ns:>5} |"
        vals = []
        for m in ms:
            a = accs.get(m, float("nan"))
            vals.append(a)
            row += f"{a:>5.2f}|"
        row += f"{np.mean(vals):>5.2f}"
        print(row, flush=True)


if __name__ == "__main__":
    main()
