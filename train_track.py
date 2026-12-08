"""
개체 추적 과제 학습 — EXP-013.

train_lm.py와 같은 뼈대, 차이점:
  - 손실은 정답 토큰 구간에만 (mask 사용)
  - 평가는 perplexity가 아니라 '정답 정확도'

사용법: python train_track.py --steps 8000
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from model_lm import RecursiveLM


def get_batch(data, batch_size, rng, device):
    idx = rng.integers(0, len(data["ids"]), size=batch_size)
    ids = torch.tensor(data["ids"][idx], device=device)
    mask = torch.tensor(data["mask"][idx], device=device)
    return ids, mask


def masked_loss(logits, ids, mask):
    """정답 구간(mask=1)에만 cross entropy."""
    x = ids[:, :-1]
    y = ids[:, 1:]
    m = mask[:, 1:]
    logits = logits[:, : x.shape[1]]
    losses = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
    m = m.reshape(-1)
    return (losses * m).sum() / m.sum().clamp(min=1)


@torch.no_grad()
def eval_acc(model, data, device, n_steps, batch_size=64, n_batches=8):
    """정답 이름 첫 토큰의 argmax 일치율 (빠른 근사 평가)."""
    model.eval()
    rng = np.random.default_rng(999)
    correct, total = 0, 0
    for _ in range(n_batches):
        idx = rng.integers(0, len(data["ids"]), size=batch_size)
        ids = torch.tensor(data["ids"][idx], device=device)
        mask = torch.tensor(data["mask"][idx], device=device)
        x = ids[:, :-1]
        y = ids[:, 1:]
        m = mask[:, 1:]
        logits = model(x, n_steps=n_steps)
        preds = logits.argmax(dim=-1)
        hit = ((preds == y) & (m > 0)).sum().item()
        tot = (m > 0).sum().item()
        correct += hit
        total += tot
    model.train()
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--min_depth", type=int, default=1)
    ap.add_argument("--max_depth", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", type=str, default="checkpoints_track")
    ap.add_argument("--eval_every", type=int, default=1000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    tr = np.load("data_track/train.npz")
    va = np.load("data_track/val.npz")

    model = RecursiveLM(4096, d_model=256, n_layers=2).to(device)
    print(f"파라미터: {sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1,
                            betas=(0.9, 0.95))

    import math
    def lr_at(step):
        warm = 300
        if step < warm:
            return args.lr * step / warm
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))

    os.makedirs(args.out, exist_ok=True)
    best = 0.0
    t0 = time.time()
    model.train()

    for step in range(1, args.steps + 1):
        depth = int(rng.integers(args.min_depth, args.max_depth + 1))
        ids, mask = get_batch(tr, args.batch_size, rng, device)

        all_logits = model(ids[:, :-1], n_steps=depth, return_all=True)
        losses = [masked_loss(all_logits[d], ids, mask) for d in range(depth)]
        loss = torch.stack(losses).mean()

        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0:
            print(f"step {step:>6}/{args.steps} | loss {loss.item():.4f} | "
                  f"depth {depth} | {time.time() - t0:.0f}s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            acc = eval_acc(model, va, device, args.max_depth)
            print(f"  [평가] 정답 토큰 정확도 {acc:.3f} (depth {args.max_depth})", flush=True)
            state = {"model_state": model.state_dict(),
                     "config": {"vocab": 4096, "d_model": 256, "n_layers": 2},
                     "step": step}
            torch.save(state, os.path.join(args.out, "last.pt"))
            if acc > best:
                best = acc
                torch.save(state, os.path.join(args.out, "best.pt"))

    print(f"학습 완료. 최고 정확도: {best:.3f}")


if __name__ == "__main__":
    main()
