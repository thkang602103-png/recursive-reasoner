"""
재귀 깊이 언어 모델 학습 — M1.

스도쿠 EXP-004와 같은 원리: 매 배치 깊이를 무작위로 뽑고,
모든 반복 단계에서 채점(deep supervision).

사용법:
  python train_lm.py --steps 15000                  # 본 학습
  python train_lm.py --steps 300 --smoke            # 스모크 테스트
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from model_lm import RecursiveLM


def get_batch(data, batch_size, rng, device):
    idx = rng.integers(0, len(data), size=batch_size)
    seq = torch.tensor(data[idx].astype(np.int64), device=device)
    return seq[:, :-1], seq[:, 1:]   # 입력, 정답(한 칸 시프트)


@torch.no_grad()
def evaluate(model, data, device, n_steps, batch_size=32, n_batches=10):
    """고정 깊이로 검증 손실/퍼플렉서티 측정 (마지막 반복 기준)."""
    model.eval()
    rng = np.random.default_rng(1234)
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(data, batch_size, rng, device)
        logits = model(x, n_steps=n_steps)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(loss.item())
    model.train()
    mean = sum(losses) / len(losses)
    return mean, math.exp(mean)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--min_depth", type=int, default=1)
    ap.add_argument("--max_depth", type=int, default=8)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", type=str, default="checkpoints_lm")
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    tr = np.load(os.path.join("data_lm", "train.npy"), mmap_mode="r")
    va = np.load(os.path.join("data_lm", "val.npy"), mmap_mode="r")
    print(f"train {len(tr)} seqs / val {len(va)} seqs")

    vocab = 4096
    model = RecursiveLM(vocab, d_model=args.d_model, n_layers=args.n_layers).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"파라미터: {n_params:,} ({n_params / 1e6:.2f}M)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1,
                            betas=(0.9, 0.95))

    def lr_at(step):
        warm = 300
        if step < warm:
            return args.lr * step / warm
        ratio = step / args.steps
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * ratio)))

    os.makedirs(args.out, exist_ok=True)
    best_val = float("inf")
    t0 = time.time()
    model.train()

    for step in range(1, args.steps + 1):
        depth = int(rng.integers(args.min_depth, args.max_depth + 1))
        x, y = get_batch(tr, args.batch_size, rng, device)

        all_logits = model(x, n_steps=depth, return_all=True)  # (D, B, T, V)
        # 매 반복 채점 — 깊이마다 정답은 동일(다음 토큰)
        losses = []
        for d in range(depth):
            lg = all_logits[d]
            losses.append(F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1)))
        loss = torch.stack(losses).mean()

        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0:
            print(f"step {step:>6}/{args.steps} | loss {loss.item():.4f} | "
                  f"depth {depth} | lr {lr_at(step):.2e} | {time.time() - t0:.0f}s",
                  flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            vl, vppl = evaluate(model, va, device, n_steps=args.max_depth)
            print(f"  [평가] val_loss {vl:.4f} | val_ppl {vppl:.2f} (depth {args.max_depth})",
                  flush=True)
            if vl < best_val:
                best_val = vl
                torch.save({
                    "model_state": model.state_dict(),
                    "config": {"vocab": vocab, "d_model": args.d_model,
                               "n_layers": args.n_layers},
                    "step": step,
                }, os.path.join(args.out, "best.pt"))
            torch.save({
                "model_state": model.state_dict(),
                "config": {"vocab": vocab, "d_model": args.d_model,
                           "n_layers": args.n_layers},
                "step": step,
            }, os.path.join(args.out, "last.pt"))

        if args.smoke and step >= args.steps:
            break

    print(f"학습 완료. 최고 val_loss: {best_val:.4f}")


if __name__ == "__main__":
    main()
