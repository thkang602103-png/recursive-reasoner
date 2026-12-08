"""
M1 판정 측정: 깊이-퍼플렉서티 곡선 + 생성 샘플.

이것이 go/no-go 게이트의 판독기다:
  - 깊이를 1~16으로 바꿔가며 validation perplexity 측정
  - 단조 감소 = 재귀가 언어에서도 작동 (GO)
  - 평탄/악화 = 너비를 대체 못함 (NO-GO)

사용법:
  python eval_lm.py --ckpt checkpoints_lm/best.pt
  python eval_lm.py --ckpt checkpoints_lm/best.pt --generate 3
"""

import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F

from model_lm import RecursiveLM


@torch.no_grad()
def measure_ppl(model, data, device, n_steps, batch_size=32, n_batches=10):
    model.eval()
    losses = []
    rng = np.random.default_rng(1234)
    for _ in range(n_batches):
        idx = rng.integers(0, len(data), size=batch_size)
        seq = torch.tensor(data[idx].astype(np.int64), device=device)
        x, y = seq[:, :-1], seq[:, 1:]
        logits = model(x, n_steps=n_steps)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(loss.item())
    mean = sum(losses) / len(losses)
    return mean, math.exp(mean)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--step_list", type=int, nargs="+",
                    default=[1, 2, 3, 4, 6, 8, 10, 12, 16])
    ap.add_argument("--generate", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = RecursiveLM(cfg["vocab"], d_model=cfg["d_model"],
                        n_layers=cfg["n_layers"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"체크포인트 로드: step {ckpt['step']}")

    va = np.load("data_lm/val.npy", mmap_mode="r")

    print(f"\n재귀 깊이에 따른 validation perplexity")
    print(f"{'depth':>6} | {'val_loss':>8} | {'ppl':>8}")
    print("-" * 32)
    for ns in args.step_list:
        loss, ppl = measure_ppl(model, va, device, ns)
        print(f"{ns:>6} | {loss:>8.4f} | {ppl:>8.2f}", flush=True)

    if args.generate:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file("data_lm/tokenizer.json")
        print("\n【 생성 샘플 — depth 8 】")
        for i in range(args.generate):
            prompt = torch.tensor([tok.encode("Once upon a time").ids],
                                  dtype=torch.long, device=device)
            out = model.generate(prompt, n_steps=8, max_new=120)
            text = tok.decode(out[0].tolist())
            print(f"\n--- 샘플 {i + 1} ---")
            print(text)


if __name__ == "__main__":
    main()
