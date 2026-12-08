"""EXP-M2 학습 — 랜덤 깊이 + 스텝별 균일 손실."""
import numpy as np, torch, torch.nn as nn, argparse, os
from model_morpho import MorphoReasoner

ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int, default=8000)
ap.add_argument('--batch', type=int, default=64)
args = ap.parse_args()
os.makedirs('ckpt_m2', exist_ok=True)
dev = 'cuda'
d = np.load('morpho2_data.npz')
X = torch.tensor(d['train_X'], device=dev); Y = torch.tensor(d['train_Y'], device=dev)
Xi = torch.tensor(d['iid_X'], device=dev); Yi = torch.tensor(d['iid_Y'], device=dev)
N_OUT = len(d['vocab'])
model = MorphoReasoner(n_pos=13, n_in=29, n_out=N_OUT).to(dev)
print(f"params {sum(p.numel() for p in model.parameters()):,} n_out {N_OUT}", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
lossf = nn.CrossEntropyLoss()
SLOT_POS = [9, 10, 11, 12]
n = len(X); best = 0.0
for step in range(args.steps):
    bi = torch.randint(0, n, (args.batch,), device=dev)
    bx, by = X[bi], Y[bi]
    depth = torch.randint(4, 17, (1,)).item()
    logits = model(bx, n_steps=depth)
    total = 0
    for lg in logits:
        sl = lg[:, SLOT_POS, :]
        total = total + lossf(sl.reshape(-1, sl.shape[-1]), by.reshape(-1))
    loss = total / depth
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    if (step+1) % 500 == 0:
        with torch.no_grad():
            lg = model(Xi, n_steps=8)[-1][:, SLOT_POS, :]
            acc = (lg.argmax(-1) == Yi).all(-1).float().mean().item()
            if acc >= best:
                best = acc
                torch.save({'model': model.state_dict(), 'n_out': int(N_OUT)}, 'ckpt_m2/best.pt')
        print(f"step {step+1} loss {loss.item():.4f} iid8 {acc:.3f}", flush=True)
torch.save({'model': model.state_dict(), 'n_out': int(N_OUT)}, 'ckpt_m2/final.pt')
print("DONE", flush=True)
