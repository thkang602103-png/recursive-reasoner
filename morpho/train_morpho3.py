"""EXP-M3 학습: 파싱 — 랜덤 깊이 + 스텝별 균일 손실."""
import numpy as np, torch, torch.nn as nn, os
from model_morpho import MorphoReasoner

os.makedirs('ckpt_m3', exist_ok=True)
dev = 'cuda'
d = np.load('morpho3_data.npz')
n_in = int(d['n_in'][0]); n_pos = int(d['n_pos'][0])
X = torch.tensor(d['train_X'], device=dev); Y = torch.tensor(d['train_Y'], device=dev)
Xi = torch.tensor(d['iid_X'], device=dev); Yi = torch.tensor(d['iid_Y'], device=dev)
model = MorphoReasoner(n_pos=n_pos, n_in=n_in, n_out=6).to(dev)
print(f"params {sum(p.numel() for p in model.parameters()):,}", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
steps = 8000
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
lossf = nn.CrossEntropyLoss()
n = len(X); best = 0.0
for step in range(steps):
    bi = torch.randint(0, n, (64,), device=dev)
    bx, by = X[bi], Y[bi]
    depth = torch.randint(4, 17, (1,)).item()
    logits = model(bx, n_steps=depth)
    total = 0
    for lg in logits:
        total = total + lossf(lg.reshape(-1, 6), by.reshape(-1))
    loss = total / depth
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    if (step+1) % 500 == 0:
        with torch.no_grad():
            lg = model(Xi, n_steps=8)[-1]
            acc = (lg.argmax(-1) == Yi).all(-1).float().mean().item()
            pos = (lg.argmax(-1) == Yi).float().mean().item()
            if acc >= best:
                best = acc
                torch.save({'model': model.state_dict()}, 'ckpt_m3/best.pt')
        print(f"step {step+1} loss {loss.item():.4f} exact8 {acc:.3f} posacc {pos:.3f}", flush=True)
torch.save({'model': model.state_dict()}, 'ckpt_m3/final.pt')
print("DONE", flush=True)
