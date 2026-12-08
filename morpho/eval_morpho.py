"""EXP-M1 평가: 깊이-정확도 곡선 (IID vs 조합 홀드아웃)."""
import numpy as np, torch
from model_morpho import MorphoReasoner

dev = 'cuda'
d = np.load('morpho_data.npz')
model = MorphoReasoner().to(dev)
ck = torch.load('ckpt_morpho/best.pt', weights_only=False)
model.load_state_dict(ck['model']); model.eval()
SLOT_POS = [6, 7, 8, 9]

def acc_at_depth(X, Y, depth):
    Xt = torch.tensor(X, device=dev); Yt = torch.tensor(Y, device=dev)
    with torch.no_grad():
        logits = model(Xt, n_steps=depth)  # (depth,B,10,nout)
        out = []
        for si in range(depth):
            pred = logits[si][:, SLOT_POS, :].argmax(-1)
            out.append((pred == Yt).all(-1).float().mean().item())
    return out

print("depth | iid_exact | comp_exact")
print("  (스텝별 정확도 — 최종이 아니라 각 스텝에서의 답)")
for depth in (2, 4, 8, 16):
    ai = acc_at_depth(d['iid_X'], d['iid_Y'], depth)
    ac = acc_at_depth(d['comp_X'], d['comp_Y'], depth)
    print(f"--- depth {depth} ---")
    print("iid :", " ".join(f"{a:.2f}" for a in ai))
    print("comp:", " ".join(f"{a:.2f}" for a in ac))
