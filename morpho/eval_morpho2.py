"""EXP-M2 평가: 깊이별 정확도 — 전체 exact + 슬롯별 해소 순서.
예측: 조화 사슬이 깊이를 강제하면 얕은 깊이에서 후반 슬롯부터 틀림."""
import numpy as np, torch, sys
from model_morpho import MorphoReasoner

dev = 'cuda'
d = np.load('morpho2_data.npz')
N_OUT = len(d['vocab'])
ck = torch.load(sys.argv[1] if len(sys.argv) > 1 else 'ckpt_m2/best.pt', weights_only=False)
model = MorphoReasoner(n_pos=13, n_in=29, n_out=N_OUT).to(dev)
model.load_state_dict(ck['model']); model.eval()
SLOT_POS = [9, 10, 11, 12]

def curve(X, Y, depth=16):
    Xt = torch.tensor(X, device=dev); Yt = torch.tensor(Y, device=dev)
    with torch.no_grad():
        logits = model(Xt, n_steps=depth)
    exact, per_slot = [], []
    for si in range(depth):
        pred = logits[si][:, SLOT_POS, :].argmax(-1)
        exact.append((pred == Yt).all(-1).float().mean().item())
        per_slot.append([(pred[:, k] == Yt[:, k]).float().mean().item() for k in range(4)])
    return exact, per_slot

for name in ('iid', 'comp'):
    e, ps = curve(d[f'{name}_X'], d[f'{name}_Y'])
    print(f"== {name} exact match by depth ==")
    print(' '.join(f"{v:.2f}" for v in e))
    print(f"== {name} per-slot accuracy at depth 1/2/4/8/16 ==")
    for si in (0, 1, 3, 7, 15):
        print(f"depth{si+1:>2}: " + ' '.join(f"slot{k}={ps[si][k]:.2f}" for k in range(4)))
