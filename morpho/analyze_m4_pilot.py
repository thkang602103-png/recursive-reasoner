"""M4 예비 검정 (무학습): 기존 M3 모델에서 채워진 슬롯 수별 깊이 곡선.
예측: 슬롯 많을수록(사슬 길수록) 포화 깊이가 늦음."""
import numpy as np, torch
from model_morpho import MorphoReasoner

dev = 'cuda'
d = np.load('morpho3_data.npz')
n_in = int(d['n_in'][0]); n_pos = int(d['n_pos'][0])
ck = torch.load('ckpt_m3/best.pt', weights_only=False)
model = MorphoReasoner(n_pos=n_pos, n_in=n_in, n_out=6).to(dev)
model.load_state_dict(ck['model']); model.eval()

Xc = torch.tensor(d['comp_X'], device=dev); Yc = torch.tensor(d['comp_Y'], device=dev)
# 채워진 슬롯 수 = 역할 라벨 2-5 중 등장 종류 수
Ynp = d['comp_Y']
n_filled = np.array([len(set(row) & {2,3,4,5}) for row in Ynp])
with torch.no_grad():
    logits = model(Xc, n_steps=16)
print("filled-slots | n | exact by depth 1-16")
for grp in sorted(set(n_filled)):
    idx = np.where(n_filled == grp)[0]
    if len(idx) < 20: continue
    sub = Yc[idx]
    row = []
    for si in range(16):
        pred = logits[si][idx].argmax(-1)
        row.append((pred == sub).all(-1).float().mean().item())
    print(f"slots={grp} n={len(idx)}: " + ' '.join(f"{v:.2f}" for v in row))
# 포화 깊이 자동 판정: 최종값의 95%에 처음 도달하는 깊이
print()
print("saturation depth (95% of final):")
for grp in sorted(set(n_filled)):
    idx = np.where(n_filled == grp)[0]
    if len(idx) < 20: continue
    sub = Yc[idx]
    vals = []
    for si in range(16):
        pred = logits[si][idx].argmax(-1)
        vals.append((pred == sub).all(-1).float().mean().item())
    final = vals[-1]
    sat = next((i+1 for i, v in enumerate(vals) if v >= 0.95 * final), 16) if final > 0 else 0
    print(f"slots={grp}: saturation at depth {sat} (final {final:.2f})")
