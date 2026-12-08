"""EXP-M3 평가: 깊이별 exact/위치별 정확도.
핵심 예측: 파싱의 순환 제약이 실재하면 얕은 깊이에서 모호 위치가 틀리고 깊이 증가로 해소."""
import numpy as np, torch, sys
from model_morpho import MorphoReasoner

dev = 'cuda'
d = np.load('morpho3_data.npz')
n_in = int(d['n_in'][0]); n_pos = int(d['n_pos'][0])
ck = torch.load(sys.argv[1] if len(sys.argv) > 1 else 'ckpt_m3/best.pt', weights_only=False)
model = MorphoReasoner(n_pos=n_pos, n_in=n_in, n_out=6).to(dev)
model.load_state_dict(ck['model']); model.eval()

def curve(X, Y, depth=16):
    Xt = torch.tensor(X, device=dev); Yt = torch.tensor(Y, device=dev)
    with torch.no_grad():
        logits = model(Xt, n_steps=depth)
    exact, posacc = [], []
    for si in range(depth):
        pred = logits[si].argmax(-1)
        exact.append((pred == Yt).all(-1).float().mean().item())
        posacc.append((pred == Yt).float().mean().item())
    return exact, posacc

for name in ('iid', 'comp'):
    e, p = curve(d[f'{name}_X'], d[f'{name}_Y'])
    print(f"== {name}: exact parse by depth 1-16 ==")
    print(' '.join(f"{v:.2f}" for v in e))
    print(f"   per-position acc by depth:")
    print(' '.join(f"{v:.2f}" for v in p))

# 경계 근처 오류 집중도 — 깊이1 vs 깊이16의 오류 위치 프로파일 (comp)
Xt = torch.tensor(d['comp_X'], device=dev); Yt = torch.tensor(d['comp_Y'], device=dev)
with torch.no_grad():
    logits = model(Xt, n_steps=16)
for si in (0, 15):
    pred = logits[si].argmax(-1)
    err = (pred != Yt) & (Yt != 0)
    per_pos = err.float().mean(0).cpu().numpy()
    print(f"depth{si+1} comp error rate by position:")
    print(' '.join(f"{v:.2f}" for v in per_pos))
