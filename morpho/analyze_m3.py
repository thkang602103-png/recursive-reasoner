"""comp 오류 분해: 미지 어간(원리적 불가결 가능) vs 미지 특성조합(기지 어간)."""
import numpy as np, torch, random
from model_morpho import MorphoReasoner
from morpho2_gen import compose
from morpho3_gen import make_stems_var

dev = 'cuda'
d = np.load('morpho3_data.npz')
n_in = int(d['n_in'][0]); n_pos = int(d['n_pos'][0])
ck = torch.load('ckpt_m3/best.pt', weights_only=False)
model = MorphoReasoner(n_pos=n_pos, n_in=n_in, n_out=6).to(dev)
model.load_state_dict(ck['model']); model.eval()

# comp 행의 유형 라벨 재구성 — build와 동일 순서
stems = make_stems_var(24)
rng = random.Random(1)
holdout_stems = set(rng.sample(stems, 5))
types = []
for stem in stems:
    for person in (0,1,2,3):
        for number in (0,1):
            for case in (0,1,2,3,4,5):
                feats = (person, number, 0, case, 0)
                if stem in holdout_stems: types.append('stem')
                else: types.append('none')
    for person in (1,2,3):
        for number in (0,1):
            for tense in (1,2):
                for evid in (0,1,2):
                    feats = (person, number, tense, 0, evid)
                    if stem in holdout_stems: types.append('stem')
                    elif feats[0]==1 and feats[1]==1 and feats[4]!=0: types.append('combo')
                    else: types.append('none')
types = [t for t in types if t != 'none']
print(f"comp breakdown: {len(types)} rows, stem-holdout {types.count('stem')}, combo-holdout {types.count('combo')}")

Xc = torch.tensor(d['comp_X'], device=dev); Yc = torch.tensor(d['comp_Y'], device=dev)
with torch.no_grad():
    logits = model(Xc, n_steps=16)
for grp in ('stem', 'combo'):
    idx = [i for i, t in enumerate(types) if t == grp]
    sub_Y = Yc[idx]
    print(f"== {grp} (n={len(idx)}) exact by depth ==")
    row = []
    for si in range(16):
        pred = logits[si][idx].argmax(-1)
        row.append((pred == sub_Y).all(-1).float().mean().item())
    print(' '.join(f"{v:.2f}" for v in row))
