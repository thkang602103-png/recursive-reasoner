"""EXP-M3 데이터 + 충돌 검증."""
import numpy as np, random
from morpho2_gen import compose
from morpho3_gen import make_stems_var, surface_and_roles

def build():
    stems = make_stems_var(24)
    rng = random.Random(1)
    holdout_stems = set(rng.sample(stems, 5))
    rows = []
    for stem in stems:
        for person in (0,1,2,3):
            for number in (0,1):
                for case in (0,1,2,3,4,5):
                    feats = (person, number, 0, case, 0)
                    rows.append(('noun', stem, feats, compose(stem, *feats)))
        for person in (1,2,3):
            for number in (0,1):
                for tense in (1,2):
                    for evid in (0,1,2):
                        feats = (person, number, tense, 0, evid)
                        rows.append(('verb', stem, feats, compose(stem, *feats)))
    # 문자 인벤토리 스캔 + 최대 길이
    letters = set(); maxlen = 0
    for task, stem, feats, slots in rows:
        l, r = surface_and_roles(stem, slots)
        letters.update(l); maxlen = max(maxlen, len(l))
    letters = sorted(letters)
    print(f"letters {letters} maxlen {maxlen}")
    N_POS = maxlen  # 패딩 없이 꽉 채운 크기 — PAD로 나머지
    l2i = {c: i+1 for i, c in enumerate(letters)}  # 0은 PAD 입력
    n_in = len(letters) + 1
    # 충돌 검사 전체
    seen = {}; coll = 0
    for task, stem, feats, slots in rows:
        l, r = surface_and_roles(stem, slots)
        key = ''.join(l); sig = tuple(r)
        if key in seen and seen[key] != sig: coll += 1
        seen[key] = sig
    print(f"total {len(rows)} collisions {coll}")
    X = np.zeros((len(rows), N_POS), dtype=np.int64)
    Y = np.zeros((len(rows), N_POS), dtype=np.int64)  # 0=PAD 역할
    H = np.zeros(len(rows), dtype=bool)
    for i, (task, stem, feats, slots) in enumerate(rows):
        l, r = surface_and_roles(stem, slots)
        for j, c in enumerate(l):
            X[i, j] = l2i[c]; Y[i, j] = r[j]
        H[i] = (stem in holdout_stems) or \
               (task == 'verb' and feats[0] == 1 and feats[1] == 1 and feats[4] != 0)
    rng2 = np.random.RandomState(0)
    nonh = np.where(~H)[0]; rng2.shuffle(nonh)
    nt = int(len(nonh) * 0.15)
    np.savez('morpho3_data.npz',
        train_X=X[nonh[nt:]], train_Y=Y[nonh[nt:]],
        iid_X=X[nonh[:nt]], iid_Y=Y[nonh[:nt]],
        comp_X=X[H], comp_Y=Y[H],
        n_in=np.array([n_in]), n_pos=np.array([N_POS]))
    print(f"train {len(nonh)-nt} | iid {nt} | comp {H.sum()} | n_in {n_in} n_pos {N_POS}")

if __name__ == '__main__':
    build()
