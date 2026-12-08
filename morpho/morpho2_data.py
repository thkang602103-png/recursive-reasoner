"""EXP-M2 데이터: 문자 인코딩 어간 + 특성 + 슬롯. 이중 홀드아웃."""
import numpy as np, random
from morpho2_gen import make_stems, compose

LETTER = {c: i for i, c in enumerate('aeptkmnslr')}  # 0-9
def enc_base(stem, feats):
    person, number, tense, case, evid = feats
    return [LETTER[c] for c in stem] + [10+person, 14+number, 16+tense, 19+case, 25+evid]
BLANK = 28
N_IN = 29
N_POS = 13
SLOT_POS = [9, 10, 11, 12]

def build():
    stems = make_stems(20)
    rng = random.Random(1)
    holdout_stems = set(rng.sample(stems, 4))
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
    # 출력 어휘를 데이터에서 수집 — 누락 방지
    vocab = sorted({s for r in rows for s in r[3]}, key=lambda x: (x != '<none>', x))
    v2i = {v: i for i, v in enumerate(vocab)}
    X, Y, H = [], [], []
    for task, stem, feats, slots in rows:
        holdout = (stem in holdout_stems) or \
                  (task == 'verb' and feats[0] == 1 and feats[1] == 1 and feats[4] != 0)
        seq = enc_base(stem, feats) + [BLANK]*4
        X.append(seq); Y.append([v2i[s] for s in slots]); H.append(holdout)
    X = np.array(X); Y = np.array(Y); H = np.array(H)
    rng2 = np.random.RandomState(0)
    nonh = np.where(~H)[0]; rng2.shuffle(nonh)
    nt = int(len(nonh)*0.15)
    np.savez('morpho2_data.npz',
        train_X=X[nonh[nt:]], train_Y=Y[nonh[nt:]],
        iid_X=X[nonh[:nt]], iid_Y=Y[nonh[:nt]],
        comp_X=X[H], comp_Y=Y[H],
        vocab=np.array(vocab))
    print(f"vocab {len(vocab)} | train {len(nonh)-nt} | iid {nt} | comp {H.sum()} | holdout stems {sorted(holdout_stems)}")

if __name__ == '__main__':
    build()
