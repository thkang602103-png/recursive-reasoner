"""데이터셋 생성: 입력 시퀀스 + 슬롯 정답, 조합 홀드아웃 분할.
입력 토큰 배치:
  feat person(1-4) number(5-6) tense(7-9) case(10-15) evid(16-18) | stem(19-38) | slots x4 = BLANK(39)
출력: 4개 슬롯 각각 SLOT_VOCAB 클래스."""
import numpy as np
from morpho_gen import NOUN_STEMS, VERB_STEMS, SLOT_VOCAB, V2I, gen_example

BLANK = 39
STEM_LIST = sorted(NOUN_STEMS) + sorted(VERB_STEMS)
STEM_TOK = {s: 19 + i for i, s in enumerate(STEM_LIST)}
N_INPUT_VOCAB = 40

def encode(task, stem, feats, slots):
    person, number, tense, case, evid = feats
    seq = [1 + person, 5 + number, 7 + tense, 10 + case, 16 + evid, STEM_TOK[stem],
           BLANK, BLANK, BLANK, BLANK]
    target = [V2I[s] for s in slots]
    return seq, target

def build():
    X, Y, META = [], [], []
    for stem in sorted(NOUN_STEMS):
        for person in (0, 1, 2, 3):
            for number in (0, 1):
                for case in (0, 1, 2, 3, 4, 5):
                    feats = (person, number, 0, case, 0)
                    slots = gen_example('noun', stem, feats)
                    holdout = stem in ('llama', 'runa', 'qosa') and case in (1, 2)
                    seq, tgt = encode('noun', stem, feats, slots)
                    X.append(seq); Y.append(tgt); META.append(('noun', stem, feats, holdout))
    for stem in sorted(VERB_STEMS):
        for person in (1, 2, 3):
            for number in (0, 1):
                for tense in (1, 2):
                    for evid in (0, 1, 2):
                        feats = (person, number, tense, 0, evid)
                        slots = gen_example('verb', stem, feats)
                        holdout = stem in ('riku', 'munay') and tense == 2
                        seq, tgt = encode('verb', stem, feats, slots)
                        X.append(seq); Y.append(tgt); META.append(('verb', stem, feats, holdout))
    X = np.array(X, dtype=np.int64); Y = np.array(Y, dtype=np.int64)
    holdout = np.array([m[3] for m in META], dtype=bool)
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(X))
    train_i = idx[~holdout[idx]]
    test_iid = idx[holdout[idx] == False][:200] if False else None
    # IID 테스트: 홀드아웃 아닌 것 중 15%, 조합 테스트: 홀드아웃 전부
    nonh = np.where(~holdout)[0]
    rng.shuffle(nonh)
    n_test = int(len(nonh) * 0.15)
    np.savez('morpho_data.npz',
        train_X=X[nonh[n_test:]], train_Y=Y[nonh[n_test:]],
        iid_X=X[nonh[:n_test]], iid_Y=Y[nonh[:n_test]],
        comp_X=X[holdout], comp_Y=Y[holdout])
    print(f"train {len(nonh)-n_test} | iid test {n_test} | compositional holdout {holdout.sum()}")

if __name__ == '__main__':
    build()
