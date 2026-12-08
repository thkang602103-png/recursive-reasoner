"""EXP-M3: 파싱 방향 — 표면형 문자열 → 위치별 역할 라벨.
어간 가변 길이(CV/CVCV/CVCVCV)로 분할 모호성 창출:
  'pakana' = pa+kana? paka+na? pakana? → 올바른 해소는 접사열 전체의 일관성으로만 가능.
조화 규칙은 M2와 동일(지배-피지배)."""
import random
from morpho2_gen import compose, POSS, NUMT, CASE, END, EVID

CONS = 'ptkmnslr'
def make_stems_var(n=24, seed=0):
    rng = random.Random(seed)
    stems = set()
    while len(stems) < n:
        L = rng.choice([2, 4, 4, 6])   # CV, CVCV, CVCVCV — 4가 흔하게
        s = ''.join((rng.choice(CONS) if i % 2 == 0 else rng.choice('ae')) for i in range(L))
        stems.add(s)
    return sorted(stems)

def surface_and_roles(stem, slots):
    """표면형 + 위치별 역할 라벨 반환.
    역할: 1=stem, 2=slot0, 3=slot1, 4=slot2, 5=slot3 (0=PAD는 패딩시)"""
    letters = list(stem); roles = [1] * len(stem)
    for si, s in enumerate(slots):
        if s != '<none>':
            letters += list(s)
            roles += [2 + si] * len(s)
    return letters, roles

if __name__ == '__main__':
    st = make_stems_var()
    print("stems sample:", st[:8], "lens:", sorted({len(s) for s in st}))
    # 모호성 시연: 'na'로 끝나는 어간 + na 접사 조합
    for stem in ('paka', 'pa', 'pakana' if 'pakana' in st else st[0]):
        slots = compose(stem, 3, 1, 0, 1, 0)
        l, r = surface_and_roles(stem, slots)
        print(stem, slots, '->', ''.join(l), r)
    # 충돌 검사: 같은 표면형이 다른 파싱으로 생성되는가
    seen = {}
    coll = 0
    test_stems = st[:12]
    for stem in test_stems:
        for person in (0,3):
            for number in (0,1):
                for case in (0,1):
                    slots = compose(stem, person, number, 0, case, 0)
                    surf, _r = surface_and_roles(stem, slots)
                    key = ''.join(surf)
                    sig = (stem, tuple(slots))
                    if key in seen and seen[key] != sig:
                        coll += 1
                        if coll < 4: print("COLLISION:", key, seen[key], "vs", sig)
                    seen[key] = sig
    print(f"collisions in sample: {coll}")
