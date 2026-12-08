"""EXP-M2 v2: 지배-피지배 모음조화 사슬 — 진짜 순차 의존.
규칙:
 - 피지배 접사: 입력 조화 h를 복사
 - 지배 접사: rqV(과거)는 무조건 'a', ncVk(1인칭복수 종결)는 무조건 'e' — 하류 h를 자기 것으로 교체
 - 슬롯 k의 표면형 = 앞쪽 채워진 슬롯들의 상태 전파 결과 → 순차 추론 강제
어간: CVCV 문자 4개로 입력 (pos 0-3), 특성 pos 4-8, 슬롯 pos 9-12."""
import numpy as np, random

CONS = 'ptkmnslr'
def make_stems(n=20, seed=0):
    rng = random.Random(seed)
    stems = set()
    while len(stems) < n:
        stems.add(rng.choice(CONS) + rng.choice('ae') + rng.choice(CONS) + rng.choice('ae'))
    return sorted(stems)

# 접사 정체성 인벤토리 — (base, 지배모음 or None)
POSS = {0: None, 1: ('yV', None), 2: ('kV', None), 3: ('nV', None)}
NUMT = {'pl': ('kVnV', None), 'past': ('rqV', 'a')}   # 과거는 지배적 'a'
CASE = {1: ('tV', None), 2: ('pV', None), 3: ('mVntV', None), 4: ('piV', None), 5: ('mVn', None)}
END  = {(1,0): ('nVi', None), (2,0): ('nkVi', None), (3,0): ('nVu', None),
        (1,1): ('ncVk', 'e'), (2,1): ('nkVc', None), (3,1): ('nkVu', None)}
EVID = {0: None, 1: ('mV', None), 2: ('sV', None)}
DOMINANT_OVERRIDE = {'rqV': 'a', 'ncVk': 'e'}

def harm(base, h):
    return base.replace('V', h)

def last_vowel(s):
    for ch in reversed(s):
        if ch in 'ae': return ch
    return None

def compose(stem, person, number, tense, case, evid):
    """반환: 4슬롯 표면형. 사슬: h는 어간 마지막 모음에서 시작,
    각 접사: 지배적이면 자기 모음으로 출력+덮어씀, 피지배면 h 복사."""
    is_noun = tense == 0
    h = stem[-1]
    out = []
    def place(entry):
        nonlocal h
        if entry is None:
            out.append('<none>'); return
        base, dom = entry
        use = dom if dom else h          # 지배적이면 자기 모음, 아니면 사슬 모음
        surf = harm(base, use)
        out.append(surf)
        lv = last_vowel(surf)
        if lv: h = lv                    # 출력 모음이 하류 시드 — 지배는 여기서 덮어씀
    if is_noun:
        place(POSS.get(person))
        place(NUMT['pl'] if number == 1 else None)
        place(CASE.get(case))
    else:
        place(NUMT['past'] if tense == 2 else None)
        place(None)
        place(END.get((person, number)))
    place(EVID.get(evid) if not is_noun else EVID.get(evid))
    return out

def surface(stem, slots):
    return stem + ''.join(s for s in slots if s != '<none>')

if __name__ == '__main__':
    for st in ('paka', 'teke'):
        print(st, compose(st, 3, 1, 0, 1, 0))   # 명사: 소유+복수+격 사슬
        print(st, compose(st, 1, 0, 2, 0, 1))   # 동사: 과거(지배a)+1인칭+증거
        print(st, compose(st, 1, 1, 2, 0, 2))   # 과거 지배 vs ncVk 지배 경쟁
