"""형태 조합 데이터 생성기 — 케추아 명사/동사 굴절을 스도쿠형 슬롯 퍼즐로.
표현: 고정 길이 정수 시퀀스.
  pos 0-4: 특성 토큰 (인칭,수,시제,격,증거성)  pos 5: 어간  pos 6-9: 채울 접사 슬롯 4개
정답은 문법 규칙으로 프로그램 생성 — 무한, 무오염.
조합 일반화 측정: 특정 어간x접사 조합을 학습에서 홀드아웃."""

# ---- 어휘 인벤토리 ----
NOUN_STEMS = {  # (어간, 끝소리) — 동화 선택에 필요
    'ñaña': 'V', 'wasi': 'C', 'warmi': 'C', 'llama': 'V', 'runa': 'V', 'allqu': 'C',
    'misi': 'C', 'urqu': 'C', 'qosa': 'V', 'churi': 'C', 'ususi': 'C', 'mayu': 'V',
}
VERB_STEMS = {
    'watuku': 'V', 'mikhuna': 'V', 'riku': 'V', 'munay': 'C', 'rimay': 'C',
    'puñuy': 'C', 'ranti': 'C', 'qillqa': 'V',
}
# 슬롯별 인벤토리 (값 인덱스로 통합 인코딩)
SLOT_VOCAB = ['<blank>', '<none>',
    # slot1: 파생/대격표지 (동사) 또는 소유 (명사)
    '-wa', '-su', '-y', '-yki', '-n',
    # slot2: 시제/복수
    '-rqa', '-kuna',
    # slot3: 인칭종결 또는 격
    '-ni', '-nki', '-nn', '-nchik', '-nku', '-ta', '-pa', '-p', '-manta', '-pi', '-man',
    # slot4: 증거성
    '-mi', '-m', '-si', '-s',]
V2I = {v: i for i, v in enumerate(SLOT_VOCAB)}
N_VOCAB = len(SLOT_VOCAB)  # 출력 클래스 수

# 특성 인벤토리 (입력측) — 위치별로 별도 임베딩 공간을 쓰되 값을 정수 오프셋으로
FEAT = {
    'person': [0, 1, 2, 3],       # 0=없음(명사과제) 1=1인칭 2=2인칭 3=3인칭
    'number': [0, 1],             # 0=단수 1=복수
    'tense':  [0, 1, 2],          # 0=없음(명사) 1=현재 2=과거(-rqa)
    'case':   [0, 1, 2, 3, 4, 5], # 0=없음 1=-ta 2=-pa 3=-manta 4=-pi 5=-man
    'evid':   [0, 1, 2],          # 0=없음 1=직접(-mi) 2=간접(-si)
}
STEM_LIST = list(NOUN_STEMS) + list(VERB_STEMS)

def compose_noun(stem, number, case, person):
    """명사 조립: 어간+소유(3인칭 소유만 단순화)+복수+격. 정답 슬롯 반환."""
    slots = ['<none>'] * 4
    # slot1 소유: person 3=그의(-n), 나머지는 생략 과제 외 — 단순화: person이 1/2/3이면 소유 표지
    if person == 1: slots[0] = '-y'
    elif person == 2: slots[0] = '-yki'
    elif person == 3: slots[0] = '-n'
    # slot2 복수
    if number == 1: slots[1] = '-kuna'
    # slot3 격 — -pa는 모음종결 -pa/자음종결 -p로 동화
    if case == 1: slots[2] = '-ta'
    elif case == 2: slots[2] = '-pa' if NOUN_STEMS[stem] == 'V' else '-p'
    elif case == 3: slots[2] = '-manta'
    elif case == 4: slots[2] = '-pi'
    elif case == 5: slots[2] = '-man'
    return slots

def compose_verb(stem, person, tense, evid, number):
    """동사 조립: 어간+[시제-rqa]+인칭종결+증거성."""
    slots = ['<none>'] * 4
    # slot1: 과거 시제 표지 (파생 위치)
    if tense == 2: slots[1] = '-rqa'
    # slot2: 없음 (object marker는 v1에서 제외 — 복잡도 다이얼용 예비)
    # slot3: 인칭 종결
    ending = {1: '-ni', 2: '-nki', 3: '-nn'}.get(person, '-nn')
    if number == 1 and person == 1: ending = '-nchik'
    if number == 1 and person == 3: ending = '-nku'
    slots[2] = ending
    # slot4: 증거성 — 모음/자음 종결 동화: 종결이 -ni/-nki/-nchik(모음/자음 혼합)
    if evid == 1:
        slots[3] = '-mi' if ending in ('-ni', '-nki', '-nchik') else '-m'
    elif evid == 2:
        slots[3] = '-si' if ending in ('-ni', '-nki', '-nchik') else '-s'
    return slots

def gen_example(task, stem, feats):
    person, number, tense, case, evid = feats
    if task == 'noun':
        slots = compose_noun(stem, number, case, person)
    else:
        slots = compose_verb(stem, person, tense, evid, number)
    return slots

if __name__ == '__main__':
    # 검증: 규칙이 문법 치트시트와 맞는지 샘플 출력
    print(compose_noun('ñaña', 0, 1, 3))   # ñaña-n-ta 기대: slot1=-n slot3=-ta
    print(compose_verb('watuku', 3, 2, 0, 0))  # watuku-rqa-n: slot2=-rqa slot3=-nn
    print(compose_verb('watuku', 3, 1, 1, 0))  # watuku-n-mi → -nn이 자음종결이라 -m
