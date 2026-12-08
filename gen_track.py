"""
개체 추적(swap tracking) 과제 데이터 생성기.

형식:
  Alice has a ball. Bob has a book. Carol has a cup.
  Alice gives the ball to Bob. Carol gives the cup to Alice.
  Question: Who has the ball? Answer: Carol<|endoftext|>

M(교환 횟수)이 추론 깊이 다이얼. 정답 토큰 구간에만 손실을 걸 수 있게
마스크를 함께 저장한다.

산출물 (data_track/):
  train.npz / val.npz — ids (N, L) int64, mask (N, L) float32, n_swaps (N,)

사용법: python gen_track.py
"""

import os

import numpy as np
from tokenizers import Tokenizer

NAMES = ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry",
         "Ivy", "Jack", "Kate", "Leo", "Mia", "Noah", "Olivia", "Peter"]
OBJECTS = ["ball", "book", "cup", "key", "ring", "toy", "coin", "card",
           "apple", "flower", "pen", "hat"]
SEQ_LEN = 128


def gen_example(rng, n_people, n_swaps):
    people = list(rng.choice(NAMES, size=n_people, replace=False))
    objs = list(rng.choice(OBJECTS, size=n_people, replace=False))
    # 초기 소유: people[i]가 objs[i]를 가짐
    owner = {o: p for o, p in zip(objs, people)}

    intro = ". ".join(f"{p} has a {o}" for p, o in zip(people, objs)) + ". "
    events = []
    for _ in range(n_swaps):
        obj = objs[rng.integers(0, len(objs))]
        giver = owner[obj]
        others = [p for p in people if p != giver]
        receiver = others[rng.integers(0, len(others))]
        events.append(f"{giver} gives the {obj} to {receiver}")
        owner[obj] = receiver
    target = objs[rng.integers(0, len(objs))]
    answer = owner[target]

    text = intro + ". ".join(events) + ". "
    q_prefix = f"Question: Who has the {target}? Answer:"
    return text, q_prefix, answer


def encode_examples(rng, n_examples, max_swaps, tok, eot):
    rows, masks, swaps_list = [], [], []
    for _ in range(n_examples):
        n_swaps = int(rng.integers(1, max_swaps + 1))
        n_people = int(rng.integers(3, 5))
        text, q_prefix, answer = gen_example(rng, n_people, n_swaps)
        # BPE 경계 병합을 피하기 위해 구간별로 따로 인코딩 후 결합
        
        ids_text = tok.encode(text).ids
        ids_qp = tok.encode(q_prefix).ids
        ids_ans = tok.encode(" " + answer).ids + [eot]
        ids = ids_text + ids_qp + ids_ans
        # 마스크: 정답 이름 토큰 구간에만 손실
        ans_start = len(ids_text) + len(ids_qp)
        mask = [0.0] * len(ids)
        for i in range(ans_start, len(ids)):
            mask[i] = 1.0
        if len(ids) > SEQ_LEN:
            continue  # 드물게 길면 버림
        pad = SEQ_LEN - len(ids)
        rows.append(ids + [eot] * pad)
        masks.append(mask + [0.0] * pad)
        swaps_list.append(n_swaps)
    return (np.array(rows, dtype=np.int64), np.array(masks, dtype=np.float32),
            np.array(swaps_list, dtype=np.int64))


def main():
    os.makedirs("data_track", exist_ok=True)
    tok = Tokenizer.from_file("data_lm/tokenizer.json")
    eot = tok.token_to_id("<|endoftext|>")

    rng = np.random.default_rng(42)
    print("train 생성 중...")
    tr_ids, tr_mask, tr_sw = encode_examples(rng, 30_000, 8, tok, eot)
    rng = np.random.default_rng(123)
    print("val 생성 중...")
    va_ids, va_mask, va_sw = encode_examples(rng, 2_000, 8, tok, eot)

    np.savez("data_track/train.npz", ids=tr_ids, mask=tr_mask, n_swaps=tr_sw)
    np.savez("data_track/val.npz", ids=va_ids, mask=va_mask, n_swaps=va_sw)
    print(f"완료: train {len(tr_ids)}개 / val {len(va_ids)}개")

    # 샘플 출력
    ex_text, ex_qp, ex_ans = gen_example(np.random.default_rng(0), 3, 4)
    print("\n샘플:")
    print(ex_text + ex_qp + " " + ex_ans)


if __name__ == "__main__":
    main()
