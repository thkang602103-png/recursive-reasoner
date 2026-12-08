"""
TinyStories 데이터 준비: 다운로드 -> BPE 토크나이저 학습 -> 토큰화 저장.

산출물 (data_lm/):
  tokenizer.json   — vocab 4096 BPE
  train.npy        — (N, 257) uint16  입력+정답 시퀀스 묶음
  val.npy          — (M, 257) uint16

사용법: python prep_lm_data.py
"""

import os

import numpy as np

SEQ_LEN = 256          # 입력 길이 (정답은 한 칸 시프트라 +1 필요)
VOCAB_SIZE = 4096
N_TRAIN_STORIES = 250_000
N_VAL_STORIES = 4_096
OUT = "data_lm"


def main():
    os.makedirs(OUT, exist_ok=True)
    from datasets import load_dataset
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

    print("TinyStories 다운로드 중 (처음이면 수백MB)...")
    ds = load_dataset("roneneldan/TinyStories")

    # --- 토크나이저 학습 (학습 데이터 일부로) ---
    tok_path = os.path.join(OUT, "tokenizer.json")
    if not os.path.exists(tok_path):
        print("BPE 토크나이저 학습 중...")
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE,
            special_tokens=["<|endoftext|>"],
            show_progress=True,
        )
        sample = (ds["train"][i]["text"] for i in range(50_000))
        tok.train_from_iterator(sample, trainer)
        tok.save(tok_path)
    tok = Tokenizer.from_file(tok_path)
    eot = tok.token_to_id("<|endoftext|>")
    print(f"토크나이저 준비 완료 (vocab {tok.get_vocab_size()})")

    def encode_split(split, n_stories, out_path):
        """이야기들을 토큰화해 이어붙인 뒤 (seq_len+1) 단위로 절단."""
        if os.path.exists(out_path):
            print(f"{out_path} 이미 존재 — 건너뜀")
            return
        print(f"{split} 토큰화 중 ({n_stories}개 이야기)...")
        texts = [ds[split][i]["text"] for i in range(n_stories)]
        chunks = []
        batch = 2000
        ids_all = []
        for i in range(0, len(texts), batch):
            encs = tok.encode_batch(texts[i:i + batch])
            for e in encs:
                ids_all.extend(e.ids)
                ids_all.append(eot)  # 이야기 경계
            if (i // batch) % 20 == 0:
                print(f"  {i}/{len(texts)}...")
        arr = np.array(ids_all, dtype=np.uint16)
        n_seq = len(arr) // (SEQ_LEN + 1)
        arr = arr[: n_seq * (SEQ_LEN + 1)].reshape(n_seq, SEQ_LEN + 1)
        np.save(out_path, arr)
        print(f"  저장: {out_path} — {n_seq}개 시퀀스 ({n_seq * (SEQ_LEN + 1) / 1e6:.1f}M 토큰)")

    encode_split("train", N_TRAIN_STORIES, os.path.join(OUT, "train.npy"))
    encode_split("validation", N_VAL_STORIES, os.path.join(OUT, "val.npy"))
    print("데이터 준비 완료")


if __name__ == "__main__":
    main()
