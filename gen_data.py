"""
스도쿠 데이터셋 사전 생성 스크립트.

CPU 멀티프로세싱으로 퍼즐을 병렬 생성해 .npz 파일로 저장한다.
생성은 한 번만 하면 되고, 이후 학습에서는 디스크에서 읽기만 한다.

사용법:
    python gen_data.py --n_train 20000 --n_test 500 --blanks_min 30 --blanks_max 50
"""

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np

from sudoku import generate_puzzle


def worker(args):
    """멀티프로세싱 워커: 시드를 받아 퍼즐 하나를 생성."""
    seed, target_blanks = args
    puzzle, solution, blanks = generate_puzzle(target_blanks, seed)
    return puzzle, solution, blanks


def generate_set(n, blanks_min, blanks_max, seed0, tag):
    rng = np.random.default_rng(seed0)
    jobs = []
    for i in range(n):
        target = int(rng.integers(blanks_min, blanks_max + 1))
        jobs.append((seed0 * 1_000_003 + i, target))

    nproc = max(1, os.cpu_count() - 2)
    print(f"[{tag}] {n}개 생성 시작 (프로세스 {nproc}개 사용)")
    t0 = time.time()

    puzzles, solutions, blanks_list = [], [], []
    with Pool(nproc) as pool:
        for i, (puz, sol, blanks) in enumerate(pool.imap(worker, jobs, chunksize=8)):
            puzzles.append(puz)
            solutions.append(sol)
            blanks_list.append(blanks)
            if (i + 1) % max(1, n // 10) == 0:
                elapsed = time.time() - t0
                print(f"[{tag}] {i + 1}/{n} 완료 ({elapsed:.0f}초 경과)")

    puzzles = np.stack(puzzles)
    solutions = np.stack(solutions)
    blanks_arr = np.array(blanks_list, dtype=np.int16)
    print(f"[{tag}] 완료. 평균 빈칸 수: {blanks_arr.mean():.1f}, "
          f"최소 {blanks_arr.min()}, 최대 {blanks_arr.max()}")
    return puzzles, solutions, blanks_arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--blanks_min", type=int, default=30)
    ap.add_argument("--blanks_max", type=int, default=50)
    ap.add_argument("--out", type=str, default="data")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    tr_p, tr_s, tr_b = generate_set(args.n_train, args.blanks_min, args.blanks_max,
                                    seed0=12345, tag="train")
    te_p, te_s, te_b = generate_set(args.n_test, args.blanks_min, args.blanks_max,
                                    seed0=99999, tag="test")

    path = os.path.join(
        args.out,
        f"sudoku_train{args.n_train}_test{args.n_test}_b{args.blanks_min}-{args.blanks_max}.npz",
    )
    np.savez_compressed(path,
                        train_puzzles=tr_p, train_solutions=tr_s, train_blanks=tr_b,
                        test_puzzles=te_p, test_solutions=te_s, test_blanks=te_b)
    print(f"저장 완료: {path}")


if __name__ == "__main__":
    main()
