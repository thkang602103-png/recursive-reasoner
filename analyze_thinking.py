"""
모델의 '사고 과정' 시각화.

재귀 스텝마다 모델이 내놓는 중간 답안을 추적한다:
- 각 스텝에서 틀린 칸이 몇 개인지 (사고의 수렴)
- 어떤 칸이 먼저 확정되고 어떤 칸이 오래 고민하는지
- 잘못된 추론이 스스로 수정되는 과정
- 각 칸의 확신도(confidence)가 스텝에 따라 어떻게 변하는지

사용법:
    python inspect.py --ckpt checkpoints/best.pt --data data/sudoku_train20000_test500_b30-50.npz
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from model import RecursiveReasoner


def render(board, puzzle, solution, title=""):
    """보드를 예쁘게 출력. 빈칸 추론 결과 중 틀린 것은 x로 표시."""
    lines = []
    if title:
        lines.append(title)
    lines.append("+---+---+---+")
    for r in range(9):
        row = "|"
        for c in range(9):
            i = r * 9 + c
            v = board[i]
            if puzzle[i] != 0:
                cell = str(v)          # 주어진 숫자
            elif v == 0:
                cell = "."
            elif v == solution[i]:
                cell = str(v)          # 맞춘 추론
            else:
                cell = "x"             # 틀린 추론
            row += cell + ("|" if c % 3 == 2 else "")
        lines.append(row)
        if r % 3 == 2:
            lines.append("+---+---+---+")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="checkpoints/best.pt")
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--puzzle_idx", type=int, default=0)
    ap.add_argument("--n_steps", type=int, default=None,
                    help="재귀 스텝 수 (기본: 학습 시 설정값)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    n_steps = args.n_steps or cfg["n_steps"]

    model = RecursiveReasoner(
        d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"], n_steps=cfg["n_steps"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    data = np.load(args.data)
    puzzle = data["test_puzzles"][args.puzzle_idx].astype(np.int64)
    solution = data["test_solutions"][args.puzzle_idx].astype(np.int64)
    n_blanks = int((puzzle == 0).sum())

    print(f"퍼즐 #{args.puzzle_idx} (빈칸 {n_blanks}개)")
    print(render(puzzle, puzzle, solution, "【 문제 — .은 빈칸 】"))

    p = torch.tensor(puzzle[None], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(p, n_steps=n_steps)  # (steps, 1, 81, 10)
    probs = F.softmax(logits.float(), dim=-1)

    blank_positions = [i for i in range(81) if puzzle[i] == 0]

    print(f"\n{'스텝':>4} | {'오답 수':>6} | {'평균 확신도':>8} | 해석")
    print("-" * 60)

    # 셀별 예측 변화 기록 (고민 추적용)
    pred_history = []

    for s in range(n_steps):
        step_logits = logits[s, 0]           # (81, 10)
        step_probs = probs[s, 0]
        preds = step_logits.argmax(dim=-1).cpu().numpy()
        conf = step_probs.max(dim=-1).values.cpu().numpy()
        pred_history.append(preds.copy())

        wrong = sum(1 for i in blank_positions if preds[i] != solution[i])
        mean_conf = conf[blank_positions].mean()
        bar = "#" * int((n_blanks - wrong) / n_blanks * 30)
        print(f"{s + 1:>4} | {wrong:>4}/{n_blanks:<2} | {mean_conf:>8.2f} | {bar}")

    # 스냅샷: 몇몇 스텝의 보드 상태
    snapshot_steps = sorted(set([0, 1, 3, 7, n_steps - 1]))
    for s in snapshot_steps:
        preds = pred_history[s]
        board = puzzle.copy()
        for i in blank_positions:
            board[i] = preds[i]
        print()
        print(render(board, puzzle, solution,
                     f"【 {s + 1}스텝 후의 사고 — x는 오답 】"))

    # 고민 추적: 예측이 바뀐 칸들
    print("\n【 고민의 흔적 — 추론 중 예측을 바꾼 칸들 】")
    changed = []
    for i in blank_positions:
        hist = [pred_history[s][i] for s in range(n_steps)]
        if len(set(hist)) > 1:
            r, c = i // 9, i % 9
            trace = "→".join(str(h) for h in hist)
            changed.append((i, hist, trace))
            print(f"  ({r + 1}행,{c + 1}열): {trace}  | 정답={solution[i]}")
    if not changed:
        print("  (모든 칸이 첫 예측 그대로 — 이 퍼즐은 모델에게 쉬움)")

    # 고밀도 고민 셀의 확신도 추적 (가장 늦게 정답에 도달한 칸)
    if changed:
        i = max(changed, key=lambda t: len(set(t[1])))[0]
        r, c = i // 9, i % 9
        print(f"\n【 가장 오래 고민한 칸 ({r + 1}행,{c + 1}열)의 확신도 추적 】")
        print(f"정답은 {solution[i]}")
        for s in range(n_steps):
            step_probs = probs[s, 0, i].cpu().numpy()
            top = step_probs.argsort()[::-1][:3]
            desc = ", ".join(f"{d}:{step_probs[d]:.2f}" for d in top if d != 0)
            print(f"  스텝{s + 1:>2}: {desc}")


if __name__ == "__main__":
    main()
