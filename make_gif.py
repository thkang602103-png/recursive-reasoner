"""
모델의 사고 과정을 GIF 애니메이션으로 저장.

- 테스트 퍼즐들 중 '극적으로' 푸는 퍼즐을 자동 선정:
  최종적으로 완벽하게 풀면서도, 수렴이 너무 빠르지 않은 것
- 스텝별 보드 상태 + 오답 수 그래프를 프레임으로 렌더링

사용법:
    python make_gif.py --ckpt checkpoints_deep/best.pt \
        --data data_hard/sudoku_train20000_test500_b47-64.npz \
        --out "C:/Users/강/Desktop/sudoku_thinking.gif"
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from model import RecursiveReasoner

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

C_GIVEN = "#1a3a6b"    # 주어진 숫자: 진한 파랑
C_CORRECT = "#222222"  # 맞춘 추론: 검정
C_WRONG = "#d6202c"    # 틀린 추론: 빨강
C_WRONG_BG = "#ffd9dc"
C_CHANGED_BG = "#fff3b0"  # 이번 스텝에 바뀐 칸: 노란 하이라이트


@torch.no_grad()
def infer_all(model, puzzles, device, n_steps, batch_size=100):
    """여러 퍼즐에 대해 스텝별 예측/확신도 수집."""
    all_preds, all_confs = [], []
    for i in range(0, len(puzzles), batch_size):
        p = torch.tensor(puzzles[i:i + batch_size], dtype=torch.long, device=device)
        logits = model(p, n_steps=n_steps)  # (steps, B, 81, 10)
        probs = F.softmax(logits.float(), dim=-1)
        preds = logits.argmax(dim=-1).cpu().numpy()          # (steps, B, 81)
        confs = probs.max(dim=-1).values.cpu().numpy()       # (steps, B, 81)
        all_preds.append(preds)
        all_confs.append(confs)
    return np.concatenate(all_preds, axis=1), np.concatenate(all_confs, axis=1)


def pick_dramatic_puzzle(puzzles, solutions, preds, n_steps, n_scan):
    """완벽하게 풀면서 수렴이 늦은(극적인) 퍼즐 선정."""
    best_idx, best_conv = -1, -1
    for j in range(n_scan):
        puzzle, solution = puzzles[j], solutions[j]
        blanks = puzzle == 0
        wrongs = []
        for s in range(n_steps):
            wrong = int(((preds[s, j] != solution) & blanks).sum())
            wrongs.append(wrong)
        if wrongs[-1] != 0:
            continue  # 못 푼 퍼즐은 제외
        conv = next(s for s in range(n_steps) if all(w == 0 for w in wrongs[s:]))
        if conv > best_conv:
            best_conv, best_idx = conv, j
    return best_idx, best_conv


def draw_frame(ax_b, ax_g, puzzle, solution, preds, confs, wrongs, step, n_steps):
    ax_b.clear()
    ax_g.clear()

    board_pred = preds[step]
    prev_pred = preds[step - 1] if step > 0 else None

    # 배경 칸 색
    for r in range(9):
        for c in range(9):
            i = r * 9 + c
            face = "white"
            if puzzle[i] == 0:
                if board_pred[i] != solution[i]:
                    face = C_WRONG_BG
                elif prev_pred is not None and board_pred[i] != prev_pred[i]:
                    face = C_CHANGED_BG
            ax_b.add_patch(plt.Rectangle((c, 8 - r), 1, 1, facecolor=face,
                                         edgecolor="none", zorder=0))
    # 격자
    for k in range(10):
        lw = 2.2 if k % 3 == 0 else 0.6
        ax_b.plot([k, k], [0, 9], color="#333", lw=lw, zorder=1)
        ax_b.plot([0, 9], [k, k], color="#333", lw=lw, zorder=1)
    # 숫자
    for r in range(9):
        for c in range(9):
            i = r * 9 + c
            if puzzle[i] != 0:
                ax_b.text(c + 0.5, 8 - r + 0.5, str(puzzle[i]),
                          ha="center", va="center", fontsize=15,
                          fontweight="bold", color=C_GIVEN, zorder=2)
            elif board_pred[i] != 0:
                correct = board_pred[i] == solution[i]
                color = C_CORRECT if correct else C_WRONG
                ax_b.text(c + 0.5, 8 - r + 0.5, str(board_pred[i]),
                          ha="center", va="center", fontsize=15,
                          fontweight="bold" if not correct else "normal",
                          color=color, zorder=2)
    ax_b.set_xlim(0, 9)
    ax_b.set_ylim(0, 9)
    ax_b.set_aspect("equal")
    ax_b.axis("off")
    ax_b.set_title(f"사고 {step + 1} / {n_steps} 스텝", fontsize=15, pad=10)

    # 오답 수 그래프
    xs = np.arange(1, n_steps + 1)
    ax_g.plot(xs[: step + 1], wrongs[: step + 1], color=C_WRONG, lw=2.5, zorder=2)
    ax_g.scatter([step + 1], [wrongs[step]], color=C_WRONG, s=50, zorder=3)
    ax_g.axhline(0, color="#999", lw=0.8, ls="--")
    ax_g.set_xlim(0.5, n_steps + 0.5)
    ax_g.set_ylim(-1.5, max(wrongs) + 3)
    ax_g.set_xlabel("사고 스텝", fontsize=11)
    ax_g.set_ylabel("틀린 칸 수", fontsize=11)
    ax_g.set_title(f"현재 오답 {wrongs[step]}개 · 평균 확신도 {confs[step].mean() * 100:.0f}%",
                   fontsize=12)
    ax_g.grid(alpha=0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--n_steps", type=int, default=32)
    ap.add_argument("--n_scan", type=int, default=150)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = RecursiveReasoner(
        d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"], n_steps=cfg["n_steps"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    data = np.load(args.data)
    puzzles = data["test_puzzles"][: args.n_scan].astype(np.int64)
    solutions = data["test_solutions"][: args.n_scan].astype(np.int64)

    preds, confs = infer_all(model, puzzles, device, args.n_steps)

    idx, conv = pick_dramatic_puzzle(puzzles, solutions, preds, args.n_steps, args.n_scan)
    if idx < 0:
        raise SystemExit("완벽히 푸는 퍼즐을 찾지 못했습니다")
    print(f"선정된 퍼즐: #{idx} — 수렴 스텝 {conv + 1}")

    puzzle, solution = puzzles[idx], solutions[idx]
    blanks = puzzle == 0
    wrongs = [int(((preds[s, idx] != solution) & blanks).sum()) for s in range(args.n_steps)]
    p_preds = preds[:, idx]                      # (steps, 81)
    p_confs = confs[:, idx][:, blanks]           # (steps, n_blanks)

    fig, (ax_b, ax_g) = plt.subplots(
        1, 2, figsize=(9.6, 5.2), gridspec_kw={"width_ratios": [1, 1.1]})
    fig.tight_layout(pad=2.0)

    frames = []
    for s in range(args.n_steps):
        draw_frame(ax_b, ax_g, puzzle, solution, p_preds, p_confs, wrongs, s, args.n_steps)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frames.append(buf)

    # 프레임별 재생 시간: 초반(변화 구간)은 천천히, 안정 구간은 빠르게
    durations = []
    for s in range(args.n_steps):
        if s < conv + 2:
            durations.append(900)
        else:
            durations.append(180)
    durations[-1] = 2200  # 마지막 프레임 여운

    from PIL import Image
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(args.out, save_all=True, append_images=imgs[1:],
                 duration=durations, loop=0, optimize=True)
    print(f"GIF 저장 완료: {args.out}")


if __name__ == "__main__":
    main()
