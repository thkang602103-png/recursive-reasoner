"""
학습 스크립트.

핵심 기법:
- Deep supervision: 재귀의 매 스텝에 손실을 건다.
  가중치 공유 루프는 사실상 수십 층짜리 깊은 네트워크라서,
  마지막 스텝에만 손실을 걸면 기울기가 약해진다. 매 스텝 손실은
  (1) 기울기 공급을 안정시키고 (2) '언제든 정답' 특성을 만들어
  추론 시간 조절 실험(나중 단계 연구)의 기반이 된다.
- 손실은 빈칸 위치에서만 계산한다. 주어진 숫자를 그대로 복사하는
  예측은 너무 쉬워서 손실을 오염시키기 때문.
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import RecursiveReasoner, count_parameters
from sudoku import augment_batch


def forward_backward_segmented(model, x, targets, blank_mask, total_steps, seg_len):
    """
    분할 deep supervision (TRM 방식).

    재귀를 total_steps만큼 실행하되 seg_len마다 잠재 상태를 detach한다.
    detach가 없으면 깊이 T의 백프롭 그래프가 전부 메모리에 상주해서
    깊이 32에서 12GB VRAM을 초과한다 (실측 14GB, 10배 속도 절벽).
    detach하면 한 번에 메모리에 존재하는 그래프가 한 세그먼트뿐이라
    메모리는 깊이와 무관하게 일정하고, 대신 장기 신용배정은 잘린다.
    - 세그먼트마다 즉시 backward -> 파라미터 .grad에 누적
    - 손실은 전체 스텝 수로 나눠 '스텝 평균 손실'과 동일한 스케일 유지
    """
    B = x.shape[0]
    pos_ids = torch.arange(model.n_cells, device=x.device)
    z = model.z_init.expand(B, model.n_cells, -1)

    step_accs = []
    total_loss_val = 0.0

    for seg_start in range(0, total_steps, seg_len):
        seg_steps = min(seg_len, total_steps - seg_start)
        if seg_start > 0:
            z = z.detach()

        # 입력 임베딩은 세그먼트마다 새로 계산한다.
        # 공유하면 첫 세그먼트의 backward가 그래프를 해제해서
        # 이후 세그먼트 backward가 실패한다 (비용은 무시 가능 수준)
        x_emb = model.embed(x) + model.pos(pos_ids)

        seg_loss = 0.0
        for _ in range(seg_steps):
            h = z + x_emb
            for blk in model.blocks:
                h = blk(h)
            z = h
            logits = model.head(model.norm_out(z))
            loss = F.cross_entropy(
                logits.reshape(-1, 10)[blank_mask.reshape(-1)],
                targets.reshape(-1)[blank_mask.reshape(-1)],
            )
            seg_loss = seg_loss + loss / total_steps

            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                acc = (((preds == targets) & blank_mask).sum().float()
                       / blank_mask.sum()).item()
                step_accs.append(acc)

        seg_loss.backward()
        total_loss_val += seg_loss.item()

    return total_loss_val, step_accs


def get_lr(step, total_steps, base_lr, warmup):
    """워밍업 후 코사인 감소하는 학습률."""
    if step < warmup:
        return base_lr * step / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * 0.5 * (1 + np.cos(np.pi * progress))


def compute_loss_and_acc(logits, targets, blank_mask):
    """
    logits: (n_steps, B, 81, 10), targets: (B, 81), blank_mask: (B, 81) bool
    손실은 빈칸에서만, 정확도도 빈칸 기준.
    """
    n_steps = logits.shape[0]
    total_loss = 0.0
    step_accs = []

    for s in range(n_steps):
        step_logits = logits[s]  # (B, 81, 10)
        loss = F.cross_entropy(
            step_logits.reshape(-1, 10)[blank_mask.reshape(-1)],
            targets.reshape(-1)[blank_mask.reshape(-1)],
        )
        total_loss = total_loss + loss

        preds = step_logits.argmax(dim=-1)
        correct = (preds == targets) & blank_mask
        acc = correct.sum().float() / blank_mask.sum()
        step_accs.append(acc.item())

    return total_loss / n_steps, step_accs


@torch.no_grad()
def evaluate(model, puzzles, solutions, device, batch_size=256, n_steps=None):
    """테스트셋 평가. 셀 정확도 + 퍼즐 완전일치 정확도 + 스텝별 정확도."""
    model.eval()
    n = puzzles.shape[0]
    all_correct_cells = 0
    all_blank_cells = 0
    exact_matches = 0
    step_correct = None

    for i in range(0, n, batch_size):
        p = torch.tensor(puzzles[i:i + batch_size], dtype=torch.long, device=device)
        s = torch.tensor(solutions[i:i + batch_size], dtype=torch.long, device=device)
        blank = p == 0

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(p, n_steps=n_steps)
        final_preds = logits[-1].argmax(dim=-1)

        all_correct_cells += ((final_preds == s) & blank).sum().item()
        all_blank_cells += blank.sum().item()
        # 퍼즐 완전 일치: 빈칸 전부 정답이면 맞은 것으로 (주어진 칸은 어차피 고정)
        solved = ((final_preds == s) | ~blank).all(dim=1)
        exact_matches += solved.sum().item()

        # 스텝별 정확도 집계
        if step_correct is None:
            step_correct = torch.zeros(logits.shape[0])
        for st in range(logits.shape[0]):
            preds_st = logits[st].argmax(dim=-1)
            step_correct[st] += ((preds_st == s) & blank).sum().item()

    model.train()
    cell_acc = all_correct_cells / all_blank_cells
    puzzle_acc = exact_matches / n
    step_accs = (step_correct / all_blank_cells).tolist()
    return cell_acc, puzzle_acc, step_accs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True, help="npz 데이터 파일")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--n_steps", type=int, default=16, help="재귀 스텝 수")
    ap.add_argument("--random_steps_min", type=int, default=0,
                    help="0이 아니면 매 배치 재귀 깊이를 [min,max] 균등 무작위로 (깊이 붕괴 방어)")
    ap.add_argument("--random_steps_max", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--out", type=str, default="checkpoints")
    ap.add_argument("--smoke", action="store_true", help="빠른 동작 확인용")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"디바이스: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # 데이터 로드
    data = np.load(args.data)
    tr_p, tr_s = data["train_puzzles"], data["train_solutions"]
    te_p, te_s = data["test_puzzles"], data["test_solutions"]
    print(f"학습 데이터: {tr_p.shape[0]}개, 테스트: {te_p.shape[0]}개")

    if args.smoke:
        args.steps = 100
        args.eval_every = 50
        args.save_every = 100
        print("(smoke 모드: 100 스텝만 실행)")

    # 모델
    model = RecursiveReasoner(
        d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, n_steps=args.n_steps,
    ).to(device)
    n_params = count_parameters(model)
    print(f"파라미터 수: {n_params:,}개 ({n_params / 1e6:.2f}M)")
    print(f"  참고: FP32 저장 시 약 {n_params * 4 / 1e6:.1f}MB")
    print(f"재귀 구조의 실질 깊이: {args.n_layers}층 x {args.n_steps}스텝 = {args.n_layers * args.n_steps}층 상당")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = np.random.default_rng(42)

    os.makedirs(args.out, exist_ok=True)
    n_train = tr_p.shape[0]
    t0 = time.time()
    best_puzzle_acc = 0.0

    for step in range(1, args.steps + 1):
        # 학습률 스케줄
        lr = get_lr(step, args.steps, args.lr, args.warmup)
        for g in optimizer.param_groups:
            g["lr"] = lr

        # 배치 샘플링 + 증강
        idx = rng.integers(0, n_train, size=args.batch_size)
        bp, bs = augment_batch(tr_p[idx], tr_s[idx], rng)

        p = torch.tensor(bp, dtype=torch.long, device=device)
        s = torch.tensor(bs, dtype=torch.long, device=device)
        blank = p == 0

        # 깊이 붕괴 방어: 배치마다 재귀 깊이를 무작위로 바꾸면
        # 깊은 영역의 동역학도 지도되어 정답 상태가 '흡수 상태'가 됨
        if args.random_steps_max > 0:
            n_steps_batch = int(rng.integers(args.random_steps_min, args.random_steps_max + 1))
        else:
            n_steps_batch = args.n_steps

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            if args.random_steps_max > 0:
                # 분할 deep supervision: backward는 이 함수 안에서 세그먼트별로 실행
                loss_val, step_accs = forward_backward_segmented(
                    model, p, s, blank, total_steps=n_steps_batch, seg_len=8)
            else:
                logits = model(p, n_steps=n_steps_batch)
                loss, step_accs = compute_loss_and_acc(logits, s, blank)
                loss.backward()
                loss_val = loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 100 == 0:
            elapsed = time.time() - t0
            print(f"step {step:6d}/{args.steps} | loss {loss_val:.4f} | "
                  f"cell_acc {step_accs[-1]:.3f} | lr {lr:.2e} | {elapsed:.0f}s")

        if step % args.eval_every == 0:
            cell_acc, puzzle_acc, eval_step_accs = evaluate(
                model, te_p, te_s, device, n_steps=args.n_steps)
            print(f"  [평가] cell_acc {cell_acc:.3f} | puzzle_acc {puzzle_acc:.3f} | "
                  f"스텝별 정확도(시작→끝): {[round(a, 2) for a in eval_step_accs]}")
            if puzzle_acc > best_puzzle_acc:
                best_puzzle_acc = puzzle_acc
                torch.save({
                    "model_state": model.state_dict(),
                    "config": vars(args),
                    "step": step,
                    "puzzle_acc": puzzle_acc,
                }, os.path.join(args.out, "best.pt"))

        if step % args.save_every == 0 or step == args.steps:
            torch.save({
                "model_state": model.state_dict(),
                "config": vars(args),
                "step": step,
            }, os.path.join(args.out, "last.pt"))

    print(f"\n학습 완료. 최고 puzzle_acc: {best_puzzle_acc:.3f}")
    print(f"체크포인트: {args.out}/best.pt, {args.out}/last.pt")


if __name__ == "__main__":
    main()
