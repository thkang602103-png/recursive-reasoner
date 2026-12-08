"""
재귀 동역학 진단 — 깊이 붕괴의 원인 규명.

학습된 모델을 64스텝까지 실행하면서 매 스텝 다음을 측정:
1. 잠재 상태 이동량  |z_t - z_{t-1}| / |z_{t-1}|
   - 0으로 수렴: 고정점에 안착 (건강)
   - 일정 값 유지: 드리프트 또는 진동 (위험)
   - 증가: 불안정 증폭 (붕괴 전조)
2. 예측 변동률: argmax가 바뀐 칸의 비율 (출력 공간의 불안정)
3. 평균 확신도: 붕괴 전에 떨어지는가? -> 떨어지면 '자기 인지' 가능
   -> 붕괴를 스스로 알고 멈출 수 있다는 뜻. 안 떨어지면 확신은 못 믿음
4. 정확도: 붕괴가 정확히 언제 시작되는가
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F

from model import RecursiveReasoner


@torch.no_grad()
def run_with_states(model, x, n_steps):
    """모델의 부품을 직접 조립해 잠재 상태 z의 궤적까지 회수."""
    B = x.shape[0]
    pos_ids = torch.arange(model.n_cells, device=x.device)
    x_emb = model.embed(x) + model.pos(pos_ids)
    z = model.z_init.expand(B, model.n_cells, -1).clone()

    zs, logits_list = [], []
    for _ in range(n_steps):
        h = z + x_emb
        for blk in model.blocks:
            h = blk(h)
        z = h
        zs.append(z.clone())
        logits_list.append(model.head(model.norm_out(z)))
    return torch.stack(zs), torch.stack(logits_list)  # (T,B,81,d), (T,B,81,10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="checkpoints_hard/best.pt")
    ap.add_argument("--data", type=str, default="data_hard/sudoku_train20000_test500_b47-64.npz")
    ap.add_argument("--n_puzzles", type=int, default=100)
    ap.add_argument("--n_steps", type=int, default=64)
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
    print(f"체크포인트: step {ckpt['step']}, 학습 깊이 {cfg['n_steps']}스텝")

    data = np.load(args.data)
    te_p = data["test_puzzles"][:args.n_puzzles]
    te_s = data["test_solutions"][:args.n_puzzles]

    p = torch.tensor(te_p, dtype=torch.long, device=device)
    s = torch.tensor(te_s, dtype=torch.long, device=device)
    blank = p == 0

    zs, logits = run_with_states(model, p, args.n_steps)

    print(f"\n{'스텝':>4} | {'z이동량':>8} | {'예측변동':>6} | {'확신도':>6} | {'셀정확도':>6} | {'퍼즐정답':>6}")
    print("-" * 64)

    prev_z = None
    prev_preds = None
    rows = []
    for t in range(args.n_steps):
        z = zs[t]
        step_logits = logits[t]
        probs = F.softmax(step_logits.float(), dim=-1)
        preds = step_logits.argmax(dim=-1)
        conf = probs.max(dim=-1).values

        dz = ((z - prev_z).norm(dim=-1).mean() / prev_z.norm(dim=-1).mean()).item() if prev_z is not None else float("nan")
        churn = ((preds != prev_preds).float().mean().item()) if prev_preds is not None else float("nan")
        mean_conf = conf[blank].mean().item()
        acc = ((preds == s) & blank).sum().item() / blank.sum().item()
        solved = ((preds == s) | ~blank).all(dim=1).float().mean().item()

        rows.append((t + 1, dz, churn, mean_conf, acc, solved))
        prev_z = z
        prev_preds = preds

    # 16스텝까지는 4칸 간격, 이후 붕괴 구간은 촘촘히 출력
    for (t, dz, churn, conf, acc, solved) in rows:
        if t <= 16 and t % 4 != 0:
            continue
        dz_s = f"{dz:.4f}" if t > 1 else "   -"
        ch_s = f"{churn:.3f}" if t > 1 else "  -"
        print(f"{t:>4} | {dz_s:>8} | {ch_s:>6} | {conf:>6.3f} | {acc:>6.3f} | {solved:>6.3f}")

    # 붕괴 전후 정량 비교
    print("\n【 구간별 요약 】")
    def seg(t0, t1, name):
        seg_rows = [r for r in rows if t0 <= r[0] <= t1]
        dz_m = np.mean([r[1] for r in seg_rows if not np.isnan(r[1])])
        ch_m = np.mean([r[2] for r in seg_rows if not np.isnan(r[2])])
        cf_m = np.mean([r[3] for r in seg_rows])
        acc_m = np.mean([r[4] for r in seg_rows])
        print(f"  {name:>16}: z이동량 {dz_m:.4f} | 변동률 {ch_m:.3f} | 확신도 {cf_m:.3f} | 정확도 {acc_m:.3f}")
    seg(13, 16, "안정 구간(13-16)")
    seg(17, 24, "초과 안정(17-24)")
    seg(25, 32, "붕괴 초기(25-32)")
    seg(33, 48, "붕괴기(33-48)")
    seg(49, 64, "전멸기(49-64)")

    # 개별 퍼즐 분석: 붕괴가 점진적인가 급격한가
    print("\n【 퍼즐별 붕괴 형태 (샘플 5개) 】")
    for pi in range(5):
        accs = []
        for t in range(args.n_steps):
            preds = logits[t, pi].argmax(dim=-1)
            b = blank[pi]
            accs.append(((preds == s[pi]) & b).sum().item() / b.sum().item())
        curve = " ".join(f"{a:.2f}" for a in accs[14::2])  # 15스텝부터 2칸 간격
        print(f"  퍼즐{pi}: 15스텝 이후 정확도 → {curve}")


if __name__ == "__main__":
    main()
