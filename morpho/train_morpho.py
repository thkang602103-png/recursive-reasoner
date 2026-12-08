"""EXP-M1 학습: 랜덤 깊이 + 분할 deep supervision (EXP-004 레시피 계승)."""
import numpy as np, torch, torch.nn as nn, time, argparse, os
from model_morpho import MorphoReasoner

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=12000)
    ap.add_argument('--min_steps', type=int, default=4)
    ap.add_argument('--max_steps', type=int, default=16)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--out', default='ckpt_morpho')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = 'cuda'
    d = np.load('morpho_data.npz')
    X = torch.tensor(d['train_X'], device=dev); Y = torch.tensor(d['train_Y'], device=dev)
    Xi = torch.tensor(d['iid_X'], device=dev); Yi = torch.tensor(d['iid_Y'], device=dev)
    model = MorphoReasoner().to(dev)
    print(f"params: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    lossf = nn.CrossEntropyLoss()
    SLOT_POS = [6, 7, 8, 9]
    n = len(X)
    best = 0.0
    for step in range(args.steps):
        bi = torch.randint(0, n, (args.batch,), device=dev)
        bx, by = X[bi], Y[bi]
        depth = torch.randint(args.min_steps, args.max_steps + 1, (1,)).item()
        logits = model(bx, n_steps=depth)  # (depth,B,10,n_out)
        # 분할 deep supervision: 8스텝마다 detach — 메모리+수축 학습
        total = 0; cnt = 0
        for si, lg in enumerate(logits):
            sl = lg[:, SLOT_POS, :]  # (B,4,n_out)
            if (si + 1) % 8 == 0 or si == depth - 1:
                pass  # 채점 구간
            if si >= 8 and (si % 8) != 7 and si != depth - 1:
                continue
            loss = lossf(sl.reshape(-1, sl.shape[-1]), by.reshape(-1))
            total = total + loss; cnt += 1
        loss = total / cnt
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if (step + 1) % 500 == 0:
            with torch.no_grad():
                lg = model(Xi, n_steps=8)[-1][:, SLOT_POS, :]
                pred = lg.argmax(-1)
                acc = (pred == Yi).all(-1).float().mean().item()
                cellacc = (pred == Yi).float().mean().item()
                if acc > best:
                    best = acc
                    torch.save({'model': model.state_dict(), 'step': step}, f'{args.out}/best.pt')
            print(f"step {step+1} loss {loss.item():.4f} iid_exact8 {acc:.3f} cell {cellacc:.3f}", flush=True)
    torch.save({'model': model.state_dict(), 'step': args.steps}, f'{args.out}/final.pt')
    print("DONE", flush=True)

if __name__ == '__main__':
    main()
