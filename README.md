# Recursive Reasoner — depth as a computation dial for tiny models

*[한국어 버전 README.ko.md](README.ko.md)*

**Long-term goal**: general capability at consumer-scale memory budgets by replacing scale with iterative computation.
This repository is the empirical foundation: a weight-shared recursive reasoning kernel, tested first on Sudoku, then on morphological composition and parsing.

## Core idea

Standard transformers: depth = memory (each layer has its own weights).
This model: **the same block runs in a loop** — depth becomes compute time, not memory.

```
Standard transformer:  [L1][L2][L3]...[L32]   <- 32 sets of weights
Recursive kernel:      [block] x N iterations <- 1 set of weights, depth is free
```

For this to work, reasoning must be an algorithm rather than memorization — and algorithms must be expressible in few parameters. HRM (27M) and TRM (7M) showed evidence in this direction; we reproduce independently and push further.

## Key results (see EXPERIMENTS.md for full log)

**Sudoku (EXP-001~004)** — 1.6M-param recursive kernel:
- Depth 1: 0% → depth 24: 97.8% puzzle accuracy on extreme Sudoku
- Random-depth training + per-step deep supervision prevents depth collapse
- Depth generalizes beyond training depth

**Morphology bridge (EXP-M1~M4)** — the kernel applied to a Quechua-inspired synthetic morphology (slot-based inflection with dominant-recessive vowel harmony):
- **M1/M2 (composition)**: letter-level compositional generalization to unseen stems succeeds — but depth curves are flat. Composition is function computation: inputs fully determine outputs, so one pass suffices. No depth collapse either — fixed-point stability confirmed (unlike EXP-010 LM degradation).
- **M3 (parsing)**: **first positive depth signal** — exact-parse accuracy rises 0.29→0.36 across depth 1→3, and errors localize exactly at stem-boundary ambiguity. Depth helps only where iterative constraint negotiation is needed.
- **M4-pilot**: naive prediction (more slots → later saturation) **falsified** — morphological constraint graphs are star-shaped (central stem decision + parallel evidence), not chains.

**Refined theory — the depth-response law**:
> Recursion depth requirements scale with the **serial dependency depth of the constraint graph** — not with output complexity, not with constraint count. Star topologies (parallel evidence) saturate shallow; chain topologies (serial premises) saturate deep.

This unifies three results: Sudoku needs depth 16-24 (long serial propagation), morphology parsing saturates at 3 (star topology), LM generation degrades with depth (no fixed point).

## Asymmetry finding
Parsing/verification demands recursion; generation does not. This mirrors the verifier-competence constraint from the sister project [`local-rag`](https://github.com/thkang602103-png/local-rag) and directly informs architecture design: allocate recurrence asymmetrically — shallow generation, deep verification.

## Files

| File | Role |
|---|---|
| `sudoku.py` | Puzzle generation / uniqueness check / rule-preserving augmentation |
| `gen_data.py` | Multiprocess dataset generation |
| `model.py` | Recursive reasoning kernel (the core research object) |
| `train.py` | Deep-supervision training |
| `evaluate.py` | Depth-accuracy curve measurement |
| `morpho/` | EXP-M1~M4 morphology bridge: generators, data builders, trainers, evaluators |

## Usage

```bash
# 1. Generate data (once)
python gen_data.py --n_train 20000 --n_test 500 --blanks_min 30 --blanks_max 50

# 2. Train
python train.py --data data/sudoku_train20000_test500_b30-50.npz --steps 30000

# 3. Depth-accuracy experiment (the core measurement)
python evaluate.py --ckpt checkpoints/best.pt --data data/sudoku_train20000_test500_b30-50.npz \
    --step_list 1 2 4 8 16 24 32 48

# Morphology experiments (fully synthetic, self-contained)
cd morpho && python morpho3_data.py && python train_morpho3.py && python eval_morpho3.py
```

## Roadmap

- **Phase 0** (here): does the recursive kernel learn at all? does depth scale performance? ✓
- **Phase 1**: loop-accumulated quantization — error accumulation at 1.58~2bit weights
- **Phase 2**: latent-space reasoning + adaptive halting (harder problems think longer)
- **Phase 3**: knowledge-reasoning separation training (memorization forbidden, retrieval forced)
- **Phase 4**: integration and scale-up

## Next sharp experiment (designed, not yet run)
Serial-depth validation inside Sudoku itself: measure per-puzzle constraint-propagation rounds with a deterministic solver, correlate with the neural model's saturation depth. Prediction: easy puzzles (short chains) saturate at shallow depth. Zero training required — checkpoints exist.
