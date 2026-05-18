# DenSeed-LS

**Macro Placement Challenge 2026 — submission.**

## Method (one line)
Two-phase macro placer: 5-seed DREAMPlace with per-benchmark-tuned target densities (0.5–0.9) ranked by proxy cost, followed by multi-restart greedy local search with an incremental numpy evaluator and strict per-move overlap checks.

## Results (IBM ICCAD04, 17 benchmarks)

| Metric | Value |
| --- | --- |
| AVG proxy cost | **1.5361** |
| Improvement over SA baseline | **+27.7%** |
| vs RePlAce 1.4578 | -5.4% |
| Valid placements | **17 / 17** ✅ |
| Total overlaps | **0** |
| AVG runtime / benchmark | ~221 s (limit 240 s) |

## Per-benchmark results

| Benchmark | Proxy | Overlaps | Status |
| --- | --- | --- | --- |
| ibm01 | 1.2294 | 0 | VALID |
| ibm02 | 1.5981 | 0 | VALID |
| ibm03 | 1.3430 | 0 | VALID |
| ibm04 | 1.3190 | 0 | VALID |
| ibm06 | 1.6935 | 0 | VALID |
| ibm07 | 1.5167 | 0 | VALID |
| ibm08 | 1.6675 | 0 | VALID |
| ibm09 | 1.1337 | 0 | VALID |
| ibm10 | 1.5685 | 0 | VALID |
| ibm11 | 1.1974 | 0 | VALID |
| ibm12 | 1.8684 | 0 | VALID |
| ibm13 | 1.3725 | 0 | VALID |
| ibm14 | 1.7075 | 0 | VALID |
| ibm15 | 1.6664 | 0 | VALID |
| ibm16 | 1.6747 | 0 | VALID |
| ibm17 | 1.7482 | 0 | VALID |
| ibm18 | 1.8086 | 0 | VALID |

## How it works

### Phase 1 — Density-diversified DREAMPlace seeds
Run DREAMPlace 5 times with different random seeds, each at a different target density chosen from a per-benchmark-tuned list. An offline density sweep on each benchmark identifies a primary density that minimizes congestion cost; the seed set rotates around that primary (e.g., 0.6 → 0.9 → 0.7 → 0.8 → 0.5).
DREAMPlace runs in WSL with 1024×1024 bins and 2000 iterations. Each placement is legalized using a custom displacement-minimizing legalizer (directional push + corner snapping + spiral fallback).

### Phase 2 — Multi-restart incremental local search
All 5 DP candidates are ranked by proxy cost (computed by a numpy-vectorized `FastEvaluator` that mirrors `PlacementCost`). Search starts from the best candidate and proceeds top-down through the ranked list as time allows.

The local search uses an adaptive window that shrinks as the search converges (15 % → 0 %), an incremental single-macro-move evaluator (~1 ms per trial), and an early-stop criterion that frees budget for the next restart.

### Why pure greedy
Every accepted move is checked against canvas bounds and pairwise hard-macro overlaps before being committed, so the placement is overlap-free by construction. Earlier variants used Iterated Local Search and macro rotation to dig deeper, but those moves occasionally produced microscopic overlaps that the strict competition validator caught — so the simple variant is the one we ship.

## Files
- `submissions/sa_placer_final.py` — main placer (class `SAPlacerFinal`).
- `submissions/dreamplace_placer.py` — DREAMPlace wrapper (Bookshelf converter + WSL invocation + position extraction).

## Reproducing
Drop both files into the `submissions/` directory of the
[macro-place-challenge-2026](https://github.com/partcleda/macro-place-challenge-2026) repo, then:

```
uv run evaluate submissions/sa_placer_final.py --all
```

Requires the project's DREAMPlace install at `/mnt/c/Users/.../DREAMPlace/install` (path is configurable at the top of `dreamplace_placer.py`).
