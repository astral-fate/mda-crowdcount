# Saturday (private board) research brief — 2026-11-20

Question: what methods, architectures or ways of working could still improve the **Saturday** score, with ~33 hours
and one local RTX 2060 left? Quick-mode research brief: project logs checked first (~220 ideas, G1–G74), then a short
literature scan. AI-assisted (Claude Code).

## 1. Where the room is (plain words)

- The final score is the **average of 4 hole kinds**. One kind improving by 0.04 moves the total by only **0.01**.
- Estimated Saturday per kind (rehearsals): hidden camera D ~0.58, missing ~0.71, forecast ~0.72 (real Friday holes),
  hidden-future D — GBM, improved twice. Total estimate ~0.64–0.66.
- Earlier "if we knew X" checks: even knowing a camera's true **daily total** only moves hidden 0.884 → 0.859. The error
  left is the **shape of the crowd around each prayer on that one day**, which nothing in the data predicts.

## 2. What the literature suggests, checked against what we already did

| Idea (source) | Already done? | Verdict |
|---|---|---|
| Median / MAE-optimal targets and combiners (forecast-combination literature) | Members already L1 / TabPFN median. **G74 today: median combiner FAIL** (0.5854 vs 0.5831, 1/4) | Closed |
| Stacking / learned blend weights (Multi-layer stack ensembles, arXiv 2511.15350) | G64 weighted gens FAIL, E12 forecast weights FAIL; "forecast combination puzzle" says equal weights are hard to beat with few validation days | Closed |
| Inductive spatio-temporal **kriging** for a dark sensor: KITS (AAAI 2025), DarkFarseer (arXiv 2501.02808), UniSTOK (arXiv 2603.05301) | Not tried as such. Closest: deep imputers SAITS/BRITS/ImputeFormer **overfit badly** (held-out 1.77–2.82); CP tensor, ridge donors FAIL | Low prior: 13 nodes and ~10 days is far too little data for a GNN; 3–5 h |
| **TabPFN-TS-3** forecaster (PriorLabs tabpfn-time-series v1.1, covariate-aware) | Not tried by name. Our TabPFN v2 forecaster with features is the same idea; zero-shot slot saturated (G72, G73) | Low prior; ~1–2 h; best untried forecast candidate |
| Fine-tuned / bigger / newer foundation models | Done: TiRex, Toto, Moirai(-MoE), TimesFM-2.5/3, Timestral, t0, LimiX, TabICL, ft TabPFN | Closed |
| Recent-error correction (COSA-style) | Not possible: hidden camera never observed, forecast targets fall in the blackout | Closed |

## 3. Ranked options for the last day

| # | Option | Expected Saturday gain | Time | Recommendation |
|---|---|---|---|---|
| 1 | **Do nothing to Saturday rows**; keep v67s10final + v68hedge | 0 (no risk) | 0 | **Recommended** |
| 2 | TabPFN-TS-3 as an extra forecast member, rehearsal test with the usual bar | ≤ 0.001 overall (forecast slot saturated) | 1–2 h GPU | Only if you want one last try |
| 3 | Small graph kriging model (KITS-style) for camera D hidden | Unknown, likely negative (deep imputers overfit) | 3–5 h | Not recommended with 33 h left |

## 4. Methodology lessons (why most ideas fail here)

1. **Too few test-like days.** Rehearsals cannot see gains below ~0.005, so the bar is > 0.01; almost nothing clears it.
2. **Own-history models transfer; cross-day models don't** (G44): forecast members that learn from other days look
   better offline than on real holes.
3. **The pick-2 hedge is the biggest remaining private lever**, and it is already used (v68hedge = different Saturday
   forecast recipe, same expected score). Kaggle keeps the better of the two picks.

## Sources
- Xu et al., KITS: Inductive Spatio-Temporal Kriging with Increment Training Strategy, AAAI 2025 — https://ojs.aaai.org/index.php/AAAI/article/view/33412
- DarkFarseer: Inductive Spatio-temporal Kriging (arXiv 2501.02808) — https://arxiv.org/abs/2501.02808
- UniSTOK (arXiv 2603.05301) — https://arxiv.org/html/2603.05301v1
- Multi-layer Stack Ensembles for Time Series Forecasting (arXiv 2511.15350) — https://arxiv.org/html/2511.15350v1
- The cost of ensembling: is it always worth combining? (arXiv 2506.04677) — https://arxiv.org/html/2506.04677v2
- From Tables to Time: Extending TabPFN-v2 to Time Series Forecasting (arXiv 2501.02945) — https://arxiv.org/abs/2501.02945
- PriorLabs tabpfn-time-series — https://github.com/PriorLabs/tabpfn-time-series
