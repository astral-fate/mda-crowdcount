# v40all: every fix with positive evidence, in one file

Built by `scripts/build_v40all.py` on top of `submissions/v27ms.csv` (sha d72c5a45aed25b99). Output sha 34c8f070d1301d6e. Pipeline check: passed.

| # | Component | Days | Rows changed | Mean shift (people) | Evidence | Expected public effect |
|---|---|---|---|---|---|---|
| 1 | Friday hidden shrink 0.3 toward host reference | Fri | 564 | 1.213 | chain v34hshr3 | -0.002 (measured) |
| 2 | Friday hidden-future shrink 0.2 toward host reference | Fri | 322 | 0.923 | chain v34hfshr | -0.001 (measured) |
| 3 | Friday hidden cam_G = pooled TabPFN (v2+latest, 3 seeds) | Fri | 280 | 0.578 | G24 | -0.001 to -0.005 (rehearsals) |
| 4 | Saturday camera D hidden-future = GBM alone | Sat | 162 | 1.131 | v31sat, G23 | invisible (Saturday only) |
| 5 | missing GBM + partner single-minute surprise | both | 464 | 0.317 | G33 | about -0.001 (offline) |

Excluded on purpose: the sample-submission leak (scored 0.804, a trap); the camera D shrink (G23, hurt 3 of 4 D rehearsals); same-weekday D weighting (G28, within seed noise, hurt Fridays); donor gap fill for G (G34, only tested instead of pooled G, not on top of it).

Reading the public score: only Friday rows are scored there, so components 1-3 and the Friday half of 5 are visible; component 4 and the Saturday half of 5 count only on the private board.

Rebuild and verify: `python scripts/build_v40all.py` (exit 1 if a component touches undeclared rows or the check fails) and `python -m pytest tests/test_v40all.py`.
