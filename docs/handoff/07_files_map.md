# 7. Files map

| Path | What |
|---|---|
| `.env` | secrets (never print) |
| `data/raw/train.csv`, `test.csv`, `sample_submission.csv` | competition data; `test.csv` rows with an `id` are the holes (cols: id, recording, unit, kind, minute_of_day, now_minute_of_day …) |
| `data/external/` | Rawdah schedule (`rawdah_schedule_nov2026.json`), leaderboard snapshots, outside crowd data |
| `submissions/*.csv` | every built file. Finals: `v66s10final`, `v67s10final`, `v36shr`. Probes: `lb*`, `lbf_*`, `lbg_*`, `lbm_*`, `lbh_*` |
| `configs/*.yaml` | one per submission; `built_by` marks post-hoc builders (run.py refuses generic rebuilds of these) |
| `run.py` | pipeline entry; `python run.py check --config configs/<name>.yaml` validates a submission |
| `src/` | features (`features.py`), pipeline (`pipeline.py`), models |
| `scripts/build_v60.py` | `write()` helper used by all later builders (asserts only Friday rows changed, writes CSV + config + manifest) |
| `scripts/build_v61.py` … `build_v67.py` | combined final builders — copy `build_v67.py` for the next one |
| `scripts/build_lb_*.py` | probe builders (see `04_probe_ledger.md`) |
| `scripts/rebuild_finals.py` | rebuilds older finals from parents and verifies equality |
| `experiments/exp_*.py` | all experiments (G-numbers in `docs/ablation_log.md`) |
| `experiments/limix_wrap.py`, `exp_limix_hidden.py` | LimiX (G63, failed); checkpoints in `F:/limix` |
| `logs/` | experiment logs and saved predictions (`tabpfn_gen_{BG,D}_preds.pkl`, `limix_hidden_16M.csv`) |
| `models/manifests/*.json` | provenance of each built file |
| `tests/` | `python -m pytest tests/ -q` |
| `docs/handoff/` | **this folder** |
| `docs/HANDOFF.md` | long running handoff with dated notes (append a dated bullet after each event) |
| `docs/ablation_log.md` / `.json` | every experiment and submission |
| `docs/saturday_scorecard.md` | the Saturday model and why |
| `docs/competition_facts.md`, `docs/competition_pages_*.json` | rules and timeline |
| `docs/data_explained.md`, `docs/MADINAH_HANDBOOK.md` | plain-language guide and big handbook |
| `docs/figures/` | explainer figure + builders |

Machine: Windows 11, Git Bash + PowerShell, RTX 2060 6 GB, Python with LightGBM, CatBoost, TabPFN (v2–v3.5),
Chronos-2, TimesFM-2.5, Moirai-2, triton-windows 3.7.1. D: nearly full, F: has space.
