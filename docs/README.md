# `docs/` index

Start with the technical report, then the ablation log. Everything else is supporting detail, kept as written during
the competition (dates in each file).

## Report and evidence

| File | What it holds |
|---|---|
| [`paper/main.pdf`](paper/main.pdf) | Technical report (source `paper/main.tex`; figures from `scripts/paper_figures.py`) |
| [`paper/data/`](paper/data) | Data behind the figures: public chain, Kaggle submission export, Saturday tests |
| [`ablation_log.md`](ablation_log.md) / [`.json`](ablation_log.json) | Every experiment (G-numbers) and leaderboard reading, with its verdict |
| [`saturday_scorecard.md`](saturday_scorecard.md) | The private-board (Saturday) model per hole kind and why |
| [`saturday_audit.md`](saturday_audit.md) | Plausibility audit of the final Saturday rows |
| [`saturday_research_brief.md`](saturday_research_brief.md) | Last-day literature scan for further Saturday gains |

## Data and analysis

| File | What it holds |
|---|---|
| [`data_explained.md`](data_explained.md) | The data in plain words |
| [`eda.md`](eda.md) + [`eda/`](eda) | Exploratory analysis and figures (daily profiles, prayer event study, camera relations) |
| [`feature_engineering.md`](feature_engineering.md) | Features derived from the EDA |
| [`error_analysis.md`](error_analysis.md), [`root_causes.md`](root_causes.md) | Where the remaining error is |
| [`competition_facts.md`](competition_facts.md) | Everything the host stated about the task and rules |

## Validation and leaderboard

| File | What it holds |
|---|---|
| [`validation_v2.md`](validation_v2.md), [`version_comparison.md`](version_comparison.md) | Rehearsal design and how well it predicts the board |
| [`public_benchmark.md`](public_benchmark.md), [`leaderboard_story.md`](leaderboard_story.md) | What the public board told us and how much to trust it |
| [`decision_probes.md`](decision_probes.md) | Probes used to decide Saturday choices from Friday readings |
| [`handoff/04_probe_ledger.md`](handoff/04_probe_ledger.md) | Every Friday probe and its reading |

## Literature

| File | What it holds |
|---|---|
| [`related_work.md`](related_work.md), [`lit_review_2026.md`](lit_review_2026.md) | Crowd-count forecasting, virtual sensing, imputation |
| [`external_data_and_approaches.md`](external_data_and_approaches.md), [`ieee_lessons.md`](ieee_lessons.md) | Outside datasets reviewed; TrafficFlowBench lessons |

## Project records

| File | What it holds |
|---|---|
| [`handoff/`](handoff) | State, rules, submission runbook, model choices, next steps, file map |
| [`HANDOFF.md`](HANDOFF.md), [`MADINAH_HANDBOOK.md`](MADINAH_HANDBOOK.md) | Running project log and handbook |
| [`competition_audit_20261107.md`](competition_audit_20261107.md) + [`audit_20261107/`](audit_20261107) | External audit of submissions and fixes |
| [`huggingface/README.md`](huggingface/README.md) | Model card of the Hugging Face weights repository |
| [`overnight_report.md`](overnight_report.md), [`superpowers/`](superpowers) | Automated overnight runs; design specs and plans |
