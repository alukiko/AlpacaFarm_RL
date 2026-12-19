# Data provenance

These are unchanged upstream JSON files from the official
[`tatsu-lab/alpaca_eval` dataset](https://huggingface.co/datasets/tatsu-lab/alpaca_eval/tree/main),
downloaded on 20 November 2026 for the noncommercial K06 course study.
The dataset page identifies its license as **CC BY-NC 4.0**. Attribution and
license terms remain with the original creators; this repository does not
claim ownership of the annotations.

| Local file | Official source | SHA-256 |
| --- | --- | --- |
| `raw/alpaca_farm_human_crossannotations.json` | [Human cross-annotations](https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/main/alpaca_farm_human_crossannotations.json) | `e75b70d6176cf50f8d9898065541445050e164ebce3704e6d7becf99e39ed704` |
| `raw/alpaca_eval_annotations_alpaca_eval_gpt4.json` | [Published GPT-4 annotations](https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/main/alpaca_eval_annotations_alpaca_eval_gpt4.json) | `e73710ff283d5b8f42fe176db791c8a4f4c6eea9641ccbc6117667110848538c` |

The human file is the analysis source. The GPT-4 file is retained to reproduce
the pair-overlap audit that ruled out a direct judge comparison. It is not used
to claim GPT-4 accuracy on these human-labeled pairs. The generated results
are in [`../results/`](../results/).

## Saved judgments

Each presentation of an answer pair counts once, including repeats and reversed
orders. The totals count neither unique questions nor API requests. Each GPT
log contains batches of ten choices. Analyses that reuse the same judgments
do not add to the counts.

| Experiment | Log files | Pair presentations | Valid choices | Analysis |
|---|---:|---:|---:|---|
| [First Qwen3 CPU experiment](generated/) | 3 | 300 | 300 | [CPU control](../results/pilot_controls/) |
| [Seven judges, 16 settings and 273 new questions](judge_trials/) | 18 | 7,992 | 7,990 | [Trials](../docs/judge_trials.md) |
| [Five seeds and a control repeat](seed_panel/) | 48 | 4,800 | 4,800 | [Seed comparison](../results/judge_panel/seed_overview.csv) |
| [GigaChat-3-Ultra](ultra_panel/) | 1 | 600 | 600 | [All judges](../results/ultra_panel/judges.csv) |
| [Five GPT versions](gpt_panel/) | 15 | 3,000 | 2,999 | [Individual decisions](../results/ultra_panel/decisions.csv) |
| **Total** | **85** | **16,692** | **16,689** | [All 13 judges](../docs/judge_comparison.md) |

The [main comparison](../docs/judge_comparison.md) uses 6,750 presentations
from 23 of these logs. The other logs cover the separate CPU control, alternative
instructions and temperatures, the 273 new questions and the seed study.
The directory name `ultra_panel` is retained for existing links. Its
[decisions table](../results/ultra_panel/decisions.csv) covers all 13 judges.

Two missing choices belong to GigaChat-3-Lightning in different settings and
one to GPT-6 Luna. The [voting analysis](../docs/committee.md) combines saved
choices on the same 200 pairs. The [offline checker](../scripts/check_submission.py)
rebuilds the analyses without contacting a model provider.
