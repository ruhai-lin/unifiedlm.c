# research/

Tracked research code (convention agreed 2026-12-03, see AGENTS.md). Each experiment writes
`outputs/research/<run>/manifest.json` with the git commit, a hash of any uncommitted diff, argv and config.

| File | What |
| --- | --- |
| `train.py` | FineWeb-Edu trainer: WSD schedule, research variants, manifest, address/forgetting diagnostics |
| `addressing.py` | relu2 (standard) and softmax-with-null addressing, learned temperature |
| `queue.sh` | run a list of `train.py` jobs one after another on one GPU |
| `gradcheck.py` | kernel vs float64 reference gradients (incl. log_rate) on a trained checkpoint |
| `stepprof.py` | time and memory profile of one training step |
| `initstats.py` | address statistics at initialization (participation, entropy, null mass, key gradient) |
| `babylm_stage_ab/` | the scripts the BabyLM stage A/B runs used (2026-11-27 to 11-29), kept as run; they expect to sit in `scripts/` |

Analysis and plans: the Claude Docs "UnifiedLM 独立分析" and "FlashUnifiedLM：FineWeb 实验前的数学与设计确认".
