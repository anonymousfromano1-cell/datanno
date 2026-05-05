# ASC BERTimbau Training Time

Setup: nested 5×5-fold CV, 5 Optuna trials per outer fold.
Total training runs per source: 131 (25 inner runs × 5 outer folds + 1 outer model per fold + 1 final model).

## Human annotations (train2024.csv, 1,320 texts)

| Stat | Value |
|---|---|
| Total runs | 131 |
| Total GPU train time | 4,883 s (81.4 min) |
| Avg per run | 37.3 s |
| Min run | 17.4 s |
| Max run | 89.3 s |

## LLM annotations (Qwen9B T=0.0, 1,266 texts)

| Stat | Value |
|---|---|
| Total runs | 131 |
| Total GPU train time | 5,368 s (89.5 min) |
| Avg per run | 41.0 s |
| Min run | 15.1 s |
| Max run | 69.4 s |

## Combined

| | Human | LLM | Total |
|---|---|---|---|
| GPU train time | 81.4 min | 89.5 min | **170.9 min (~2h51)** |

Times measured via HuggingFace Trainer `train_runtime` field (pure GPU training, excludes model loading between trials).
Logs: `teste/train_human.log`, `teste/train_llm.log`
