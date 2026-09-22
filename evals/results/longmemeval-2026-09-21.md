# LongMemEval_S, 2026-09-22

Scores are from a 50-question stratified sample answered and judged by a local qwen3:14b model, so absolute numbers are not comparable to the paper's leaderboard (frontier answerers, full 500 questions). The relative comparison between conditions is the measurement. full_transcript is omitted because a LongMemEval_S haystack is roughly 115k tokens, beyond reasonable local answering; no_memory is omitted because the comparison of interest is between retrieval systems. Third-party memory systems can be added later as further conditions under this same answerer and judge.

## Accuracy by ability

| Ability | memcache | naive_rag |
|---|---|---|
| single-session | 50% (n=10) | 80% (n=10) |
| multi-session | 10% (n=10) | 30% (n=10) |
| temporal-reasoning | 10% (n=10) | 30% (n=10) |
| knowledge-update | 30% (n=10) | 90% (n=10) |
| abstention | 90% (n=10) | 70% (n=10) |
| **overall** | 38% (n=50) | 60% (n=50) |

## Cost

| Condition | mean context tokens | mean answer latency (s) |
|---|---|---|
| memcache | 1006 | 47.6 |
| naive_rag | 1135 | 56.9 |
