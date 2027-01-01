# MemoryArena group travel (recall check, no model)

3 trips (1 of 3 days, 1 of 5 days, 1 of 7 days), 20 travellers per agent. Earlier sessions hold the correct plans.

| Agent | Needed choices recalled | Recalled tokens |
|---|---:|---:|
| no_memory | 0% (0 of 65) | 0 |
| full_history | 100% (65 of 65) | 2,046 |
| vector_search | 68% (44 of 65) | 1,485 |
| memcache | 20% to 29% (13 to 19 of 65) | 1,054 |

For 9 of the 17 travellers who needed an earlier choice, the whole history was longer than the token limit, so a memory had to select. Needed choices recalled there: no_memory 0% (0 of 42), full_history 100% (42 of 42), vector_search 50% (21 of 42), memcache 14% to 29% (6 to 12 of 42).

MemCache compared on the same trips (needed choices recalled, lower figure, percentage points, mean with the smallest and largest difference on one trip; there are too few trips for a confidence interval):

- against no_memory: +21 (+17 to +24, 3 trips)
- against full_history: -79 (-83 to -76, 3 trips)
- against vector_search: -52 (-76 to -31, 3 trips)

## How to read this

- This check sends each request directly to the four memories. No agent, answering model or lookup tool runs, so it measures recall and not planning.
- Vector search and MemCache each recall at most 2,000 tokens. Vector search splits text into passages of up to 160 tokens, each titled with its traveller, because the embedding model reads 256.
- MemCache also limits how many facts (`RETRIEVAL_MAX_FACTS`) and past episodes it returns, and can stop below the token limit for that reason. A lower token count does not by itself mean that it is more efficient.
- "Needed choices recalled" is the share of earlier choices a request depends on that appear in the recalled text and are tied to the right person. It involves no model. Where two figures are given, a line names several travellers and the scorer cannot settle whose choice it is. The lower figure counts the choice only when the right person is the last one named before the venue, the higher one when that person is named anywhere on the line.
- These numbers are not comparable with the paper's table. Here the group's route is given to every agent, only restaurant and accommodation lookups are offered, and the stored text is an organiser's report that names the traveller on every line.
- Full history fits in the context window for these trips, so it is the expected ceiling. The question for the other memories is how close they come, and with how many tokens.

Data: MemoryArena by He et al., arXiv 2602.16313, CC-BY-4.0.

Command: `.venv/bin/python scripts/run_memoryarena.py --per-length 1`
