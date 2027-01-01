# MemoryArena group travel (recall check, no model)

12 trips (4 of 3 days, 4 of 5 days, 4 of 7 days), 81 travellers per agent. Earlier sessions hold the correct plans.

| Agent | Needed choices recalled | Recalled tokens |
|---|---:|---:|
| memcache | 72% to 73% (208 to 211 of 288) | 1,730 |
| no_memory | 0% (0 of 288) | 0 |
| full_history | 100% (288 of 288) | 2,063 |
| vector_search | 65% (188 of 288) | 1,470 |

For 37 of the 68 travellers who needed an earlier choice, the whole history was longer than the token limit, so a memory had to select. Needed choices recalled there: memcache 61% to 63% (115 to 118 of 188), no_memory 0% (0 of 188), full_history 100% (188 of 188), vector_search 47% (88 of 188).

MemCache compared on the same trips (needed choices recalled, lower figure, percentage points, 95% bootstrap interval):

- against no_memory: +77 (+68 to +86, 12 trips)
- against full_history: -23 (-32 to -14, 12 trips)
- against vector_search: +5 (-1 to +11, 12 trips)

## How to read this

- This check sends each request directly to the four memories. No agent, answering model or lookup tool runs, so it measures recall and not planning.
- Vector search and MemCache each recall at most 2,000 tokens. Vector search splits text into passages of up to 160 tokens, each titled with its traveller, because the embedding model reads 256.
- MemCache returns facts only above a minimum similarity and limits how many past episodes it returns, so it can stop below the token limit. A lower token count does not by itself mean that it is more efficient.
- MemCache searches its facts with the whole request and with each of its lines. Vector search uses the whole request only, as a simple agent would. It would also recall more if it searched line by line.
- "Needed choices recalled" is the share of earlier choices a request depends on that appear in the recalled text and are tied to the right person. It involves no model. Where two figures are given, a line names several travellers and the scorer cannot settle whose choice it is. The lower figure counts the choice only when the right person is the last one named before the venue, the higher one when that person is named anywhere on the line.
- These numbers are not comparable with the paper's table. Here the group's route is given to every agent, only restaurant and accommodation lookups are offered, and the stored text is an organiser's report that names the traveller on every line.
- Full history fits in the context window for these trips, so it is the expected ceiling. The question for the other memories is how close they come, and with how many tokens.

Data: MemoryArena by He et al., arXiv 2602.16313, CC-BY-4.0.

Command: `.venv/bin/python scripts/run_memoryarena.py --per-length 4`

The MemCache rows come from a run that stored the trips while the selection code was still
under review. The final selection code was then applied to the stored facts, episodes and
graph lines of that run. Details are in
`docs/superpowers/plans/2026-12-30-memoryarena-and-tutor.md`, section "After T5".
