# MemoryArena comparison and application tutor: reviewed plan

Branch: `memoryarena-tutor`, cut from `episode-facts` at `d533903`.

## Goal

1. Measure MemCache against naive agents on a public benchmark, with every agent
   built on LangGraph.
2. Provide a college application tutor that a student chats with, showing a naive
   agent and a MemCache agent side by side on the same messages.

## Status on 1 January 2027

Both parts are built, the unit tests pass, and both have run with the real MemCache. The
first measurement showed MemCache recalling 20% to 29% of the needed choices against 68%
for plain vector search at the same token limit. The causes were in MemCache's retrieval
and extraction. The user then asked for them to be fixed (T5). On twelve trips MemCache
now recalls 72% to 73% and plain vector search 65% (see After T5). The tutor works. Its
comparison below was made before the fix and has not been repeated. No answering model
has been run on the benchmark.

## What the benchmark is

[MemoryArena](https://arxiv.org/abs/2602.16313) (February 2026) scores agents on
chains of dependent tasks, where a later task can only be solved with something
learned in an earlier one. The dataset is CC-BY-4.0. The code repository states no
licence, so this project has its own runner and scorer and downloads the data at run
time. Nothing from that repository is committed here.

The harness runs the **group travel** family: 270 trips and 1,869 travellers. A first
traveller has a confirmed plan. Each later traveller joins with a request such as
"for dinner on the second day, I want to join Bart" or "a stay that costs at least
20% more than Emma's". Checks made on the data:

- Only breakfast, lunch, dinner and accommodation ever differ from the first
  traveller's plan. Transportation and attractions never do.
- 10,919 slots differ from the first plan under the strict comparison, and 5,521 of
  them refer to an earlier traveller.
- All 1,869 correct plans score 100% with the scorer written here.
- The published similarity rule (0.7) accepts a random wrong restaurant in 771 of
  5,906 trials when the city carries a state name. The strict comparison does not.

## Decisions

The review procedure asks one question per decision. The user chose the benchmark
(decision 1) and asked for the work to continue without further questions, so the
recommended option was taken for the rest. Each is reversible on this branch.

| # | Decision | Taken | Main alternative |
|---|---|---|---|
| 1 | Benchmark | MemoryArena (chosen by the user) | LoCoMo |
| 2 | Family | Group travel | Shopping needs a 5.5 GB product file; search needs a 100,000 document index; mathematics and physics need a judge model |
| 3 | Scope | Both deliverables, one shared agent package | Two separate agent stacks |
| 4 | Agents | One LangGraph graph, four interchangeable memories | Four graphs |
| 5 | Model calls | The official `anthropic` SDK inside graph nodes | LangChain wrappers, which can send settings that current models reject |
| 6 | Model | `claude-opus-5-6` at medium effort, with flags. Local Ollama when no key is present | A cheaper default, which is the user's choice to make |
| 7 | How plans enter memory | An organiser's report that names the traveller on every line, the same text for every memory | First-person text, from which MemCache lost who chose what (finding 8) |
| 8 | Token budget | 2,000 for vector search and for MemCache, the service default, with a flag | MemoryArena's three chunks of up to 2,048 tokens |
| 9 | Headline score | Strict venue and city match on slots that need memory, published score beside it | Published score only |
| 10 | Comparison | Fixed sample and seed; only trips every agent completed; paired 95% intervals from ten trips on, the range per trip below that | Averages over whatever finished |
| 11 | Cost control | A Claude run is refused without `--max-usd` | A warning |
| 12 | Tutor transcripts | SQLite file, replayed into the naive memories at start | In-process only, which would erase the naive agents' memory on restart and bias the demo |
| 13 | Frontend | FastAPI with streamed JSON lines and one static page | Extending the Streamlit page, which cannot stream two agents independently |
| 14 | Tutor names | Set through `PATCH /profile/{id}` under an opaque user id | Using the name as the id, which conflicts because a name has one owner |
| 15 | Settings | `app/config.py` ignores settings it does not know, so `ANTHROPIC_API_KEY` can sit in `.env` | Refusing them, which stopped the application from starting. A misspelled setting is now ignored without a message |
| 16 | Claude refusals | Server-side fallback to another Claude model is on | An error in that agent's column |

## Architecture

```
                    agents/  (shared)
   +------------------------------------------------------+
   |  graph.py    recall --> think --> END                |
   |                          ^  |                        |
   |                          |  v                        |
   |                          tools                       |
   |                                                      |
   |  memory.py   NoMemory | FullHistory | VectorSearch | MemCache
   |              (LangGraph Store holds the middle two)  |
   |  llm.py      ClaudeModel | OllamaModel               |
   |  service.py  health, fact counts, name owners, delete |
   +------------------------------------------------------+
          ^                                   ^
          |                                   |
   evals/memoryarena/                      tutor/
   dataset  download, checksum             store     SQLite transcripts
   travel   lookups, parse, score          prompts   prompt, example student
   runner   sequence, budget, resume       service   two agents, filing
   report   tables, intervals              server    API and event stream
                                           static/   one page
```

The model, prompt and tools are the same for every agent. The recalled text is the
only difference. It is placed in the newest user message, after the cached system
prompt, and it is not kept in the conversation history.

Benchmark sequence for one trip and one agent:

```
remember(first traveller's confirmed plan)
for each later traveller:
    recall(request) -> think <-> lookups -> plan      skipped in the recall check
    score(plan, gold), and check the recalled text
    remember(request + the agent's own plan)          mistakes carry forward
```

Tutor sequence:

```
student message --+--> naive agent    --> streamed reply
                  +--> MemCache agent --> streamed reply
end session ------+--> naive memory stores the transcript at once
                  +--> MemCache files it in the background

open --> filing --> filed (with a fact count)
            |
            +----> failed --> filing (retry)
```

## Scoring

- **Needed choices recalled**: of the earlier choices a request depends on, the share
  present in the recalled text and tied to the right person. All needed choices are
  counted together, so a traveller who needs more of them weighs more. No model or agent
  is involved. MemCache's summaries can name several travellers in one line. The report
  then gives two figures: the lower counts the last person named before the venue, the
  higher counts anyone named on the line.
- **Changed slots right**: of the slots where the correct plan differs from the first
  traveller's plan, the share the agent filled correctly. It is averaged over
  travellers and then over trips, and also shown separately for slots that need memory
  and slots that do not.
- **Published similarity score**: the same with the paper's 0.7 rule.
- **Traveller and trip pass**: every slot correct.

The report also gives recalled tokens, input tokens, cost and time per traveller.

The numbers cannot be compared with the paper's table. The agents are told the group's
route, only restaurant and accommodation lookups are offered, the stored text is an
organiser's report, the token budget is 2,000, and the embedding model is MiniLM.

Full history fits in the context window for these trips, so it is the expected ceiling
for accuracy. The claim under test is MemCache against vector search at the same
budget, and accuracy for each token read.

## Review findings

1. [P1] (confidence 9/10) `app/services/fact_extraction.py` reads only `role == "user"`
   turns, so a plan stored as an assistant turn would be lost. Resolved by decision 7.
2. [P1] (confidence 9/10) `app/workers/tasks.py` can skip a session after the API has
   answered 202. Both products count the stored facts, retry, and report failure.
3. [P1] (confidence 8/10) Paid runs can cost more than expected. Resolved by
   decision 11 and by a check before each trip.
4. [P2] (confidence 9/10) Sharing the service's embedder between threads caused a
   deadlock. The naive memory keeps its own instance, and one lock covers the API's and
   the worker's embedders when they run in one process.
5. [P2] (confidence 8/10) `evals/longmemeval/runner.py` already had checkpoint code. It
   moved to `evals/checkpoint.py` and both runners use it.
6. [P2] (confidence 8/10) A name has one owner in the database. The benchmark refuses
   to start when a traveller's name belongs to a user outside the evaluation, and the
   tutor uses decision 14.
7. [P1] (confidence 9/10) `retrieval_max_facts` is 15. This was expected to matter on
   seven-day trips. The measurement shows a loss at every trip length (see Results so
   far). T5 changed this after the first measurement. Its settings were chosen with the three
   trips of that measurement, so results on other trips are reported separately.

An independent reviewer (a second Claude agent without this conversation) read the plan
before the harness was built. It raised eight points and all were accepted:

8. MemCache writes facts as "The user ...", so first-person text from several travellers
   loses who chose what. Tested with the real service and `qwen3:14b`: 1 of 16 and 1 of
   19 facts named the traveller. With the organiser's report, 11 of 12 did. **This is a
   limitation of MemCache in conversations with more than one speaker. The wording
   avoids it here and does not fix it.**
9. Full history is the ceiling, so the claim had to be narrowed (see Scoring).
10. An episode without facts must count as a failed store, not as forgetting.
11. The existing demo reset does not suit the tutor. `agents/service.py` has its own
    `delete_user`, limited to `demo-ui-` users.
12. Names are unique across the database (finding 6).
13. Vector passages must carry the traveller's name and fit the 256 tokens the embedding
    model reads.
14. The published score is lenient, so the strict one is the headline (decision 9).
15. Small samples need paired comparisons on complete trips (decision 10).

## Results so far

### Recall check with MemCache

Three trips (one each of 3, 5 and 7 days, 20 travellers, 65 needed choices), with
correct plans in memory. No answering model, no agent and no cost. The report is
`evals/results/memoryarena-2026-12-30.md`.

| Memory | Limit | Needed choices recalled | Recalled tokens |
|---|---:|---:|---:|
| no memory | none | 0% (0) | 0 |
| full history | none | 100% (65) | 2,046 |
| vector search | 2,000 | 68% (44) | 1,485 |
| MemCache | 2,000 | 20% to 29% (13 to 19) | 1,054 |

MemCache recalled less than vector search on each of the three trips. Three trips are
too few for a confidence interval. A second run found 17 to 19. Its facts were nearly
the same; the episode summaries, which a small local model writes, were worded
differently. Where the whole history fits in the limit, vector search returns all of it.
Where it does not (42 of the 65 choices), vector search recalled 21 and MemCache 6 to 12.

### Why MemCache lost before T5

One further run stored the three trips once and tried several ways of choosing from the
same facts. Every figure is the share of the 65 needed choices, by token limit.

| Selection | 500 | 1,000 | 2,000 |
|---|---:|---:|---:|
| MemCache before T5 (at most 15 facts) | 12% | 26% | 26% |
| MemCache, at most 60 facts | 2% | 9% | 68% |
| MemCache, at most 200 facts | 2% | 6% | 40% |
| MemCache's facts, most similar first, until the limit is reached | 11% | 43% | 71% |
| the same, with one search per line of the request | 23% | 45% | 72% |
| vector search as measured | 6% | 23% | 68% |
| vector search, with one search per line of the request | 29% | 55% | 89% |

- 60 of the 65 choices (92%) were stored as facts. 43 of the 48 misses were stored and
  not returned, and 5 were never stored.
- The limit of 15 facts stopped MemCache at about half of its token limit.
- A higher limit alone was not a fix. Facts were sorted oldest first before the token
  limit was applied, so newer relevant facts were dropped. This is why 200 facts do worse
  than 60, and 60 worse than 15 at the smaller limits.
- Fact extraction output was cut at `fact_extraction_num_predict` (1,024) in two of the
  seven-day trip's sessions. The remaining facts were stored as if they were complete.
- Better selection brings MemCache level with plain vector search, not ahead of it.
  Vector search over the original text gains more from the same change. The benchmark
  text favours it, because every line names its traveller.

### After T5

Twelve trips, four each of 3, 5 and 7 days, 81 travellers, 288 needed choices.
Each trip was stored once with the new extraction limits. Every row reads the same stored
sessions. Three trips are those of the first measurement, which were used to choose the
settings. The other nine were not used for that.

| Selection | 500 | 1,000 | 2,000 |
|---|---:|---:|---:|
| MemCache before T5 | 11% | 18% to 21% | 21% to 26% |
| MemCache after T5 | 24% | 36% to 38% | 72% to 73% |
| vector search as measured | 12% | 33% | 65% |
| vector search, best match to the request or any line | 12% | 35% | 70% |
| vector search, results from each line in turn | 26% | 52% | 81% |

On the nine trips not used to choose settings, at 2,000 tokens: MemCache 19% to 24% before
and 70% to 71% after, vector search 65%, and 79% with results from each line in turn. On
all twelve, the lead over plain vector search is 5 percentage points (95% interval -1 to
+11), so it is not established.

- Of the needed choices, 285 of 288 were stored as facts.
- The last two rows are vector search with a change similar to MemCache's. Taking the
  best passages of each line in turn recalls more than MemCache. Going further needs the
  original passages beside the facts.
- The review of T5 changed the selection code while the trips were being stored. The
  final code was then run on the logged facts, episodes and graph lines. As a check, the
  same replay of the code that made the log returned the same lines in 485 of 486 of its
  results.
- A search over 200 facts takes 4 ms for a one-line request and 8 ms for ten lines when
  the user has 300 facts, and 6 ms and 19 ms with 10,000. Before T5, 15 facts took 4 ms and
  6 ms.

### The project's own scenarios after T5

One repetition per row, real local models, temporary databases. Each scenario was stored
once and read by the earlier and the current selection. Both answered every question
correctly and both contexts held every planted fact.

| Scenario | Sessions | Tokens before | Tokens after |
|---|---:|---:|---:|
| Failure recall | 10 | 422 | 594 |
| Identity and preferences | 10 | 874 | 1,191 |
| Goal lineage | 10 | 217 | 360 |
| Passing mention | 10 | 239 | 239 |
| Passing mention | 25 | 600 | 626 |
| Passing mention | 50 | 215 | 263 |

Most of the added facts do not concern the question. A request that needs one or two facts
gains nothing from the additional text, and it costs up to 66% more tokens here. Two of the
lines added at 50 sessions are identical, because facts from repeated conversations are
not merged.

### Vector search on 15 trips

Five trips each of 3, 5 and 7 days, 100 travellers, 334 needed choices. MemCache was not
part of this run.

| Memory | Limit | Needed choices recalled | Recalled tokens |
|---|---:|---:|---:|
| full history | none | 100% | 1,999 |
| vector search | 2,000 | 67% | 1,470 |
| vector search | 1,000 | 34% | 865 |
| vector search | 500 | 13% | 463 |

### Tutor with the real MemCache, before T5

The example student was loaded, asked the three example questions, and deleted, with
`qwen3:14b` answering. The three past sessions were filed with 31 facts. One misstates
what the student said: the teacher's remark that the essay "could be anyone's" became
"could be about anyone's experience". The others match. One student and one local model show how the tutor behaves; they do not
measure which memory is better.

| Question | Vector search (863 tokens) | MemCache |
|---|---|---|
| What is left, and by when? | Case Western, Purdue and the essay | Purdue, the essay and the January 3 date. Case Western is named only as part of "both applications" (243 tokens) |
| Which SAT score, and why did the list change? | 1450; Northwestern dropped after the cost check | 1450; Northwestern dropped, with no reason given (467 tokens) |
| What has to stay in the essay? | The calls to the city | The calls to the city (345 tokens) |

The student's whole history is 863 tokens, so vector search returned all of it. The
example does not yet show what happens when a history is too long for that.

What the notes under each answer showed:

- `retrieval_fact_similarity_threshold` (0.25) removed needed facts while most of the
  2,000 tokens were unused: "still has to finish the application for Case Western" at
  0.240, and "Northwestern costs $31,000 a year" at 0.216.
- The session in which the student only asked questions was filed as four facts, such as
  "The user is asking which SAT score they should send." When the first question was
  asked again in the next session, one of those was among the three facts recalled, and
  MemCache's answer left out Case Western.
- One episode summary said that 120 words had to be cut. The student had said 710 words
  with a limit of 650. MemCache's later answer repeated the 120.

Deleting the student removed every trace from Postgres, Redis, Neo4j and the tutor's own
file.

Estimated cost of the smallest Claude comparison (3 trips, 20 travellers, 4 agents):
7 to 17 US dollars at list prices, assuming 3 to 10 lookups and 2,500 to 7,000 output
tokens per traveller. No Claude call has been made, so the assumption is untested.

## Test coverage

```
CODE PATHS                                          USER FLOWS
agents/llm.py                             [done]    Tutor                          [done]
  Claude: text, tool call, refusal, cut-off,          open page, choose student
    API error, usage and cost, key in .env            send, both replies stream
  Ollama: text, tool call, server down                double send is refused
agents/memory.py                          [done]      one agent fails, other completes
  none; full history order; vector budget and         end session, filing then filed
    user isolation; MemCache retry, no facts          filing fails, retry works
agents/graph.py                           [done]      reload restores the session
  no tools; tool loop; unknown tool; bad arguments;   example student loads
    tool error; step limit; memory not in history     delete a student
evals/memoryarena                         [done]      empty and very long message
  checksum mismatch; parse variants; gold scores      other sites cannot call the API
    100%; budget stop; resume; one agent failing;
    report tables and intervals                     [integration]                 [done]
tutor/store.py                            [done]      count facts, find name owners
  order, restart, delete, status changes              delete removes every tier
```

The page was checked in a browser at desktop and phone width against stand-in memories
and a stand-in model: both replies, the token bars and notes, an error in one column,
a failed filing and its retry, HTML in a message, and the delete dialog. It was then used
with the real MemCache and `qwen3:14b`: load the example, ask, end a session, start the
next one, and delete the student.

## Failure modes

| Path | Realistic failure | Handled | Tested | Visible to the user |
|---|---|---|---|---|
| Claude call | Rate limit or lost connection | SDK retries, then a typed error | Yes | Message in that agent's column |
| Claude call | Refusal | Server-side fallback, then a typed error | Yes | Same |
| MemCache recall | Databases down | Error for that agent only | Yes | Same |
| MemCache ingest | Nothing stored after a 202 | Three attempts, then `failed` | Yes | Status with a retry button |
| Benchmark | Process stops midway | A row is saved for each agent and trip | Yes | `--resume` |
| Benchmark | Little disk space | Refuses to start below 5 GB | Yes | Message with the free space |
| Download | File changed upstream | Checksum refuses it | Yes | Error names the file |
| MemCache ingest | Extraction output cut short, part of the facts lost | Partly. The limits are higher since T5, the complete facts are kept, and the session counts as filed | Yes | No. The service logs a warning |

The last row occurred in two sessions of the first benchmark run. Both fit within the
limits set in T5. A longer session can still exceed them.

## Not in scope

- Other MemoryArena families, for the reasons in decision 2.
- The limitation in finding 8. Facts do not record who said them when a conversation has
  several speakers.
- Returning the original passages beside the facts (see After T5).
- Merging identical facts, and returning fewer facts when a request needs only one or two.
- Accounts and authentication for the tutor. It binds to 127.0.0.1, and anyone with
  access to the machine can open any student.
- Live admissions data. The tutor tells students to confirm deadlines with the college.
- Deployment.

## What already exists and is reused

`frontend.demo_runtime.bootstrap` (in-process API), `evals.runner.reset_prefix_data`,
`evals.scoring.count_tokens`, and the LongMemEval checkpoint code, which moved to a
shared module.

## Order of work

`agents/` came first. `evals/memoryarena/` and `tutor/` then share no files, so they
could have run in parallel; they were built one after the other.

- [x] `agents/`: models, memories, graph, service helpers
- [x] `evals/checkpoint.py` and `evals/memoryarena/`, with `scripts/run_memoryarena.py`
- [x] `tutor/`: transcripts, two-agent service, server, page
- [x] Unit tests, lint, and the page checked in a browser with stand-ins

## Implementation Tasks

Synthesized from this review's findings. The times assume a working database stack.

- [x] **T1 (P1)** `agents/service.py`: run the integration tests on real stores
  - Surfaced by: tests. `delete_user`, `fact_count` and `names_in_use` had never run
    against Postgres and Neo4j.
  - Result: 4 passed. The first run found that Neo4j rejected the query in `delete_user`
    that collects a user's names, so deleting a student failed. The query is corrected.
    The test data also lacked the required episode times.
  - Files: `tests/test_agents_service.py`
  - Verify: `.venv/bin/python -m pytest tests/test_agents_service.py -m integration`
- [x] **T2 (P1)** `evals/memoryarena`: measure MemCache in the recall check
  - Surfaced by: findings 7 and 8.
  - Result: MemCache recalls less than vector search at 2,000 tokens; see Results so far.
    The smaller limits were measured on one stored copy of the trips instead of with
    three separate runs. Reading the misses also showed that the scorer undercounted
    MemCache and that the report called a range over three trips a 95% interval. Both
    are corrected.
  - Files: `evals/results/`, `evals/memoryarena/travel.py`, `runner.py`, `report.py`
  - Verify: `.venv/bin/python scripts/run_memoryarena.py --per-length 1`
- [x] **T3 (P1)** `tutor`: run the example student through the real MemCache
  - Surfaced by: tests. The page and service had only met stand-ins.
  - Result: every step works; the answers are compared in Results so far.
  - Files: `tutor/`
  - Verify: open the page, load the example, ask its three questions, delete the student
- [ ] **T4 (P2)** `evals/memoryarena`: run the smallest comparison with an answering model
  - Surfaced by: finding 3. The cost estimate is untested.
  - Files: `evals/results/`
  - Verify: `--model qwen3:14b --per-length 1` first, then Claude with `--max-usd`
- [x] **T5 (P1)** `app/`: correct how MemCache selects and stores facts
  - Surfaced by: the MemCache results.
  - Change: up to 15 of the nearest facts keep their place ahead of failures, episodes and
    the graph. Room that every section leaves is filled with more facts, most similar
    first, down to a similarity of 0.15, and the facts are then shown in date order. Each
    line of a request is searched as well as the whole. Extraction has higher limits and
    logs what it drops.
  - Different from the proposal: questions are still stored, and rank behind statements. A
    stricter extraction prompt removed 14 of 23 question facts on 12 LongMemEval sessions
    and also lost details that no other fact held. Extraction that is cut short is
    reported and not retried.
  - Result: see After T5. For a one-line request, whatever the earlier code returned
    without cutting is still returned, apart from questions. This held in 3,000 random
    comparisons of the two versions.
  - Files: `app/services/retrieval.py`, `app/services/postgres_store.py`,
    `app/services/fact_extraction.py`, `app/config.py`
  - Verify: `.venv/bin/python scripts/run_memoryarena.py --per-length 4`

## GSTACK REVIEW REPORT

| Review | Trigger | Why | Runs | Status | Findings |
|--------|---------|-----|------|--------|----------|
| CEO Review | `/plan-ceo-review` | Scope and strategy | 0 | not run | none |
| Codex Review | `/codex review` | Independent second opinion | 0 | not run (Codex is not installed) | none |
| Outside Voice | Claude subagent | Independent plan challenge | 1 | issues found | 8 points, all accepted |
| Eng Review | `/plan-eng-review` | Architecture and tests (required) | 1 | issues open | 7 issues, 0 critical gaps |
| Design Review | `/plan-design-review` | Interface gaps | 0 | not run | none |
| DX Review | `/plan-devex-review` | Developer experience gaps | 0 | not run | none |

**VERDICT:** NOT CLEARED. All findings are folded into the plan and T1 to T3 and T5 are
done. T4 is open and two items wait for the user; eng review required.

**UNRESOLVED DECISIONS:**
- Decisions 2 to 16 were taken without a question each. Any of them can be overturned.
- Whether to run the paid Claude comparison, and with what spending limit.
