"""Configuration via environment variables. Replace placeholder values with real credentials."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings. Uses env vars with sensible defaults for local dev."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        # `.env` also holds keys for other tools, such as ANTHROPIC_API_KEY.
        extra="ignore",
    )

    # API authentication - comma-separated valid keys
    api_keys: str = "dummy-api-key-123"

    # L1 Redis
    redis_url: str = "redis://localhost:6379/0"
    redis_session_ttl_seconds: int = 86400  # 24 hours
    redis_max_messages_per_session: int = 200

    # L2 PostgreSQL
    postgres_url: str = "postgresql://memcache:memcache@localhost:5432/memcache"

    # L3 Neo4j
    neo4j_uri: str = "neo4j://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "dummy-neo4j-password"

    # Summarization (Ollama)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    # Ollama's own default (4096) truncated about 1 in 7 LongMemEval sessions.
    summarization_num_ctx: int = 8192
    # Optional: sent as Authorization Bearer for hosted/custom gateways; local Ollama ignores it
    ollama_api_key: str = "dummy-ollama-api-key"

    # Demo agent
    demo_memcache_base_url: str = "http://localhost:8000"
    demo_memcache_api_key: str = "dummy-api-key-123"
    demo_ollama_base_url: str | None = None
    demo_ollama_model: str | None = None
    demo_ollama_api_key: str | None = None

    # Celery (defaults share Redis host; use different DB index if you want isolation)
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/0"

    # Embedding
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384

    # spaCy NER
    spacy_model: str = "en_core_web_sm"

    # Retrieval defaults
    retrieval_max_recent_messages: int = 10
    retrieval_max_episodes: int = 5
    retrieval_max_graph_facts: int = 10
    retrieval_default_max_tokens: int = 2000
    # Cosine-similarity floor for L2 episode recall.
    #
    # Calibrated against the default embedding model (all-MiniLM-L6-v2), whose
    # query-to-summary similarities are far lower than the 0.7 that was here
    # before: measured 0.237-0.673 for genuinely relevant pairs and -0.085-0.200
    # for irrelevant ones. A 0.7 floor sits above the *maximum* achievable score,
    # so every episode was filtered out and L2 recall never returned anything.
    # 0.25 clears the observed distractor ceiling with margin while keeping
    # relevant episodes. Retune if you change `embedding_model` — the scale is
    # model-specific, not universal.
    retrieval_similarity_threshold: float = 0.25
    # Cross-session recall: episodes lose half their ranking weight every N days,
    # so recent context wins ties without discarding strong older matches. Applied
    # to ordering only — never to the threshold above.
    retrieval_recency_half_life_days: float = 30.0
    # Candidates fetched per requested episode before recency reranking. Reranking
    # happens in Python because ordering by a computed score in SQL would defeat
    # the IVFFlat index; this factor is the accuracy/cost dial for that trade.
    retrieval_overfetch_factor: int = 4

    # Profile decisions and preferences shown per query, most relevant first.
    # They accumulate across every session, so showing a fixed slice of them
    # took about 40% of a 1,200-token context while rarely matching the question.
    retrieval_max_profile_statements: int = 5

    # Task inference (L3 Task nodes). Candidate cap bounds the adjudication
    # prompt: with an unbounded open-task list the prompt outgrows the model and
    # judgement quality collapses, so the cap is enforced in code, not requested
    # politely of the model.
    task_candidate_limit: int = 20

    # Goal hierarchy (SUBGOAL_OF). Depth cap bounds ancestor/descendant walks —
    # a fetch-size guard, not a semantic limit. Placement candidates are the
    # shortlist handed to the placement call; the min score is off by default
    # because with ≤3 candidates the model is the precision gate (the
    # unrelated_stays_flat agentic scenario measures it) — it is the lever if
    # measurement shows over-linking.
    task_max_depth: int = 8
    task_placement_candidates: int = 3
    task_placement_min_score: float = 0.0
    # Measured with qwen2.5:3b over 20 agentic scenario-runs: 0 correct
    # SUBGOAL_OF edges, 1 inverted, 0 links between unrelated goals. The
    # plumbing is proven; the 3B model cannot judge direction. Left ON because
    # precision held and a stronger Ollama model gets the feature for free;
    # this is the switch for a deployer who reads that tally and wants it off.
    task_placement_enabled: bool = True

    # L4 workbench (tool calls). Outputs truncate aggressively; errors keep a
    # much larger cap because a stack trace is the highest-value payload in the
    # tier and is usually small enough to keep whole.
    workbench_output_max_bytes: int = 8192
    workbench_error_max_bytes: int = 32768
    workbench_max_failures_in_context: int = 5

    # Proactive retrieval (activation spreading over the weighted graph).
    # floor/decay are CALIBRATED, not chosen — see the spec §5 and
    # scripts/calibrate_activation.py. Measured on the live graph (2026-08-14,
    # seed 'clickhouse', 13 edges): Episode 0.164, Task 0.131, ToolCall 0.118
    # (three hops: entity->episode->INVOKED), UserProfile 0.094 — every kind the
    # feature must reach lands at 0.09–0.20, a clean band above the 0.05 floor,
    # while a second count-1 RELATED_TO hop (~0.008) dies. Structural edges
    # carry their full prior (see activation.COUNTED_EDGES); without that, the
    # ToolCall measured 0.027 and was lost. Radius bounds only the *fetch*.
    proactive_activation_floor: float = 0.05
    proactive_decay_per_hop: float = 0.8
    proactive_task_seed: float = 0.6
    # Lineage Task nodes seed activation directly (structural pull up the
    # tree). Task->ADVANCES(1.0)->Episode->INVOKED(0.9)->ToolCall is all
    # structural, so from a 0.2 leaf seed: leaf tool calls 0.115, parent 0.083,
    # grandparent 0.060, depth-3 0.043 dies. The SUBGOAL_OF hop (0.72) out-
    # propagates the per-depth seed decay (0.7), so ancestors actually light
    # from the leaf seed crossing the tree; the per-depth seeds exist for FETCH
    # coverage (every lineage task is a neighborhood start point) — measured,
    # not assumed: test_spec_4c_arithmetic_is_pinned. Live seeds still win
    # (1.0·MENTIONS(1)·0.8 = 0.164 > 0.160).
    proactive_task_node_seed: float = 0.2
    proactive_task_depth_decay: float = 0.7
    proactive_fetch_radius: int = 4
    proactive_max_items: int = 8

    # Fact extraction (Ollama, per-episode, user turns only). Measured on 54
    # answer-bearing LongMemEval sessions, the answer detail survived in 53 with
    # qwen3:14b, 51 with qwen3:8b and 40 with qwen2.5:3b; qwen3:4b ignored the
    # instruction. Thinking must be off: with it on, JSON mode returned "{}".
    fact_extraction_enabled: bool = True
    fact_extraction_model: str = "qwen3:14b"
    # None omits Ollama's `think` field; False sends "think": false. Models
    # without thinking support ignore the field.
    fact_extraction_think: bool | None = False
    fact_extraction_num_ctx: int = 8192
    # Two MemoryArena sessions needed 1,040 and 1,248 output tokens and lost their
    # last facts at the earlier limit of 1024. One of them holds 41 facts, one more
    # than the earlier maximum of 40. A full reply of 2048 tokens takes about 105
    # seconds at the speed measured there. The timeout is about twice that, for
    # loading the model and for slower machines.
    fact_extraction_num_predict: int = 2048
    fact_extraction_timeout_seconds: float = 240.0
    fact_extraction_max_facts: int = 60

    # Retrieval of extracted facts (search_facts). Of the `retrieval_max_facts`
    # nearest, those above the threshold are placed ahead of failures, episodes and
    # the graph. Room that every section leaves is then filled with further facts,
    # most similar first, and last with questions the user asked. On MemoryArena a
    # fixed 15 left half the context empty while facts the request needed went
    # unreturned. 0 turns facts off.
    retrieval_max_facts: int = 15
    retrieval_fact_similarity_threshold: float = 0.25
    # Floor for those further facts. Needed facts have been seen as low as 0.19,
    # and without a floor a bare "hi" would fill the whole context. Set it above
    # 1 to return only the first group.
    retrieval_extra_fact_similarity_threshold: float = 0.15

    def get_valid_api_keys(self) -> set[str]:
        """Return set of valid API keys for auth."""
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


settings = Settings()
