"""L2 `episode_facts`: per-session extracted facts attached to an episode. Live Postgres.

Requires docker-compose Postgres (pgvector). Deselect with: pytest -m "not integration"
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import text

from app.db.postgres import create_engine_from_settings, ensure_l2_schema, session_scope
from app.services.postgres_store import PostgresStore
from tests.conftest import unit_embedding_384

pytestmark = pytest.mark.integration


@pytest.fixture
def pg_engine():
    engine = create_engine_from_settings()
    yield engine
    engine.dispose()


@pytest.fixture
def clean_episodes_table(pg_engine):
    """Fresh `episodes` state for each test; cascades to `episode_facts` via its FK.

    Deliberately omits RESTART IDENTITY (unlike the sibling fixture in
    test_l2_postgres.py): this suite runs against a live, shared Neo4j whose
    Episode nodes are keyed by the Postgres `episodes.id` sequence value, and
    resetting that sequence here reopens the door to id collisions with graph
    nodes written by test files that run later in the same session.
    """
    ensure_l2_schema(pg_engine)
    with pg_engine.begin() as conn:
        conn.execute(text("DROP INDEX IF EXISTS idx_episodes_embedding_ivfflat"))
        conn.execute(text("TRUNCATE TABLE episodes CASCADE"))
    yield
    with pg_engine.begin() as conn:
        conn.execute(text("DROP INDEX IF EXISTS idx_episodes_embedding_ivfflat"))
        conn.execute(text("TRUNCATE TABLE episodes CASCADE"))


def _insert_episode(pg_engine, session_id: str = "sess_facts", user_id: str | None = None) -> int:
    t0 = datetime(2025, 6, 1, tzinfo=UTC)
    t1 = datetime(2025, 6, 1, 0, 5, tzinfo=UTC)
    with session_scope(pg_engine) as session:
        store = PostgresStore(session)
        return store.insert_episode(
            session_id=session_id,
            summary="episode for facts tests",
            embedding=unit_embedding_384(primary_axis=0),
            start_time=t0,
            end_time=t1,
            user_id=user_id,
        )


def test_episode_facts_table_and_indexes_exist(pg_engine):
    """Init script (mirrored by ensure_l2_schema) created the table and its indexes."""
    ensure_l2_schema(pg_engine)
    with pg_engine.connect() as conn:
        tbl = conn.execute(
            text(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_name = 'episode_facts'"
            )
        ).fetchone()
        assert tbl is not None
        for idx_name in (
            "idx_episode_facts_episode_id",
            "idx_episode_facts_user_id",
            "idx_episode_facts_session_id",
        ):
            idx = conn.execute(
                text(
                    "SELECT 1 FROM pg_indexes "
                    "WHERE tablename = 'episode_facts' AND indexname = :name"
                ),
                {"name": idx_name},
            ).fetchone()
            assert idx is not None


def test_insert_facts_and_get_in_order(clean_episodes_table, pg_engine):
    eid = _insert_episode(pg_engine)
    occurred = datetime(2025, 6, 1, 0, 1, tzinfo=UTC)
    facts = ["User prefers dark mode.", "User works at Acme Corp.", "Deadline is Monday."]
    embeddings = [unit_embedding_384(primary_axis=i) for i in range(3)]

    with session_scope(pg_engine) as session:
        store = PostgresStore(session)
        written = store.insert_facts(
            eid,
            session_id="sess_facts",
            user_id=None,
            facts=facts,
            embeddings=embeddings,
            occurred_at=occurred,
        )
    assert written == 3

    with session_scope(pg_engine) as session:
        store = PostgresStore(session)
        got = store.get_episode_facts(eid)
    assert got == facts


def test_insert_facts_replaces_existing(clean_episodes_table, pg_engine):
    """A second `insert_facts` call for the same episode leaves exactly its facts."""
    eid = _insert_episode(pg_engine)
    occurred = datetime(2025, 6, 1, 0, 1, tzinfo=UTC)
    with session_scope(pg_engine) as session:
        store = PostgresStore(session)
        store.insert_facts(
            eid,
            session_id="sess_facts",
            user_id=None,
            facts=["a", "b", "c"],
            embeddings=[unit_embedding_384(primary_axis=i) for i in range(3)],
            occurred_at=occurred,
        )

    with session_scope(pg_engine) as session:
        store = PostgresStore(session)
        written = store.insert_facts(
            eid,
            session_id="sess_facts",
            user_id=None,
            facts=["x", "y"],
            embeddings=[unit_embedding_384(primary_axis=i) for i in range(10, 12)],
            occurred_at=occurred,
        )
    assert written == 2

    with session_scope(pg_engine) as session:
        store = PostgresStore(session)
        got = store.get_episode_facts(eid)
    assert got == ["x", "y"]


def test_insert_facts_mismatched_lengths_raises(clean_episodes_table, pg_engine):
    eid = _insert_episode(pg_engine)
    with session_scope(pg_engine) as session:
        store = PostgresStore(session)
        with pytest.raises(ValueError):
            store.insert_facts(
                eid,
                session_id="sess_facts",
                user_id=None,
                facts=["a", "b"],
                embeddings=[unit_embedding_384(primary_axis=0)],
                occurred_at=datetime(2025, 6, 1, tzinfo=UTC),
            )


def test_search_facts_orders_by_cosine_distance(clean_episodes_table, pg_engine):
    """Nearest neighbor first: query aligned with axis 0."""
    eid = _insert_episode(pg_engine, session_id="sess_order")
    occurred = datetime(2025, 6, 2, tzinfo=UTC)
    emb_far = unit_embedding_384(primary_axis=100)
    emb_mid = unit_embedding_384(primary_axis=0, secondary_axis=1, secondary_weight=0.5)
    emb_near = unit_embedding_384(primary_axis=0, secondary_axis=1, secondary_weight=0.05)

    with session_scope(pg_engine) as session:
        store = PostgresStore(session)
        store.insert_facts(
            eid,
            session_id="sess_order",
            user_id=None,
            facts=["far", "mid", "near"],
            embeddings=[emb_far, emb_mid, emb_near],
            occurred_at=occurred,
        )

    query = unit_embedding_384(primary_axis=0)
    with session_scope(pg_engine) as session:
        store = PostgresStore(session)
        hits = store.search_facts(query, "sess_order", limit=5)

    assert [h.text for h in hits] == ["near", "mid", "far"]
    assert hits[0].distance <= hits[1].distance <= hits[2].distance


def test_search_facts_uses_the_closest_part_of_a_request(clean_episodes_table, pg_engine):
    """A fact that matches one line outranks one that half-matches the whole."""
    eid = _insert_episode(pg_engine, session_id="sess_lines")
    half = unit_embedding_384(primary_axis=0, secondary_axis=5, secondary_weight=1.0)
    with session_scope(pg_engine) as session:
        PostgresStore(session).insert_facts(
            eid,
            session_id="sess_lines",
            user_id=None,
            facts=["half of the whole", "all of one line", "neither"],
            embeddings=[half, unit_embedding_384(primary_axis=7), unit_embedding_384(primary_axis=9)],
            occurred_at=datetime(2025, 6, 2, tzinfo=UTC),
        )
    whole = unit_embedding_384(primary_axis=0)
    lines = [unit_embedding_384(primary_axis=3), unit_embedding_384(primary_axis=7)]
    with session_scope(pg_engine) as session:
        store = PostgresStore(session)
        alone = store.search_facts(whole, "sess_lines", limit=1)
        hits = store.search_facts(whole, "sess_lines", limit=2, line_embeddings=lines)

    assert [h.text for h in alone] == ["half of the whole"]
    assert [h.text for h in hits] == ["all of one line", "half of the whole"]
    assert hits[0].distance == pytest.approx(0.0, abs=1e-6)
    assert hits[1].distance == pytest.approx(1 - 0.5**0.5, abs=1e-6)


def test_search_facts_respects_scope(clean_episodes_table, pg_engine):
    """Mirrors `search_episodes` scope: user_id == X OR session_id == Y (or just
    session_id == Y with no user_id). A NULL-user fact in the queried session is
    included when searching with a user_id; another user's fact in another
    session is excluded.
    """
    eid_a = _insert_episode(pg_engine, session_id="sess_scope_a", user_id="user_1")
    eid_b = _insert_episode(pg_engine, session_id="sess_scope_b", user_id="user_1")
    eid_c = _insert_episode(pg_engine, session_id="sess_scope_c", user_id="user_2")
    occurred = datetime(2025, 6, 3, tzinfo=UTC)
    emb = unit_embedding_384(primary_axis=0)

    with session_scope(pg_engine) as session:
        store = PostgresStore(session)
        # Legacy row in the queried session: no user attribution.
        store.insert_facts(
            eid_a,
            session_id="sess_scope_a",
            user_id=None,
            facts=["scoped session fact"],
            embeddings=[emb],
            occurred_at=occurred,
        )
        # Same user, a different session: included via the OR clause.
        store.insert_facts(
            eid_b,
            session_id="sess_scope_b",
            user_id="user_1",
            facts=["other session same user"],
            embeddings=[emb],
            occurred_at=occurred,
        )
        # Different user, different session: excluded.
        store.insert_facts(
            eid_c,
            session_id="sess_scope_c",
            user_id="user_2",
            facts=["other user other session"],
            embeddings=[emb],
            occurred_at=occurred,
        )

    with session_scope(pg_engine) as session:
        store = PostgresStore(session)
        hits = store.search_facts(emb, "sess_scope_a", limit=10, user_id="user_1")

    texts = {h.text for h in hits}
    assert texts == {"scoped session fact", "other session same user"}


def test_deleting_episode_cascades_to_facts(clean_episodes_table, pg_engine):
    eid = _insert_episode(pg_engine, session_id="sess_cascade")
    occurred = datetime(2025, 6, 4, tzinfo=UTC)
    with session_scope(pg_engine) as session:
        store = PostgresStore(session)
        store.insert_facts(
            eid,
            session_id="sess_cascade",
            user_id=None,
            facts=["will be cascaded"],
            embeddings=[unit_embedding_384(primary_axis=0)],
            occurred_at=occurred,
        )

    with pg_engine.begin() as conn:
        conn.execute(text("DELETE FROM episodes WHERE id = :id"), {"id": eid})

    with pg_engine.connect() as conn:
        remaining = conn.execute(
            text("SELECT COUNT(*) FROM episode_facts WHERE episode_id = :id"),
            {"id": eid},
        ).scalar_one()
    assert remaining == 0


def test_search_facts_limit_zero_returns_empty(clean_episodes_table, pg_engine):
    eid = _insert_episode(pg_engine, session_id="sess_zero")
    with session_scope(pg_engine) as session:
        store = PostgresStore(session)
        store.insert_facts(
            eid,
            session_id="sess_zero",
            user_id=None,
            facts=["x"],
            embeddings=[unit_embedding_384(primary_axis=0)],
            occurred_at=datetime(2025, 6, 5, tzinfo=UTC),
        )
    with session_scope(pg_engine) as session:
        store = PostgresStore(session)
        hits = store.search_facts(unit_embedding_384(primary_axis=0), "sess_zero", limit=0)
    assert hits == []
