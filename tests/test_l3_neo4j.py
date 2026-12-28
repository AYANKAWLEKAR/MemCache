"""L3 Neo4j: constraints, upserts, MENTIONS, RELATED_TO, decisions/preferences, queries.

Requires docker-compose Neo4j. Deselect with: pytest -m "not integration"
"""

from __future__ import annotations

import pytest

from app.db.neo4j import create_driver_from_settings, ensure_constraints
from app.services.neo4j_store import Neo4jStore, normalize_entity_name
from tests.conftest import (
    SYNTHETIC_L3_DECISIONS,
    SYNTHETIC_L3_ENTITIES_ACME,
    SYNTHETIC_L3_PREFERENCES,
    SYNTHETIC_L3_RELATED_PAIRS,
)


def test_normalize_entity_name_unit():
    """No database: normalization matches PRD-style MERGE keys."""
    assert normalize_entity_name("  Acme Corp  ") == "acme corp"
    assert normalize_entity_name("John\n\tDoe") == "john doe"
    assert normalize_entity_name("") == ""


def test_normalize_collapses_repeated_span_but_keeps_real_multipart_names():
    """spaCy merges a repeated mention into one span; that must not become a node.

    "Vertex Labs, Vertex Labs" is an NER artifact and collapses. "Springfield,
    Illinois" is a real name whose parts differ, so it survives intact.
    """
    assert normalize_entity_name("Vertex Labs, Vertex Labs") == "vertex labs"
    assert normalize_entity_name("Springfield, Illinois") == "springfield, illinois"
    assert normalize_entity_name("Bell, Book, and Candle") == "bell, book, and candle"


@pytest.fixture
def neo4j_driver():
    driver = create_driver_from_settings()
    ensure_constraints(driver)
    yield driver
    driver.close()


@pytest.fixture
def l3_store(neo4j_driver):
    """Graph-owning fixture: this suite assumes exclusive use of the test graph.

    Cleans on the way out as well as in. Without the teardown, Episode nodes
    written here with literal ids (1, 2, 42, ...) outlive the run and are later
    adopted by real episodes whose PostgreSQL ids restart at 1 after a reset.
    """
    with neo4j_driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
    yield Neo4jStore(neo4j_driver)
    with neo4j_driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")


@pytest.mark.integration
def test_constraints_and_empty_graph(l3_store, neo4j_driver):
    """Driver session works; graph can be cleared."""
    with neo4j_driver.session() as session:
        n = session.run("MATCH (n) RETURN count(n) AS c").single()
        assert n is not None
        assert n["c"] == 0


@pytest.mark.integration
def test_upsert_session_and_episode_roundtrip(l3_store):
    sid = "sess_l3_roundtrip"
    l3_store.upsert_session(sid)
    l3_store.upsert_episode(sid, episode_id=42, summary="Synthetic episode summary.")
    ents = l3_store.query_session_entities(sid)
    assert ents == []


@pytest.mark.integration
def test_merge_entities_creates_mentions(l3_store):
    sid = "sess_mentions"
    l3_store.upsert_session(sid)
    l3_store.upsert_episode(sid, episode_id=100, summary="Discussed John and Acme.")
    norms = l3_store.merge_entities(
        ["John", "Acme Corp"],
        episode_id=100,
    )
    assert "john" in norms
    assert "acme corp" in norms
    rows = l3_store.query_session_entities(sid)
    names = {r.name for r in rows}
    assert names == {"acme corp", "john"}


@pytest.mark.integration
def test_create_relationships_two_hop_traversal(l3_store):
    sid = "sess_rel"
    l3_store.upsert_session(sid)
    l3_store.upsert_episode(sid, episode_id=200, summary="Link entities.")
    l3_store.merge_entities(["alpha", "beta", "gamma"])
    l3_store.create_relationships([("alpha", "beta"), ("beta", "gamma")])
    related_from_alpha = set(l3_store.query_related_entities("alpha", max_hops=2))
    assert related_from_alpha == {"beta", "gamma"}


@pytest.mark.integration
def test_record_decisions_and_query_decisions_preferences(l3_store):
    sid = "sess_dp"
    l3_store.upsert_session(sid)
    l3_store.upsert_episode(sid, episode_id=300, summary="Decided and preferred.")
    l3_store.record_decisions_and_preferences(
        300,
        decisions=["Ship MVP in Q1"],
        preferences=["Typed Python"],
    )
    out = l3_store.query_decisions_preferences(sid)
    assert out["decisions"] == ["Ship MVP in Q1"]
    assert out["preferences"] == ["Typed Python"]


@pytest.mark.integration
def test_synthetic_acme_session_end_to_end(l3_store):
    """PRD-aligned synthetic path: session → episode → entities, rels, decisions."""
    sid = "sess_synthetic_acme"
    eid = 9001
    l3_store.upsert_session(sid)
    l3_store.upsert_episode(
        sid,
        episode_id=eid,
        summary="John at Acme chose Python and prefers dark mode.",
    )
    l3_store.merge_entities(SYNTHETIC_L3_ENTITIES_ACME, episode_id=eid)
    pairs = [(a, b) for a, b in SYNTHETIC_L3_RELATED_PAIRS]
    l3_store.create_relationships(pairs)
    l3_store.record_decisions_and_preferences(
        eid,
        decisions=list(SYNTHETIC_L3_DECISIONS),
        preferences=list(SYNTHETIC_L3_PREFERENCES),
    )

    ent_rows = l3_store.query_session_entities(sid)
    ent_names = {r.name for r in ent_rows}
    assert "john" in ent_names
    assert "acme corp" in ent_names
    assert "python" in ent_names

    related_john = set(l3_store.query_related_entities("John", max_hops=2))
    assert "acme corp" in related_john
    assert "python" in related_john

    dp = l3_store.query_decisions_preferences(sid)
    assert SYNTHETIC_L3_DECISIONS[0] in dp["decisions"]
    assert SYNTHETIC_L3_PREFERENCES[0] in dp["preferences"]


@pytest.mark.integration
def test_session_boundary_entities(l3_store):
    """Entities from another session are not returned for the queried session."""
    l3_store.upsert_session("sess_a")
    l3_store.upsert_session("sess_b")
    l3_store.upsert_episode("sess_a", 1, summary="A")
    l3_store.upsert_episode("sess_b", 2, summary="B")
    l3_store.merge_entities(["OnlyA"], episode_id=1)
    l3_store.merge_entities(["OnlyB"], episode_id=2)
    a_entities = {r.name for r in l3_store.query_session_entities("sess_a")}
    b_entities = {r.name for r in l3_store.query_session_entities("sess_b")}
    assert a_entities == {"onlya"}
    assert b_entities == {"onlyb"}


# ---------------------------------------------------------------- weights


@pytest.mark.integration
def test_related_to_count_increments_on_reobservation(l3_store, neo4j_driver):
    """The same pair observed three times is one edge with count 3, not three edges."""
    for _ in range(3):
        l3_store.create_relationships([("Rust", "Northwind Robotics")])
    with neo4j_driver.session() as s:
        rec = s.run(
            "MATCH (:Entity {name:'rust'})-[r:RELATED_TO]-(:Entity {name:'northwind robotics'}) "
            "RETURN count(r) AS edges, collect(r.count)[0] AS c"
        ).single()
    assert rec["edges"] == 1
    assert rec["c"] == 3


@pytest.mark.integration
def test_relating_the_same_episode_again_adds_nothing(l3_store, neo4j_driver):
    """A Celery retry writes the same episode's links a second time."""
    pair = ("Rust", "Northwind Robotics")
    for episode_id, times in ((1, 2), (1, 2), (2, 1)):
        l3_store.create_relationships([pair] * times, episode_id=episode_id)
    with neo4j_driver.session() as s:
        rec = s.run(
            "MATCH (:Entity {name:'rust'})-[r:RELATED_TO]-(:Entity {name:'northwind robotics'}) "
            "RETURN r.count AS c, r.episode_ids AS ids, r.episode_counts AS counts"
        ).single()
    assert (rec["c"], rec["ids"], rec["counts"]) == (3, [1, 2], [2, 1])


@pytest.mark.integration
def test_mentions_count_increments_on_reobservation(l3_store, neo4j_driver):
    l3_store.upsert_session("sess_w")
    l3_store.upsert_episode("sess_w", episode_id=-77001, summary="w")
    for _ in range(2):
        l3_store.merge_entities(["ClickHouse"], episode_id=-77001)
    with neo4j_driver.session() as s:
        rec = s.run(
            "MATCH (:Episode {id:-77001})-[r:MENTIONS]->(:Entity {name:'clickhouse'}) "
            "RETURN count(r) AS edges, collect(r.count)[0] AS c"
        ).single()
    assert rec["edges"] == 1
    assert rec["c"] == 2


@pytest.mark.integration
def test_fetch_neighborhood_returns_edges_with_types_and_counts(l3_store, neo4j_driver):
    """One round-trip pulls the subgraph activation will spread over."""
    l3_store.upsert_session("sess_n")
    l3_store.upsert_episode("sess_n", episode_id=-77002, summary="n")
    l3_store.merge_entities(["ClickHouse", "alembic"], episode_id=-77002)
    l3_store.create_relationships([("ClickHouse", "alembic")] * 4)

    nb = l3_store.fetch_neighborhood(["clickhouse"], radius=2)
    rels = {(e.src, e.rel, e.dst, e.count) for e in nb.edges}
    # Both the direct MENTIONS and the weighted RELATED_TO must be present.
    assert any(r[1] == "RELATED_TO" and r[3] == 4 for r in rels), rels
    assert any(r[1] == "MENTIONS" for r in rels), rels
    # Node ids are stable, label-prefixed strings; labels are reported.
    assert nb.labels.get("Entity:clickhouse") == "Entity"
    assert nb.labels.get("Episode:-77002") == "Episode"


@pytest.mark.integration
def test_fetch_neighborhood_of_unknown_seed_is_empty(l3_store):
    nb = l3_store.fetch_neighborhood(["no such entity"], radius=2)
    assert nb.edges == []


@pytest.mark.integration
def test_legacy_edge_without_count_reads_as_one(l3_store, neo4j_driver):
    """Edges written before counting existed must not vanish or read as zero."""
    with neo4j_driver.session() as s:
        s.run(
            "MERGE (a:Entity {name:'old-a'}) MERGE (b:Entity {name:'old-b'}) "
            "MERGE (a)-[:RELATED_TO]->(b)"  # no count property, like pre-existing data
        )
    nb = l3_store.fetch_neighborhood(["old-a"], radius=1)
    counts = [e.count for e in nb.edges if e.rel == "RELATED_TO"]
    assert counts == [1]


# ---------------------------------------------------------------- facts


@pytest.mark.integration
def test_set_episode_facts_sets_the_property(l3_store, neo4j_driver):
    """set_episode_facts writes the facts array onto the existing Episode node."""
    sid = "sess_facts"
    l3_store.upsert_session(sid)
    l3_store.upsert_episode(sid, episode_id=500, summary="Facts test.")
    l3_store.set_episode_facts(500, ["The user has a cat.", "The user lives in NYC."])
    with neo4j_driver.session() as s:
        rec = s.run("MATCH (e:Episode {id: 500}) RETURN e.facts AS facts").single()
    assert rec is not None
    assert rec["facts"] == ["The user has a cat.", "The user lives in NYC."]
