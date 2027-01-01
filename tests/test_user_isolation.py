"""One user's memories never reach another user's context.

Entity nodes are shared by everyone who mentions the same name, so the graph is
connected across users. Two users here talk about the same city; everything
else in the graph belongs to only one of them.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest

from app.db.neo4j import create_driver_from_settings, ensure_constraints
from app.db.postgres import create_engine_from_settings, ensure_l2_schema, session_scope
from app.services import proactive, retrieval
from app.services.activation import Edge, Neighborhood
from app.services.neo4j_store import Neo4jStore
from app.services.postgres_store import PostgresStore
from app.services.profile_store import ProfileStore
from app.services.retrieval import retrieve_context
from app.services.task_store import TaskStore
from app.services.workbench_store import claim_tool_calls, ensure_l4_schema, record_tool_call
from tests.conftest import unit_embedding_384


def test_restrict_to_user_keeps_only_what_the_users_own_nodes_touch():
    mine = [
        Edge("Episode:1", "MENTIONS", "Entity:city"),
        Edge("Episode:1", "DECIDED", "Decision:a"),
        Edge("UserProfile:me", "PURSUES", "Task:t1"),
        Edge("Episode:1", "ADVANCES", "Task:t1"),
    ]
    theirs = [
        Edge("Episode:2", "MENTIONS", "Entity:city"),
        Edge("Episode:2", "MENTIONS", "Entity:secret"),
        Edge("Entity:city", "RELATED_TO", "Entity:secret", 3, evidence=((2, 3),)),
        Edge("Episode:2", "INVOKED", "ToolCall:9"),
        Edge("Episode:2", "ADVANCES", "Task:t2"),
        Edge("UserProfile:them", "PURSUES", "Task:t2"),
    ]
    edges = mine + theirs
    labels = {n: n.split(":")[0] for e in edges for n in (e.src, e.dst)}
    scoped = proactive.restrict_to_user(
        Neighborhood(edges=edges, labels=labels),
        user_id="me",
        episode_ids={1},
        task_ids={"t1"},
    )
    assert scoped.edges == mine
    assert set(scoped.labels) == {
        "Episode:1", "Entity:city", "Decision:a", "UserProfile:me", "Task:t1",
    }


def _scope(edges, episode_ids):
    labels = {n: n.split(":")[0] for e in edges for n in (e.src, e.dst)}
    return proactive.restrict_to_user(
        Neighborhood(edges=edges, labels=labels),
        user_id="me", episode_ids=episode_ids, task_ids=set(),
    ).edges


def test_a_link_between_entities_counts_only_the_users_own_observations():
    mentions = [
        Edge("Episode:1", "MENTIONS", "Entity:a"),
        Edge("Episode:1", "MENTIONS", "Entity:b"),
    ]
    link = Edge("Entity:a", "RELATED_TO", "Entity:b", 25, evidence=((1, 2), (2, 20), (3, 3)))
    assert _scope([*mentions, link], {1, 3})[-1].count == 5
    # Both names are the user's, but only someone else linked them.
    assert _scope([*mentions, link], {1}) != _scope([*mentions, link], {1, 3})
    foreign = Edge("Entity:a", "RELATED_TO", "Entity:b", 20, evidence=((2, 20),))
    assert _scope([*mentions, foreign], {1}) == mentions
    # Written before links recorded their episodes: nobody can be credited.
    assert _scope([*mentions, Edge("Entity:a", "RELATED_TO", "Entity:b", 9)], {1}) == mentions


def test_the_users_own_link_makes_an_entity_visible_past_the_fetch_radius():
    """The MENTIONS edge to the far entity can lie one hop beyond the fetch."""
    link = Edge("Entity:a", "RELATED_TO", "Entity:far", 2, evidence=((1, 2),))
    assert _scope([link], {1}) == [link]


@pytest.fixture
def two_users(monkeypatch):
    """The owner has an episode, decision, failed call, task and a second entity
    around the shared city. The other user has one plain episode about it."""
    engine = create_engine_from_settings()
    ensure_l2_schema(engine)
    ensure_l4_schema(engine)
    driver = create_driver_from_settings()
    ensure_constraints(driver)
    tag = uuid.uuid4().hex[:8]
    city, secret = f"city{tag}", f"secretperson{tag}"
    users = {"owner": f"iso-owner-{tag}", "other": f"iso-other-{tag}"}
    graph, profiles, now = Neo4jStore(driver), ProfileStore(driver), datetime.now(UTC)
    episodes = {}
    for axis, (who, uid) in enumerate(users.items()):
        with session_scope(engine) as s:
            episodes[who] = PostgresStore(s).insert_episode(
                session_id=f"{uid}-s", summary=f"Episode text of {who}.",
                embedding=unit_embedding_384(primary_axis=320 + axis),
                start_time=now, end_time=now, metadata=None, user_id=uid,
            )
        profiles.upsert_profile(uid)
        profiles.link_session(uid, f"{uid}-s")
        graph.upsert_session(f"{uid}-s")
        graph.upsert_episode(f"{uid}-s", episodes[who], "x")
        graph.merge_entities([city], episode_id=episodes[who])

    owner, eid = users["owner"], episodes["owner"]
    graph.merge_entities([secret], episode_id=eid)
    graph.create_relationships([(city, secret)] * 20, episode_id=eid)
    graph.record_decisions_and_preferences(eid, ["owner decision text"], [])
    call = record_tool_call(
        engine, session_id=f"{owner}-s", user_id=owner,
        tool_name="booker", status="error", error="OwnerError: declined",
    )
    claim_tool_calls(engine, session_id=f"{owner}-s", episode_id=eid, user_id=owner)
    graph.link_tool_calls(eid, [(call.id, "booker", "error", now.isoformat())])
    tasks = TaskStore(driver)
    tasks.link_episode(tasks.create_task(owner, "Owner task title"), episode_id=eid)

    monkeypatch.setattr(
        retrieval, "_embed_query", lambda _text: unit_embedding_384(primary_axis=7)
    )
    monkeypatch.setattr(
        "app.services.graph_extraction.ner_entity_texts", lambda _doc: [city]
    )
    yield {**users, "city": city, "secret": secret, "engine": engine,
           "driver": driver, "episodes": episodes}

    with engine.begin() as c:
        for uid in users.values():
            c.exec_driver_sql("DELETE FROM tool_calls WHERE session_id = %s", (f"{uid}-s",))
            c.exec_driver_sql("DELETE FROM episodes WHERE user_id = %s", (uid,))
    with driver.session() as s:
        for uid in users.values():
            s.run(
                "MATCH (p:UserProfile {user_id: $u}) OPTIONAL MATCH (p)-[:PURSUES]->(t:Task) "
                "DETACH DELETE p, t", u=uid,
            )
            s.run(
                "MATCH (se:Session {id: $s}) OPTIONAL MATCH (se)-[:HAS_EPISODE]->(ep) "
                "OPTIONAL MATCH (ep)-[:DECIDED|INVOKED]->(x) DETACH DELETE se, ep, x",
                s=f"{uid}-s",
            )
        s.run("MATCH (e:Entity) WHERE e.name IN $n DETACH DELETE e", n=[city, secret])
    driver.close()
    engine.dispose()


OWNER_ONLY = ("Episode text of owner", "owner decision", "OwnerError", "Owner task")


@pytest.mark.integration
def test_shared_entity_does_not_expose_another_users_memories(two_users):
    r = retrieve_context(
        "iso-fresh", f"tips for {two_users['city']}?", 1500, user_id=two_users["other"]
    )
    for text in (*OWNER_ONLY, two_users["secret"]):
        assert text not in r["context"], r["context"]
        assert text not in str(r["sources"])
    assert "Episode text of other." in r["context"]  # their own still surfaces
    assert r["status"] == "ok"


@pytest.mark.integration
def test_the_owner_still_reaches_their_own_memories(two_users):
    r = retrieve_context(
        "iso-fresh", f"tips for {two_users['city']}?", 1500, user_id=two_users["owner"]
    )
    for text in OWNER_ONLY:
        assert text in r["context"], r["context"]
    assert "Episode text of other." not in r["context"]


@pytest.mark.integration
def test_a_shared_session_does_not_expose_the_other_persons_tool_calls(two_users):
    """Claiming links every call in a session to the episode, whoever made it."""
    engine, other = two_users["engine"], two_users["other"]
    call = record_tool_call(
        engine, session_id=f"{other}-s", user_id=two_users["owner"],
        tool_name="payer", status="error", error="SharedSessionError: declined",
    )
    Neo4jStore(two_users["driver"]).link_tool_calls(
        two_users["episodes"]["other"],
        [(call.id, "payer", "error", datetime.now(UTC).isoformat())],
    )
    r = retrieve_context("iso-fresh", "tips?", 1500, user_id=other)
    assert "SharedSessionError" not in r["context"]


@pytest.mark.integration
def test_without_a_user_id_related_entities_stay_within_the_session(two_users):
    theirs = retrieve_context(f"{two_users['other']}-s", "tips?", 1500)
    assert two_users["city"] in theirs["context"]
    assert two_users["secret"] not in theirs["context"]
    own = retrieve_context(f"{two_users['owner']}-s", "tips?", 1500)
    assert f"Related to {two_users['city']}: {two_users['secret']}" in own["context"]


@pytest.mark.integration
def test_known_failures_exclude_another_participants_calls(two_users):
    """Two people share a session, and one person's ingest claims its calls."""
    engine, driver = two_users["engine"], two_users["driver"]
    owner, other = two_users["owner"], two_users["other"]
    tasks = TaskStore(driver)
    task = tasks.create_task(other, "Other task title")
    tasks.link_episode(task, episode_id=two_users["episodes"]["other"])
    for uid, error in ((owner, "ForeignError: declined"), (other, "MineError: declined")):
        record_tool_call(
            engine, session_id=f"{other}-s", user_id=uid,
            tool_name="payer", status="error", error=error,
        )
    # A row stamped with this task before claiming respected ownership.
    record_tool_call(
        engine, session_id=f"{other}-s", user_id=owner, task_id=task,
        tool_name="payer", status="error", error="StampedError: declined",
    )
    claimed = claim_tool_calls(
        engine, session_id=f"{other}-s", episode_id=two_users["episodes"]["other"],
        task_id=task, user_id=other,
    )
    assert [c.user_id for c in claimed] == [other]

    r = retrieve_context("iso-fresh", "tips?", 1500, user_id=other)
    assert "MineError" in r["context"]
    assert "ForeignError" not in r["context"]
    assert "StampedError" not in r["context"]
    # Left unclaimed, the other participant's calls attach to their own episode.
    theirs = claim_tool_calls(
        engine, session_id=f"{other}-s", episode_id=two_users["episodes"]["owner"],
        user_id=owner,
    )
    assert len(theirs) == 2


@pytest.mark.integration
def test_ingest_claims_only_the_ingesting_users_calls(two_users):
    from app.workers.tasks import _claim_workbench

    engine, other = two_users["engine"], two_users["other"]
    for uid in (two_users["owner"], None):
        record_tool_call(
            engine, session_id=f"{other}-s", user_id=uid, tool_name="t", status="ok"
        )
    _claim_workbench(
        engine, two_users["driver"], session_id=f"{other}-s",
        episode_id=two_users["episodes"]["other"], task_id=None, user_id=other,
    )
    with engine.connect() as c:
        rows = c.exec_driver_sql(
            "SELECT user_id, episode_id FROM tool_calls WHERE session_id = %s", (f"{other}-s",)
        ).fetchall()
    assert dict(map(tuple, rows)) == {
        two_users["owner"]: None, None: two_users["episodes"]["other"],
    }


@pytest.mark.integration
def test_a_link_made_in_another_session_is_not_shown(two_users):
    """Both names appear in the session; only another session put them together."""
    graph, other = Neo4jStore(two_users["driver"]), two_users["other"]
    graph.merge_entities([two_users["secret"]], episode_id=two_users["episodes"]["other"])
    r = retrieve_context(f"{other}-s", "tips?", 1500)
    assert f"Session entity: {two_users['secret']}" in r["context"]
    assert "Related to" not in r["context"]


@pytest.mark.integration
def test_entity_names_are_shown_as_this_session_wrote_them(two_users):
    graph, city = Neo4jStore(two_users["driver"]), two_users["city"]
    graph.merge_entities([city.title()], episode_id=two_users["episodes"]["other"])
    graph.merge_entities([city.upper()], episode_id=two_users["episodes"]["owner"])
    r = retrieve_context(f"{two_users['other']}-s", "tips?", 1500)
    assert f"Session entity: {city.title()}" in r["context"]
    assert city.upper() not in r["context"]


@pytest.mark.integration
def test_a_reused_episode_id_does_not_expose_the_graph_nodes_old_owner(two_users):
    """Postgres was reset and gave this user an id the graph holds for another."""
    with two_users["driver"].session() as s:
        s.run(
            "MATCH (e:Episode {id: $id}) SET e.session_id = 'someone-elses-session' "
            "MERGE (d:Decision {id: $did}) SET d.text = 'stale decision text' "
            "MERGE (e)-[:DECIDED]->(d)",
            id=two_users["episodes"]["other"], did=f"stale-{two_users['city']}",
        )
    r = retrieve_context(
        "iso-fresh", f"tips for {two_users['city']}?", 1500, user_id=two_users["other"]
    )
    assert "stale decision text" not in r["context"]


@pytest.mark.integration
def test_a_reused_tool_call_id_does_not_expose_an_unrelated_call(two_users):
    """The graph node points at an id that Postgres has since given to another
    session's call, recorded without a user."""
    engine, other = two_users["engine"], two_users["other"]
    session = f"{two_users['owner']}-s"
    call = record_tool_call(
        engine, session_id=session, user_id=None,
        tool_name="payer", status="error", error="ReusedIdError: declined",
    )
    Neo4jStore(two_users["driver"]).link_tool_calls(
        two_users["episodes"]["other"],
        [(call.id, "payer", "error", datetime.now(UTC).isoformat())],
    )
    r = retrieve_context(
        "iso-fresh", f"tips for {two_users['city']}?", 1500, user_id=other
    )
    assert "ReusedIdError" not in r["context"]
