"""Connecting the MemCache memory to the real stores.

The deletion tests use two students whose ids overlap, because matching by
prefix alone once removed the second student's graph along with the first's.
"""

from __future__ import annotations

import pytest

from agents.service import delete_user, fact_count, names_in_use

pytestmark = pytest.mark.integration

ANN, ANNA = "demo-ui-tutor-svc-ann", "demo-ui-tutor-svc-anna"


@pytest.fixture
def stores():
    import redis

    from app.api import services
    from app.config import settings
    from app.db.postgres import ensure_l2_schema

    engine, driver = services.get_postgres_engine(), services.get_neo4j_driver()
    ensure_l2_schema(engine)
    client = redis.from_url(settings.redis_url, decode_responses=True)
    # Before as well as after, so that a run that crashed does not fail the next one.
    for user in (ANN, ANNA):
        delete_user(user)
    yield engine, driver, client
    for user in (ANN, ANNA):
        delete_user(user)
    client.close()


def add_student(stores, user: str, school: str) -> int:
    """One stored session with a fact, a live window, a profile and a school."""
    engine, driver, client = stores
    zeros = "[" + ",".join(["0"] * 384) + "]"
    with engine.begin() as conn:
        episode = conn.exec_driver_sql(
            "INSERT INTO episodes (session_id, user_id, summary, embedding, start_time, "
            "end_time) VALUES (%s, %s, 's', %s, now(), now()) RETURNING id",
            (f"{user}-s1", user, zeros),
        ).scalar_one()
        conn.exec_driver_sql(
            "INSERT INTO episode_facts (episode_id, session_id, user_id, ordinal, text, "
            "embedding, occurred_at) VALUES (%s, %s, %s, 0, 'f', %s, now())",
            (episode, f"{user}-s1", user, zeros))
    client.set(f"session:{user}-s1", "live")
    with driver.session() as s:
        s.run(
            """
            MERGE (p:UserProfile {user_id: $u}) MERGE (se:Session {id: $sid})
            MERGE (p)-[:PARTICIPATED_IN]->(se)
            MERGE (ep:Episode {id: $eid}) MERGE (se)-[:HAS_EPISODE]->(ep)
            MERGE (d:Decision {id: $sid + '-d'}) MERGE (ep)-[:DECIDED]->(d)
            MERGE (p)-[:DECIDED]->(d)
            MERGE (own:Entity {name: $school}) MERGE (ep)-[:MENTIONS]->(own)
            MERGE (both:Entity {name: 'svc shared college'}) MERGE (ep)-[:MENTIONS]->(both)
            MERGE (me:Entity {name: $u + ' name'}) MERGE (p)-[:HAS_ALIAS]->(me)
            """, u=user, sid=f"{user}-s1", eid=episode, school=school)
    return episode


def graph_count(driver, user: str) -> int:
    with driver.session() as s:
        return s.run(
            """
            OPTIONAL MATCH (p:UserProfile {user_id: $u})
            OPTIONAL MATCH (se:Session {id: $u + '-s1'})
            OPTIONAL MATCH (se)-[:HAS_EPISODE]->(ep)
            RETURN count(p) + count(se) + count(ep) AS n
            """, u=user).single()["n"]


def entities(driver) -> set[str]:
    with driver.session() as s:
        return {r["n"] for r in s.run(
            "MATCH (e:Entity) WHERE e.name CONTAINS 'svc' RETURN e.name AS n")}


class TestDelete:
    def test_removes_one_student_from_every_store_and_nobody_else(self, stores):
        engine, driver, client = stores
        add_student(stores, ANN, "svc ann college")
        add_student(stores, ANNA, "svc anna college")
        delete_user(ANN)
        assert fact_count(f"{ANN}-s1") is None
        assert client.get(f"session:{ANN}-s1") is None
        assert graph_count(driver, ANN) == 0
        assert fact_count(f"{ANNA}-s1") == 1
        assert client.get(f"session:{ANNA}-s1") == "live"
        assert graph_count(driver, ANNA) == 3
        # Names only Ann mentioned go. A name Anna also mentioned stays.
        assert entities(driver) == {
            "svc anna college", "svc shared college", f"{ANNA} name"}

    def test_refuses_an_id_outside_the_demo_prefix(self):
        with pytest.raises(ValueError, match="demo-ui-"):
            delete_user("real-user")


class TestFactCount:
    def test_tells_not_stored_from_stored_without_facts(self, stores):
        engine, *_ = stores
        assert fact_count(f"{ANN}-s1") is None
        add_student(stores, ANN, "svc ann college")
        assert fact_count(f"{ANN}-s1") == 1
        with engine.begin() as conn:
            conn.exec_driver_sql("DELETE FROM episode_facts WHERE user_id = %s", (ANN,))
        assert fact_count(f"{ANN}-s1") == 0


def test_names_owned_by_someone_outside_the_benchmark_are_found(stores):
    add_student(stores, ANN, "svc ann college")
    assert names_in_use([f"{ANN} name", "nobody"], ignore_prefix="demo-ui-eval-") == {
        f"{ANN} name": ANN}
    assert names_in_use([f"{ANN} name"], ignore_prefix="demo-ui-tutor-") == {}
