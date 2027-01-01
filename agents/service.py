"""Connects the MemCache memory to the service running in this process."""

from __future__ import annotations

import functools
import threading
from collections.abc import Iterable
from typing import Any

import httpx

from agents.memory import MemCacheMemory

#: Deletion is refused for any other user.
DEMO_PREFIX = "demo-ui-"


def memcache_memory(**options: Any) -> MemCacheMemory:
    from frontend.demo_runtime import bootstrap

    handle = bootstrap()
    return MemCacheMemory(
        handle.client, handle.auth, fact_count=fact_count, forget=delete_user, **options
    )


def service_problems() -> list[str]:
    """What stops MemCache from storing and recalling, empty when nothing does."""
    from app.config import settings

    problems = [
        f"{name}: {str(state.get('detail', 'unknown')).splitlines()[0]}"
        for name, state in _health().items()
        if not state.get("ok")
    ]
    try:
        available = _ollama_models()
    except httpx.HTTPError as exc:
        return [*problems, f"Ollama is not running: {exc}"]
    return problems + [
        f"missing model, run: ollama pull {model}"
        for model in (settings.ollama_model, settings.fact_extraction_model)
        if model not in available
    ]


def _health() -> dict[str, dict]:
    names = ("redis", "postgres", "neo4j")
    try:
        from frontend.demo_runtime import bootstrap

        handle = bootstrap()
        body = handle.client.get("/health", headers=handle.auth).json()
    except Exception as exc:  # startup fails when a database is unreachable
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        return {"databases": {"ok": False, "detail": reason}}
    return {name: body.get(name) or {} for name in names}


def _ollama_models() -> set[str]:
    from app.config import settings

    reply = httpx.get(settings.ollama_base_url.rstrip("/") + "/api/tags", timeout=5)
    return {m["name"] for m in reply.json()["models"]}


def one_embedding_at_a_time() -> None:
    """Make storing and recalling take turns on the GPU in this process.

    The API and the worker each load the embedding model. They normally run as
    separate processes. Running it from two threads of one process has
    deadlocked before; see `evals.runner._eval_embedder`.
    """
    from app.api import services
    from app.workers import tasks

    tasks._ensure_worker_resources()
    serialize(services.get_query_embedder(), tasks._worker_embedder)


def serialize(*models: Any) -> None:
    lock = threading.Lock()

    def guarded(encode):
        @functools.wraps(encode)
        def run(*args: Any, **options: Any) -> Any:
            with lock:
                return encode(*args, **options)

        return run

    for model in models:
        model.encode = guarded(model.encode)


def fact_count(session_id: str) -> int | None:
    """Facts stored for a session, or None when the session was never stored."""
    from app.api import services

    with services.get_postgres_engine().connect() as conn:
        row = conn.exec_driver_sql(
            "SELECT count(DISTINCT e.id), count(f.id) FROM episodes e "
            "LEFT JOIN episode_facts f ON f.episode_id = e.id WHERE e.session_id = %s",
            (session_id,),
        ).one()
    return row[1] if row[0] else None


def names_in_use(names: Iterable[str], *, ignore_prefix: str) -> dict[str, str]:
    """Names already confirmed as belonging to a user outside `ignore_prefix`.

    A name belongs to one user across the whole graph, so a match would change
    what the benchmark's own users can store.
    """
    from app.api import services

    with services.get_neo4j_driver().session() as session:
        rows = session.run(
            """
            MATCH (p:UserProfile)-[:HAS_ALIAS]->(e:Entity)
            WHERE e.name IN $names AND NOT p.user_id STARTS WITH $prefix
            RETURN e.name AS name, p.user_id AS user
            """,
            names=[n.lower() for n in names],
            prefix=ignore_prefix,
        ).data()
    return {r["name"]: r["user"] for r in rows}


def delete_user(user_id: str) -> None:
    """Remove one demo user from every store.

    Session ids are "<user id>-...", and the hyphen is part of the match so that
    one user's id may begin with another's. Entity nodes are shared between
    users. Those that only this user mentioned are removed. A co-occurrence link
    between two names that other users still mention stays, because the graph
    does not record who contributed it.
    """
    if not user_id.startswith(DEMO_PREFIX):
        raise ValueError(f"only users starting with {DEMO_PREFIX!r} can be deleted")
    import redis

    from app.api import services
    from app.config import settings

    sessions = f"{user_id}-"
    client = redis.from_url(settings.redis_url, decode_responses=True)
    try:
        for key in client.scan_iter(f"session:{sessions}*"):
            client.delete(key)
    finally:
        client.close()

    with services.get_postgres_engine().begin() as conn:
        conn.exec_driver_sql("DELETE FROM tool_calls WHERE user_id = %s", (user_id,))
        # episode_facts rows go with their episode.
        conn.exec_driver_sql("DELETE FROM episodes WHERE user_id = %s", (user_id,))

    with services.get_neo4j_driver().session() as session:
        names = session.run(
            """
            OPTIONAL MATCH (:UserProfile {user_id: $user})-[:HAS_ALIAS]->(a:Entity)
            WITH collect(DISTINCT a.name) AS aliases
            OPTIONAL MATCH (se:Session)-[:HAS_EPISODE]->(:Episode)-[:MENTIONS]->(m:Entity)
            WHERE se.id STARTS WITH $sessions
            WITH aliases, collect(DISTINCT m.name) AS mentioned
            RETURN aliases + mentioned AS names
            """,
            user=user_id,
            sessions=sessions,
        ).single()["names"]
        session.run(
            """
            MATCH (se:Session) WHERE se.id STARTS WITH $sessions
            OPTIONAL MATCH (se)-[:HAS_EPISODE]->(ep:Episode)
            OPTIONAL MATCH (ep)-[:DECIDED|PREFERS|INVOKED]->(x)
            DETACH DELETE se, ep, x
            """,
            sessions=sessions,
        )
        session.run(
            """
            MATCH (p:UserProfile {user_id: $user})
            OPTIONAL MATCH (p)-[:PURSUES|HAS_ATTRIBUTE|DECIDED|PREFERS]->(x)
            DETACH DELETE p, x
            """,
            user=user_id,
        )
        session.run(
            """
            MATCH (e:Entity) WHERE e.name IN $names
              AND NOT ()-[:MENTIONS]->(e) AND NOT ()-[:HAS_ALIAS]->(e)
            DETACH DELETE e
            """,
            names=names,
        )
