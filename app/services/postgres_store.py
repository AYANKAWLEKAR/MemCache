"""L2 PostgreSQL + pgvector: episodic summaries and cosine similarity search."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session

from app.db.postgres import Episode, EpisodeFact


@dataclass(frozen=True)
class EpisodeSearchResult:
    """One row from `search_episodes`, including cosine distance to the query."""

    id: int
    session_id: str
    summary: str
    start_time: datetime
    end_time: datetime
    episode_metadata: dict[str, Any] | None
    distance: float
    #: Canonical owner; None for rows written before ownership existed. Last so
    #: existing positional construction keeps working.
    user_id: str | None = None


@dataclass(frozen=True)
class FactSearchResult:
    """One row from `search_facts`, including cosine distance to the query."""

    id: int
    episode_id: int
    session_id: str
    user_id: str | None
    text: str
    occurred_at: datetime
    distance: float


class PostgresStore:
    """CRUD and vector search over `episodes` (session-scoped, `<=>` cosine distance)."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def insert_episode(
        self,
        session_id: str,
        summary: str,
        embedding: Sequence[float],
        start_time: datetime,
        end_time: datetime,
        metadata: Mapping[str, Any] | None = None,
        user_id: str | None = None,
    ) -> int:
        """Insert one episode; returns PostgreSQL `id` (used by L3 Episode linkage in PRD)."""
        row = Episode(
            session_id=session_id,
            user_id=user_id,
            summary=summary,
            embedding=list(embedding),
            start_time=start_time,
            end_time=end_time,
            episode_metadata=dict(metadata) if metadata is not None else None,
        )
        self._session.add(row)
        self._session.flush()
        self._session.refresh(row)
        return row.id

    def search_episodes(
        self,
        query_embedding: Sequence[float],
        session_id: str,
        limit: int = 5,
        user_id: str | None = None,
    ) -> list[EpisodeSearchResult]:
        """Episodes nearest `query_embedding`, ordered by cosine distance.

        Without `user_id` the search is session-locked, exactly as before. With
        it, the scope widens to the whole user's history *plus* the current
        session — the `OR` keeps the live conversation visible even when its rows
        predate ownership, so enabling this mid-history does not blind it.
        """
        if limit <= 0:
            return []
        q = list(query_embedding)
        dist = Episode.embedding.cosine_distance(q)
        scope = (
            Episode.session_id == session_id
            if user_id is None
            else or_(Episode.user_id == user_id, Episode.session_id == session_id)
        )
        stmt = (
            select(Episode, dist.label("distance"))
            .where(scope)
            .order_by(dist)
            .limit(limit)
        )
        rows = self._session.execute(stmt).all()
        out: list[EpisodeSearchResult] = []
        for ep, distance in rows:
            out.append(
                EpisodeSearchResult(
                    id=ep.id,
                    session_id=ep.session_id,
                    user_id=ep.user_id,
                    summary=ep.summary,
                    start_time=ep.start_time,
                    end_time=ep.end_time,
                    episode_metadata=ep.episode_metadata,
                    distance=float(distance),
                )
            )
        return out

    def visible_episode_ids(
        self,
        episode_sessions: Mapping[int, str | None],
        *,
        session_id: str,
        user_id: str,
    ) -> set[int]:
        """Which of these episodes the user may see: same scope as `search_episodes`.

        Takes the session the graph files each id under. When Postgres has been
        reset, an id can name one person's row here and another's node in the
        graph, so the two must agree.
        """
        if not episode_sessions:
            return set()
        stmt = select(Episode.id, Episode.session_id).where(
            Episode.id.in_(list(episode_sessions)),
            or_(Episode.user_id == user_id, Episode.session_id == session_id),
        )
        return {
            episode_id
            for episode_id, owner_session in self._session.execute(stmt)
            if episode_sessions[episode_id] == owner_session
        }

    def get_episode_by_id(self, episode_id: int) -> Episode | None:
        """Load a single episode by primary key (handy for tests and admin)."""
        return self._session.get(Episode, episode_id)

    def find_episode_id_by_celery_task(
        self,
        session_id: str,
        celery_task_id: str,
    ) -> int | None:
        """Idempotency for Celery retries: match ``metadata.celery_task_id`` if present."""
        if not celery_task_id:
            return None
        stmt = (
            select(Episode.id)
            .where(Episode.session_id == session_id)
            .where(Episode.episode_metadata["celery_task_id"].astext == celery_task_id)
            .limit(1)
        )
        row = self._session.execute(stmt).scalar_one_or_none()
        return int(row) if row is not None else None

    def insert_facts(
        self,
        episode_id: int,
        *,
        session_id: str,
        user_id: str | None,
        facts: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        occurred_at: datetime,
    ) -> int:
        """Replace an episode's facts: delete its existing rows, then insert
        `facts` in order as `ordinal` 0..n-1. Returns the number of rows written.

        Raises `ValueError` if `facts` and `embeddings` are not the same length;
        that check runs before anything is deleted, so a bad call leaves prior
        facts untouched.
        """
        if len(facts) != len(embeddings):
            raise ValueError(
                f"facts and embeddings must be the same length: "
                f"{len(facts)} != {len(embeddings)}"
            )
        self._session.execute(delete(EpisodeFact).where(EpisodeFact.episode_id == episode_id))
        for ordinal, (fact_text, embedding) in enumerate(zip(facts, embeddings, strict=True)):
            self._session.add(
                EpisodeFact(
                    episode_id=episode_id,
                    session_id=session_id,
                    user_id=user_id,
                    ordinal=ordinal,
                    text=fact_text,
                    embedding=list(embedding),
                    occurred_at=occurred_at,
                )
            )
        self._session.flush()
        return len(facts)

    def get_episode_facts(self, episode_id: int) -> list[str]:
        """Facts for one episode, ordered by extraction order (`ordinal`)."""
        stmt = (
            select(EpisodeFact.text)
            .where(EpisodeFact.episode_id == episode_id)
            .order_by(EpisodeFact.ordinal)
        )
        return list(self._session.execute(stmt).scalars().all())

    def search_facts(
        self,
        query_embedding: Sequence[float],
        session_id: str,
        limit: int = 15,
        user_id: str | None = None,
        line_embeddings: Sequence[Sequence[float]] = (),
    ) -> list[FactSearchResult]:
        """Facts nearest `query_embedding`, ordered by cosine distance.

        `line_embeddings` are parts of the same request. A fact's distance is
        then its smallest to the request or any part. `episode_facts` has no vector
        index, so either search reads every fact in scope. An IVFFlat index added
        later would not serve a search over several parts.

        Scope mirrors `search_episodes`: without `user_id` the search is
        session-locked; with it, the scope widens to the user's facts everywhere
        plus the current session.
        """
        if limit <= 0:
            return []
        distances = [
            EpisodeFact.embedding.cosine_distance(list(q))
            for q in (query_embedding, *line_embeddings)
        ]
        dist = func.least(*distances) if line_embeddings else distances[0]
        scope = (
            EpisodeFact.session_id == session_id
            if user_id is None
            else or_(EpisodeFact.user_id == user_id, EpisodeFact.session_id == session_id)
        )
        # Named columns, because reading back 200 embeddings took most of the time.
        stmt = (
            select(
                EpisodeFact.id,
                EpisodeFact.episode_id,
                EpisodeFact.session_id,
                EpisodeFact.user_id,
                EpisodeFact.text,
                EpisodeFact.occurred_at,
                dist.label("distance"),
            )
            .where(scope)
            .order_by(dist)
            .limit(limit)
        )
        return [
            FactSearchResult(**{**row, "distance": float(row["distance"])})
            for row in self._session.execute(stmt).mappings()
        ]
