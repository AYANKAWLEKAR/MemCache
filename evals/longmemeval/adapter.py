"""Pure conversion of one LongMemEval instance into harness shapes.

No I/O and no store access. Sessions are sorted by their real timestamp
(the S variant ships sorted, but the contract here does not rely on it)
and empty turns are dropped because the ingest API requires non-empty
content. Message text is left as recorded: the date travels as
`occurred_at`, which MemCache renders on facts and episodes and the RAG
condition renders in its session headers. Writing it into the first message
made fact extraction store the date itself as something the user said.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from evals.longmemeval.dataset import ability

TIMESTAMP_FORMAT = "%Y/%m/%d (%a) %H:%M"


def parse_timestamp(text: str) -> datetime:
    return datetime.strptime(text, TIMESTAMP_FORMAT).replace(tzinfo=UTC)


@dataclass(frozen=True)
class AdaptedSession:
    session_id: str
    occurred_at: datetime
    messages: tuple[dict, ...]


@dataclass(frozen=True)
class LongMemEvalQuestion:
    question_id: str
    ability: str
    question_type: str
    question: str
    answer: str
    question_date: str
    is_abstention: bool
    sessions: tuple[AdaptedSession, ...]
    #: Dataset session ids that carry the answer's evidence, straight from
    #: the instance. Used for post-hoc diagnostics, not for adapting itself.
    answer_session_ids: tuple[str, ...] = ()


def adapt(instance: dict) -> LongMemEvalQuestion:
    sessions = []
    triples = zip(
        instance["haystack_session_ids"],
        instance["haystack_dates"],
        instance["haystack_sessions"],
    )
    for session_id, date_text, turns in triples:
        messages = [
            {"role": t["role"], "content": t["content"]}
            for t in turns
            if (t.get("content") or "").strip()
        ]
        if not messages:
            continue
        sessions.append(
            AdaptedSession(
                session_id=session_id,
                occurred_at=parse_timestamp(date_text),
                messages=tuple(messages),
            )
        )
    sessions.sort(key=lambda s: s.occurred_at)
    return LongMemEvalQuestion(
        question_id=instance["question_id"],
        ability=ability(instance),
        question_type=instance["question_type"],
        question=instance["question"],
        answer=instance["answer"],
        question_date=instance["question_date"],
        is_abstention="_abs" in instance["question_id"],
        sessions=tuple(sessions),
        answer_session_ids=tuple(instance.get("answer_session_ids", [])),
    )
