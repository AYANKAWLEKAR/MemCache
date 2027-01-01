"""Serve the tutor on this machine.

    .venv/bin/python -m tutor.server                      # http://127.0.0.1:8502
    .venv/bin/python -m tutor.server --model qwen3:14b    # local model, no cost

Uses Claude when a key is in the shell or in `.env`, otherwise local Ollama.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterator
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agents.memory import MemoryUnavailable
from tutor import prompts
from tutor.service import Busy, Tutor

HERE = Path(__file__).resolve().parent
PORT = 8502


class NewStudent(BaseModel):
    name: str


class NewMessage(BaseModel):
    text: str
    rival: str


def create_app(tutor: Tutor, *, problems: Callable[[], list[str]]) -> FastAPI:
    app = FastAPI(title="College application tutor", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def same_origin_only(request: Request, call_next):
        """Refuse requests sent by other web pages. A message can cost money."""
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
            return JSONResponse({"detail": "Open the tutor on its own page."}, 403)
        return await call_next(request)

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    def fails_with(kind: type[Exception], code: int) -> None:
        @app.exception_handler(kind)
        def handler(_request: Request, exc: Exception) -> JSONResponse:
            detail = exc.args[0] if exc.args else str(exc)
            return JSONResponse({"detail": str(detail)}, code)

    fails_with(ValueError, 400)
    fails_with(KeyError, 404)
    fails_with(Busy, 409)
    fails_with(MemoryUnavailable, 503)

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(HERE / "static" / "index.html")

    @app.get("/api/status")
    def status() -> dict:
        return {
            "model": tutor.model.name,
            "paid": tutor.model.paid,
            "spent_usd": tutor.spent,
            "max_usd": tutor.max_usd,
            "rivals": list(tutor.naive),
            "students": tutor.students(),
            "problems": problems(),
            "questions": prompts.EXAMPLE_QUESTIONS,
        }

    @app.post("/api/students", status_code=201)
    def add_student(body: NewStudent) -> dict:
        return tutor.add_student(body.name)

    @app.post("/api/example", status_code=201)
    def add_example() -> dict:
        return tutor.add_example()

    @app.get("/api/students/{student_id}")
    def state(student_id: str) -> dict:
        return tutor.state(student_id)

    @app.delete("/api/students/{student_id}", status_code=204)
    def delete_student(student_id: str) -> Response:
        tutor.delete_student(student_id)
        return Response(status_code=204)

    @app.post("/api/students/{student_id}/sessions", status_code=201)
    def open_session(student_id: str) -> dict:
        return tutor.open_session(student_id)

    @app.post("/api/sessions/{session_id}/end", status_code=202)
    def end_session(session_id: str) -> dict:
        tutor.end_session(session_id)
        return {}

    @app.post("/api/sessions/{session_id}/file", status_code=202)
    def retry_filing(session_id: str) -> dict:
        tutor.retry_filing(session_id)
        return {}

    @app.post("/api/sessions/{session_id}/messages")
    def chat(session_id: str, body: NewMessage) -> StreamingResponse:
        events = tutor.chat(session_id, body.text, rival=body.rival)

        def lines() -> Iterator[str]:
            for event in events:
                yield json.dumps(event) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store"})

    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    return app


def build(model: str | None, effort: str, max_usd: float, database: Path) -> Tutor:
    from agents.llm import default_model
    from agents.memory import FullHistory, NoMemory, VectorSearch, minilm
    from agents.service import memcache_memory, one_embedding_at_a_time
    from tutor.store import Store

    memcache = memcache_memory()
    # A session is stored while the student keeps talking.
    one_embedding_at_a_time()
    minilm(["load the model now, not on the first message"])
    return Tutor(
        Store(database), memcache, default_model(model, effort=effort),
        naive={"vector_search": VectorSearch(), "full_history": FullHistory(),
               "no_memory": NoMemory()},
        max_usd=max_usd,
    )


def main() -> None:
    import uvicorn

    from agents.llm import DEFAULT_EFFORT
    from agents.service import service_problems

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="for example claude-opus-5-6 or qwen3:14b")
    parser.add_argument("--effort", default=DEFAULT_EFFORT, help="Claude only")
    parser.add_argument("--max-usd", type=float, default=5.0,
                        help="stop calling Claude after this much in one run")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--database", type=Path, default=HERE / "data" / "tutor.db")
    args = parser.parse_args()

    problems = service_problems()
    if problems:
        raise SystemExit("MemCache is not ready:\n  - " + "\n  - ".join(problems))
    tutor = build(args.model, args.effort, args.max_usd, args.database)
    print(f"Answering with {tutor.model.name}. Open http://127.0.0.1:{args.port}", flush=True)
    try:
        uvicorn.run(create_app(tutor, problems=service_problems),
                    host="127.0.0.1", port=args.port, log_level="warning")
    finally:
        print("Finishing any session that is being filed.", flush=True)
        tutor.close()


if __name__ == "__main__":
    main()
