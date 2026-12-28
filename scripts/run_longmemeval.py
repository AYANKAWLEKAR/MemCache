"""Run the LongMemEval benchmark and write a dated report.

Usage (stack + Ollama with qwen3:14b required):

    .venv/bin/python scripts/run_longmemeval.py                  # 10 per ability
    .venv/bin/python scripts/run_longmemeval.py --smoke          # 2 questions
    .venv/bin/python scripts/run_longmemeval.py --resume evals/results/longmemeval-2026-09-21.jsonl

A resumed run retries questions that failed. Model replies made while seeding
are cached under evals/longmemeval/data/, so rerunning after a retrieval-only
change skips most of the seeding cost; --no-ingest-cache turns that off.

Design: docs/superpowers/specs/2026-09-20-longmemeval-benchmark-design.md.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402

from evals.longmemeval.adapter import adapt  # noqa: E402
from evals.longmemeval.dataset import (  # noqa: E402
    ABILITIES,
    DATA_DIR,
    load_dataset,
    stratified_sample,
)
from evals.longmemeval.judge import JUDGE_MODEL  # noqa: E402
from evals.longmemeval.report import render_markdown, summarize  # noqa: E402
from evals.longmemeval.runner import (  # noqa: E402
    ANSWER_MODEL,
    OllamaUnavailableError,
    is_complete,
    load_checkpoint,
    run_benchmark,
)
from evals.runner import preflight, utcnow_stamp  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-type", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--types", nargs="*", default=None,
                        help=f"ability filter, from {ABILITIES}")
    parser.add_argument("--out-dir", default="evals/results")
    parser.add_argument("--smoke", action="store_true",
                        help="run only the first 2 sampled questions")
    parser.add_argument("--resume", default=None,
                        help="existing .jsonl checkpoint to continue")
    parser.add_argument("--no-ingest-cache", action="store_true",
                        help="call Ollama for every seeding step")
    args = parser.parse_args()

    problems = preflight()
    if problems:
        print("The benchmark needs the full stack. Unhealthy dependencies:")
        for p in problems:
            print(f"  - {p}")
        print("\nRemediation:")
        print("  docker compose up -d redis postgres neo4j")
        print("  ollama pull qwen2.5:3b && ollama pull qwen3:14b")
        return 1
    missing = _missing_models({ANSWER_MODEL, JUDGE_MODEL})
    if missing:
        print(f"Missing Ollama models: {missing}. Run: ollama pull qwen3:14b")
        return 1

    instances = load_dataset()
    sample = stratified_sample(instances, args.per_type, args.seed, args.types)
    questions = [adapt(i) for i in sample]
    if args.smoke:
        questions = questions[:2]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        checkpoint = Path(args.resume)
        stem = checkpoint.stem
    else:
        base = f"longmemeval-{utcnow_stamp()}"
        stem = _fresh_stem(out_dir, base)
        checkpoint = out_dir / f"{stem}.jsonl"
    md_path = out_dir / f"{stem}.md"
    json_path = out_dir / f"{stem}.json"

    total = len(questions)

    def progress(index: int, question) -> None:
        print(f"[{index + 1}/{total}] {question.question_id} "
              f"({question.ability}, {len(question.sessions)} sessions)",
              flush=True)

    interrupted = False
    aborted: str | None = None
    rows: list[dict] = []
    try:
        rows = run_benchmark(
            questions,
            checkpoint,
            progress_cb=progress,
            ingest_cache=None if args.no_ingest_cache else DATA_DIR / "ingest_cache",
        )
    except KeyboardInterrupt:
        interrupted = True
        rows = load_checkpoint(checkpoint)
    except OllamaUnavailableError as exc:
        aborted = str(exc)
        rows = load_checkpoint(checkpoint)
    finally:
        if rows:
            suffix = " (partial)" if interrupted or aborted else ""
            title = f"LongMemEval_S, {utcnow_stamp()}{suffix}"
            md_path.write_text(render_markdown(rows, title))
            json_path.write_text(json.dumps(
                {"summary": summarize(rows), "results": rows}, indent=2
            ))
    print(f"\nReport: {md_path}\nRaw results: {json_path}\nCheckpoint: {checkpoint}")
    failed = sum(1 for r in rows if not is_complete(r))
    if aborted:
        print(f"ABORTED: {aborted}. Restart Ollama before resuming.")
    if failed:
        print(f"WARNING: {failed} question(s) failed and will be retried on resume.")
    if interrupted or aborted or failed:
        print(f"{len(rows) - failed}/{total} questions complete; resume with:")
        print(f"  {resume_command(sys.argv[1:], str(checkpoint))}")
    if interrupted:
        return 130
    return 1 if aborted or failed else 0


def resume_command(argv: list[str], checkpoint: str) -> str:
    """The command that continues this run on the same question sample."""
    kept: list[str] = []
    skip_value = False
    for arg in argv:
        if skip_value:
            skip_value = False
        elif arg == "--resume":
            skip_value = True
        elif not arg.startswith("--resume="):
            kept.append(arg)
    return ".venv/bin/python scripts/run_longmemeval.py " + shlex.join(
        [*kept, "--resume", checkpoint]
    )


def _missing_models(wanted: set[str]) -> set[str]:
    from app.config import settings

    try:
        resp = httpx.get(
            settings.ollama_base_url.rstrip("/") + "/api/tags", timeout=10
        )
        resp.raise_for_status()
        have = {m["name"] for m in resp.json().get("models", [])}
    except Exception as exc:
        return {f"(could not list models: {exc})"}
    return {w for w in wanted if w not in have and f"{w}:latest" not in have}


def _fresh_stem(out_dir: Path, base: str) -> str:
    """A stem is taken if ANY of md/json/jsonl exists (crash orphans jsonl)."""

    def taken(stem: str) -> bool:
        return any(
            (out_dir / f"{stem}.{e}").exists() for e in ("md", "json", "jsonl")
        )

    stem, n = base, 2
    while taken(stem):
        stem = f"{base}-{n}"
        n += 1
    return stem


if __name__ == "__main__":
    raise SystemExit(main())
