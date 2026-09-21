"""Aggregation and Markdown rendering for a LongMemEval run.

Accuracy is over judged outcomes only; judge errors and condition errors
are counted separately and surfaced, never folded into incorrect. The
report carries the comparability caveat required by the design spec.
"""

from __future__ import annotations

from evals.longmemeval.dataset import ABILITIES

CONDITIONS = ("memcache", "naive_rag")

CAVEAT = (
    "Scores are from a 50-question stratified sample answered and judged "
    "by a local qwen3:14b model, so absolute numbers are not comparable "
    "to the paper's leaderboard (frontier answerers, full 500 questions). "
    "The relative comparison between conditions is the measurement. "
    "full_transcript is omitted because a LongMemEval_S haystack is "
    "roughly 115k tokens, beyond reasonable local answering; no_memory is "
    "omitted because the comparison of interest is between retrieval "
    "systems. Third-party memory systems can be added later as further "
    "conditions under this same answerer and judge."
)


def summarize(rows: list[dict]) -> dict:
    def bucket() -> dict:
        return {
            c: {
                "judged": 0,
                "correct": 0,
                "judge_errors": 0,
                "errors": 0,
                "tokens": [],
                "latencies": [],
            }
            for c in CONDITIONS
        }

    by_ability = {a: bucket() for a in ABILITIES}
    failed_questions = []
    for row in rows:
        if row.get("error"):
            failed_questions.append((row["question_id"], row["error"]))
            continue
        for outcome in row["outcomes"]:
            stats = by_ability[row["ability"]].get(outcome["condition"])
            if stats is None:
                continue
            if outcome.get("error"):
                stats["errors"] += 1
                continue
            stats["tokens"].append(outcome["context_tokens"])
            stats["latencies"].append(outcome["latency_seconds"])
            if outcome["correct"] is None:
                stats["judge_errors"] += 1
            else:
                stats["judged"] += 1
                stats["correct"] += int(outcome["correct"])

    def finalize(stats: dict) -> dict:
        judged = stats["judged"]
        return {
            "judged": judged,
            "accuracy": stats["correct"] / judged if judged else None,
            "judge_errors": stats["judge_errors"],
            "errors": stats["errors"],
            "mean_context_tokens": (
                sum(stats["tokens"]) / len(stats["tokens"]) if stats["tokens"] else None
            ),
            "mean_latency_seconds": (
                sum(stats["latencies"]) / len(stats["latencies"])
                if stats["latencies"]
                else None
            ),
        }

    finalized = {
        a: {c: finalize(s) for c, s in buckets.items()}
        for a, buckets in by_ability.items()
    }
    overall = {}
    for c in CONDITIONS:
        merged = {
            "judged": sum(by_ability[a][c]["judged"] for a in ABILITIES),
            "correct": sum(by_ability[a][c]["correct"] for a in ABILITIES),
            "judge_errors": sum(by_ability[a][c]["judge_errors"] for a in ABILITIES),
            "errors": sum(by_ability[a][c]["errors"] for a in ABILITIES),
            "tokens": [t for a in ABILITIES for t in by_ability[a][c]["tokens"]],
            "latencies": [
                v for a in ABILITIES for v in by_ability[a][c]["latencies"]
            ],
        }
        overall[c] = finalize(merged)
    return {
        "by_ability": finalized,
        "overall": overall,
        "failed_questions": failed_questions,
        "n_questions": len(rows),
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.0f}%"


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}"


def render_markdown(rows: list[dict], title: str) -> str:
    s = summarize(rows)
    lines = [f"# {title}", "", CAVEAT, ""]
    lines.append("## Accuracy by ability")
    lines.append("")
    lines.append("| Ability | " + " | ".join(CONDITIONS) + " |")
    lines.append("|---|" + "---|" * len(CONDITIONS))
    for a in ABILITIES:
        cells = [
            f"{_pct(s['by_ability'][a][c]['accuracy'])} "
            f"(n={s['by_ability'][a][c]['judged']})"
            for c in CONDITIONS
        ]
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    cells = [
        f"{_pct(s['overall'][c]['accuracy'])} (n={s['overall'][c]['judged']})"
        for c in CONDITIONS
    ]
    lines.append("| **overall** | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Cost")
    lines.append("")
    lines.append("| Condition | mean context tokens | mean answer latency (s) |")
    lines.append("|---|---|---|")
    for c in CONDITIONS:
        o = s["overall"][c]
        latency = o["mean_latency_seconds"]
        lines.append(
            f"| {c} | {_num(o['mean_context_tokens'])} | "
            f"{'n/a' if latency is None else f'{latency:.1f}'} |"
        )
    lines.append("")
    judge_errors = sum(s["overall"][c]["judge_errors"] for c in CONDITIONS)
    cond_errors = sum(s["overall"][c]["errors"] for c in CONDITIONS)
    if judge_errors or cond_errors or s["failed_questions"]:
        lines.append("## Failures")
        lines.append("")
        if judge_errors:
            lines.append(f"- Judge errors (excluded from accuracy): {judge_errors}")
        if cond_errors:
            lines.append(f"- Condition errors: {cond_errors}")
        for qid, err in s["failed_questions"]:
            lines.append(f"- {qid}: {err}")
        lines.append("")
    return "\n".join(lines)
