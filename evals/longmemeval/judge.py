"""The benchmark's official answer-correctness judge, run locally.

Templates are verbatim from LongMemEval's evaluate_qa.py (MIT licence, see
THIRD_PARTY_NOTICES.md). The official
parser accepts any response containing "yes"; this parser is stricter in
one way only: a response containing neither "yes" nor "no" raises
JudgeParseError so an off-script judge is recorded as an error rather
than silently coerced to incorrect.
"""

from __future__ import annotations

import os
import re

import httpx

JUDGE_MODEL = os.environ.get("LONGMEMEVAL_JUDGE_MODEL", "qwen3:14b")
JUDGE_TIMEOUT = float(os.environ.get("LONGMEMEVAL_JUDGE_TIMEOUT", "300"))

_STANDARD = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."

_TEMPORAL = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."

_KNOWLEDGE_UPDATE = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."

_PREFERENCE = "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."

_ABSTENTION = "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."

_BY_TYPE = {
    "single-session-user": _STANDARD,
    "single-session-assistant": _STANDARD,
    "multi-session": _STANDARD,
    "temporal-reasoning": _TEMPORAL,
    "knowledge-update": _KNOWLEDGE_UPDATE,
    "single-session-preference": _PREFERENCE,
}


class JudgeParseError(Exception):
    """The judge produced neither yes nor no."""


def judge_prompt(
    question_type: str, abstention: bool, question: str, answer: str, response: str
) -> str:
    template = _ABSTENTION if abstention else _BY_TYPE[question_type]
    return template.format(question, answer, response)


def parse_verdict(text: str) -> bool:
    lowered = text.casefold()
    if re.search(r"\byes\b", lowered):
        return True
    if re.search(r"\bno\b", lowered):
        return False
    raise JudgeParseError(text[:200])


def judge_answer(
    question_type: str,
    abstention: bool,
    question: str,
    answer: str,
    response: str,
    model: str = JUDGE_MODEL,
) -> bool:
    from app.config import settings
    from frontend.demo_runtime import strip_think

    prompt = judge_prompt(question_type, abstention, question, answer, response)
    resp = httpx.post(
        settings.ollama_base_url.rstrip("/") + "/api/generate",
        json={
            "model": model,
            "prompt": prompt + " /no_think",
            "stream": False,
            "options": {"temperature": 0.0},
        },
        timeout=JUDGE_TIMEOUT,
    )
    resp.raise_for_status()
    return parse_verdict(strip_think((resp.json().get("response") or "").strip()))
