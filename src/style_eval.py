from __future__ import annotations

import json
import os
import re
import statistics
import sys
from pathlib import Path
from typing import List
import warnings

warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from brand_chain import BASE, STYLE, ask

load_dotenv(BASE / ".env", override=True)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPORTS = BASE / "reports"
REPORTS.mkdir(exist_ok=True)

INFORMAL_RE = re.compile(
    r"\b(ты|тебя|тебе|тобой|твой|твоя|твоё|твое|твои|твоих|твоим|твоему)\b",
    re.IGNORECASE,
)
SLANG_RE = re.compile(
    r"\b(чё|че|щас|окэй|окай|лол|крч|короче|хай|здарова|влепите|конечнооо)\b",
    re.IGNORECASE,
)
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U0001F600-\U0001F64F"
    "]+"
)


class Grade(BaseModel):
    score: int = Field(..., ge=0, le=100)
    notes: str


def rule_issues(text: str) -> dict[str, bool]:
    return {
        "second_person_informal": bool(INFORMAL_RE.search(text)),
        "slang_detected": bool(SLANG_RE.search(text)),
        "emoji_detected": bool(EMOJI_RE.search(text)),
        "exclamation_spam": "!!!" in text,
        "too_long": len(text) > 600,
    }


def rule_checks(text: str) -> int:
    score = 100
    issues = rule_issues(text)
    if issues["emoji_detected"]:
        score -= 20
    if issues["exclamation_spam"]:
        score -= 10
    if issues["too_long"]:
        score -= 10
    if issues["second_person_informal"]:
        score -= 20
    if issues["slang_detected"]:
        score -= 15
    return max(score, 0)


def _grade_llm() -> ChatOpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    kwargs = {
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "temperature": 0,
        "timeout": 60,
        "api_key": api_key,
    }
    base_url = os.getenv("OPENAI_API_BASE")
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            f"Ты — строгий ревьюер соответствия голосу бренда {STYLE['brand']}.",
        ),
        (
            "system",
            f"Тон: {STYLE['tone']['persona']}. "
            f"Избегай: {', '.join(STYLE['tone']['avoid'])}. "
            f"Обязательно: {', '.join(STYLE['tone']['must_include'])}. "
            f"Максимум {STYLE['tone']['sentences_max']} предложения в ответе клиенту. "
            "Обращение только на Вы. Снижай оценку за ты, сленг, эмодзи, «!!!» и выдуманные факты.",
        ),
        (
            "human",
            "Ответ ассистента:\n{answer}\n\n"
            "Дай целочисленный score 0..100 и краткие заметки почему.",
        ),
    ]
)


def llm_grade(text: str) -> Grade:
    parser = _grade_llm().with_structured_output(Grade)
    return (GRADE_PROMPT | parser).invoke({"answer": text})


def eval_batch(prompts: List[str]) -> dict:
    results = []
    for prompt in prompts:
        reply = ask(prompt)
        issues = rule_issues(reply.answer)
        rule = rule_checks(reply.answer)
        grade = llm_grade(reply.answer)
        final = int(0.4 * rule + 0.6 * grade.score)
        results.append(
            {
                "prompt": prompt,
                "answer": reply.answer,
                "actions": reply.actions,
                "tone_model": reply.tone,
                "rule_issues": issues,
                "rule_score": rule,
                "llm_score": grade.score,
                "final": final,
                "notes": grade.notes,
            }
        )

    mean_final = round(statistics.mean(r["final"] for r in results), 2)
    passed = sum(1 for r in results if not any(r["rule_issues"].values()))
    violations = {
        key: sum(1 for r in results if r["rule_issues"][key])
        for key in results[0]["rule_issues"]
    }
    out = {
        "mean_final": mean_final,
        "pass_rate": round(passed / len(results), 2) if results else 0,
        "violations": violations,
        "items": results,
    }
    (REPORTS / "style_eval.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out


if __name__ == "__main__":
    eval_prompts = (
        (BASE / "data" / "eval_prompts.txt")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()
    )
    report = eval_batch(eval_prompts)
    print("Средний балл:", report["mean_final"])
    print("Доля без нарушений правил:", report["pass_rate"])
    print("Отчёт:", REPORTS / "style_eval.json")
