from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any
import warnings

warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

import yaml
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent.parent
load_dotenv(BASE / ".env", override=True)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

STATUS_LABELS = {
    "in_transit": "в пути",
    "delivered": "доставлен",
    "processing": "в обработке",
}

ORDER_ID_RE = re.compile(r"\b(\d{4,})\b")


class BrandReply(BaseModel):
    answer: str = Field(description="Краткий ответ клиенту в голосе бренда")
    tone: str = Field(
        description="Контроль тона: да/нет и одна фраза, почему"
    )
    actions: list[str] = Field(
        default_factory=list,
        description="Следующие шаги для клиента, 0–3 пункта",
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _load_few_shots(path: Path) -> list[dict[str, str]]:
    examples = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


STYLE = _load_yaml(BASE / "data" / "style_guide.yaml")
FAQ = _load_json(BASE / "data" / "faq.json")
ORDERS = _load_json(BASE / "data" / "orders.json")
FEW_SHOTS = _load_few_shots(BASE / "data" / "few_shots.jsonl")


def format_faq(faq: list[dict]) -> str:
    lines = []
    for i, item in enumerate(faq, start=1):
        lines.append(f"{i}. Вопрос: {item['q']}\n   Ответ: {item['a']}")
    return "\n".join(lines)


def format_order(order_id: str, order: dict) -> str:
    status = order.get("status", "unknown")
    status_text = STATUS_LABELS.get(status, status)
    parts = [f"Заказ {order_id}: статус — {status_text}."]
    if "eta_days" in order:
        parts.append(f"Ожидаемая доставка: через {order['eta_days']} дн.")
    if "carrier" in order:
        parts.append(f"Служба доставки: {order['carrier']}.")
    if "delivered_at" in order:
        parts.append(f"Дата доставки: {order['delivered_at']}.")
    if "note" in order:
        parts.append(order["note"])
    return " ".join(parts)


def lookup_order(order_id: str) -> str:
    order = ORDERS.get(order_id)
    if not order:
        return (
            f"Заказ с номером {order_id} не найден. "
            "Проверьте номер или обратитесь в поддержку с чеком."
        )
    return format_order(order_id, order)


def resolve_order_context(question: str, extra_context: str = "") -> str:
    chunks: list[str] = []
    if extra_context:
        chunks.append(extra_context)
    for order_id in ORDER_ID_RE.findall(question):
        order = ORDERS.get(order_id)
        if order:
            formatted = format_order(order_id, order)
            if formatted not in chunks:
                chunks.append(formatted)
        else:
            missing = f"Заказ {order_id} в базе не найден."
            if missing not in chunks:
                chunks.append(missing)
    return "\n".join(chunks)


def _format_few_shots(examples: list[dict[str, str]]) -> str:
    blocks = []
    for ex in examples:
        blocks.append(f"Клиент: {ex['user']}\nАссистент: {ex['assistant']}")
    return "\n\n".join(blocks)


def build_system_prompt(order_context: str = "") -> str:
    tone = STYLE["tone"]
    avoid = ", ".join(tone["avoid"])
    must = ", ".join(tone["must_include"])
    fallback = STYLE["fallback"]["no_data"]
    orders_block = order_context.strip() or "Нет данных по конкретным заказам."

    return (
        f"Ты бренд-ассистент интернет-магазина «{STYLE['brand']}».\n"
        f"Персона: {tone['persona']}.\n"
        f"Обращайся к клиенту только на «Вы», никогда на «ты».\n"
        f"Поле answer: не больше {tone['sentences_max']} предложений, "
        "простые формулировки, без эмодзи, без «!!!», без канцелярита и сленга.\n"
        "Не копируй грубый или панибратский тон клиента: всегда сохраняй деловой стиль.\n"
        f"Избегай: {avoid}.\n"
        f"Обязательно: {must}.\n"
        "Поле tone — служебная мета-информация для разработчика, всегда в формате "
        "«да — …» или «нет — …» с одной короткой фразой, почему ответ совпадает или не совпадает с голосом бренда.\n"
        "Поле actions — 0–3 конкретных шага для клиента. Если шагов нет, верни пустой список.\n"
        "Используй только факты из FAQ и блока «Данные о заказах». "
        "Не выдумывай политики, сроки, адреса пунктов выдачи, акции и способы оплаты.\n"
        "Не утверждай «можно» или «нельзя», если этого нет в FAQ. "
        "Если прямого ответа нет (объединение заказов, пункты самовывоза, адреса складов и т.п.) — "
        f"в answer используй формулировку: «{fallback}»\n"
        "Исключение: если клиент спрашивает про вариант, которого нет в явном списке FAQ "
        "(например, криптовалюта при известном списке оплаты), скажи, что такого варианта нет, "
        "и перечисли доступные из FAQ.\n"
        "По заказам сообщай только статус и поля из данных, не додумывай этапы обработки.\n\n"
        f"Примеры стиля (так нужно отвечать в поле answer):\n{_format_few_shots(FEW_SHOTS)}\n\n"
        f"FAQ:\n{format_faq(FAQ)}\n\n"
        f"Данные о заказах:\n{orders_block}"
    )


def get_llm() -> ChatOpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY не задан. Скопируйте .env.example в .env и укажите ключ."
        )

    kwargs: dict[str, Any] = {
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "temperature": 0.2,
        "timeout": 60,
        "api_key": api_key,
    }
    base_url = os.getenv("OPENAI_API_BASE")
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


def build_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "{system_rules}"),
            MessagesPlaceholder(variable_name="history", optional=True),
            ("human", "{question}"),
        ]
    )
    llm = get_llm().with_structured_output(BrandReply)
    return prompt | llm


_CHAIN = None


def get_chain():
    global _CHAIN
    if _CHAIN is None:
        _CHAIN = build_chain()
    return _CHAIN


def ask(
    question: str,
    extra_context: str = "",
    history: list | None = None,
) -> BrandReply:
    order_context = resolve_order_context(question, extra_context)
    return get_chain().invoke(
        {
            "system_rules": build_system_prompt(order_context),
            "history": history or [],
            "question": question,
        }
    )


def demo() -> None:
    samples = [
        "Как оформить возврат?",
        "Заказ 98765 — что со статусом?",
        "Вы принимаете криптовалюту?",
    ]
    print(f"Демо цепочки бренда {STYLE['brand']}\n")
    for question in samples:
        reply = ask(question)
        print(f"Вы: {question}")
        print(json.dumps(reply.model_dump(), ensure_ascii=False, indent=2))
        print()


if __name__ == "__main__":
    demo()
