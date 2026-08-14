from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

load_dotenv(ROOT / ".env", override=True)

from brand_chain import STYLE, ask, lookup_order  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")

ORDER_CMD_RE = re.compile(r"^/order\s+(\S+)\s*$", flags=re.IGNORECASE)


def render_reply(answer: str, actions: list[str]) -> str:
    lines = [answer]
    if actions:
        lines.append("")
        for step in actions[:3]:
            lines.append(f"- {step}")
    return "\n".join(lines)


def main() -> None:
    brand = STYLE["brand"]
    print(
        f"Бренд-ассистент «{brand}» запущен.\n"
        "  - Задавайте вопросы по FAQ магазина\n"
        "  - Статус заказа: /order <id>\n"
        "  - Очистка контекста: сброс\n"
        "  - Выход: выход\n"
    )

    history: list = []

    while True:
        try:
            user_text = input("Вы: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nБот: Завершение работы.")
            break

        if not user_text:
            continue

        lowered = user_text.lower()
        if lowered in ("выход", "стоп", "конец", "/exit", "/quit"):
            print("Бот: До свидания. Рады были помочь.")
            break

        if lowered in ("сброс", "/reset"):
            history = []
            print("Бот: Контекст диалога очищен. Чем ещё могу помочь?")
            continue

        extra_context = ""
        question = user_text
        order_match = ORDER_CMD_RE.match(user_text)
        if order_match or user_text.strip().lower() == "/order":
            if not order_match:
                print("Бот: Укажите номер заказа: /order <id>, например /order 98765.")
                continue
            extra_context = lookup_order(order_match.group(1))
            question = f"Клиент запросил статус заказа {order_match.group(1)}."

        try:
            reply = ask(question, extra_context=extra_context, history=history)
        except Exception as exc:
            print(f"Бот: [Ошибка] {exc}")
            continue

        history.append(HumanMessage(content=user_text))
        history.append(AIMessage(content=reply.answer))

        print(f"Бот: {render_reply(reply.answer, reply.actions)}")


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY не задан. Скопируйте .env.example в .env и укажите ключ."
        )
    main()
