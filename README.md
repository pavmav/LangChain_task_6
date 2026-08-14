# Shoply — бренд-ассистент

Консольный бот поддержки магазина Shoply на LangChain: голос бренда задаётся YAML-гайдом, в промпт подмешиваются few-shot примеры, ответы приходят в структурированном виде `answer` / `tone` / `actions`. Скрипт `src/style_eval.py` прогоняет тестовые вопросы и сохраняет отчёт о соответствии стилю.

## Структура

```
app_lc.py              # чат-бот в стиле бренда
src/brand_chain.py     # LangChain-цепочка + демо
src/style_eval.py      # автооценка стиля
data/style_guide.yaml  # голос бренда
data/few_shots.jsonl   # примеры «как надо»
data/eval_prompts.txt  # 10 тестовых вопросов
data/faq.json
data/orders.json
reports/style_eval.json
```

Правила стиля живут в данных, а не в коде: меняйте `style_guide.yaml` и `few_shots.jsonl`, чтобы скорректировать тон.

## Установка

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

В `.env` укажите `OPENAI_API_KEY` и при необходимости `OPENAI_MODEL` / `OPENAI_API_BASE` (подойдёт любой OpenAI-совместимый endpoint, например Ollama).

## Запуск

```powershell
python src/brand_chain.py
python app_lc.py
python src/style_eval.py
```

- `brand_chain.py` — демо цепочки на трёх вопросах, печатает JSON (`answer`, `tone`, `actions`).
- `app_lc.py` — интерактивный чат. Команды: `/order <id>` (например `/order 98765`), `сброс`, `выход`. Клиенту показываются `answer` и `actions`; поле `tone` служебное.
- `style_eval.py` — отвечает на 10 промптов из `data/eval_prompts.txt`, считает rule-score и LLM-оценку, сохраняет `reports/style_eval.json`. Ожидаемый `mean_final` ≥ 80.

## Как собирается промпт

`system` (правила из YAML) + few-shot из `few_shots.jsonl` + FAQ/статусы заказов + вопрос пользователя. Модель не должна выдумывать факты вне FAQ и `orders.json`: при отсутствии данных используется формулировка из `fallback.no_data`.
