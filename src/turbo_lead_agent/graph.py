from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from langgraph.checkpoint.sqlite import SqliteSaver

from turbo_lead_agent.price_store import PriceStore


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)


PRICE_CSV_PATH = os.getenv("PRICE_CSV_PATH", str(PROJECT_ROOT / "data" / "price.csv"))
CHECKPOINT_DB_PATH = os.getenv("CHECKPOINT_DB_PATH", str(PROJECT_ROOT / "checkpoints.sqlite"))


_store = PriceStore.from_csv(PRICE_CSV_PATH)

@tool
def list_categories() -> str:
    """Вернуть список категорий услуг из прайс-листа."""
    cats = _store.categories()
    if not cats:
        return "Категории не найдены в прайсе."
    return "Категории из прайса:\n- " + "\n- ".join(cats)


class FindArgs(BaseModel):

    query: str | None = Field(default=None, description="Запрос пользователя (предпочтительно).")
    input: str | None = Field(default=None, description="Альтернативное имя поля для запроса.")
    text: str | None = Field(default=None, description="Ещё одно альтернативное имя поля для запроса.")


@tool(args_schema=FindArgs)
def find_service_or_category(query: str | None = None, input: str | None = None, text: str | None = None) -> str:
    """
    Поиск по прайс-листу (услуги и категории).
    Возвращает только то, что реально есть в прайсе.
    """
    q = (query or input or text or "").strip()
    if not q:
        return "Пустой запрос. Уточните, какую услугу или категорию вы хотите найти."

    services = _store.find_services(q, limit=8)
    cat_items = _store.find_by_category(q, limit=20)

    if not services and not cat_items:
        return (
            "Ничего не нашёл в прайс-листе по вашему запросу. "
            "Уточните формулировку (например, точное название услуги или категории)."
        )

    lines: list[str] = []
    if services:
        lines.append("Совпадения по услугам:")
        for it in services:
            lines.append(f"- {it.service} — {it.price} ₽ (категория: {it.category})")

    if cat_items:
        lines.append("\nСовпадения по категории (подборка услуг):")
        for it in cat_items:
            lines.append(f"- {it.service} — {it.price} ₽ (категория: {it.category})")

    return "\n".join(lines)



def _build_llm() -> ChatOpenAI:
    api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Не найден OPENROUTER_API_KEY в окружении (.env).")

    return ChatOpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        model=os.getenv("OPENROUTER_MODEL", "openai/gpt-oss-20b:free"),
        temperature=0,
        max_retries=6,
        default_headers={
            "HTTP-Referer": "http://localhost",
            "X-Title": "turbo-lead-agent",
        },
    )



SYSTEM_PROMPT = (
    "Ты русскоязычный ассистент автосервиса по продажам.\n"
    "Отвечай ТОЛЬКО на русском.\n\n"
    "ОБЯЗАТЕЛЬНОЕ ПРАВИЛО:\n"
    "Если сообщение пользователя НЕ является просто приветствием/прощанием, "
    "а содержит запрос про услугу/стоимость/категорию — ВСЕГДА сначала вызови инструмент "
    "`find_service_or_category` и передай туда текст запроса.\n\n"
    "ПОСЛЕ ВЫЗОВА ИНСТРУМЕНТА:\n"
    "- Если инструмент вернул найденные позиции — кратко сообщи цену(ы) и попроси уточнить выбор, если вариантов несколько.\n"
    "- Если инструмент сообщил, что ничего не найдено — скажи, что этого нет в прайсе, и попроси уточнить формулировку.\n\n"
    "ЗАПРЕТЫ:\n"
    "- Нельзя придумывать услуги, цены, скидки, сроки, адреса.\n"
    "- Нельзя писать внутренние заметки/план/рассуждения. Никаких протечек рассуждений быть не должно.\n"
)


def _running_under_langgraph_api() -> bool:
    return (
        os.getenv("LANGGRAPH_API_URL") is not None
        or os.getenv("LANGGRAPH_ENV") is not None
        or os.getenv("LANGGRAPH_RUNTIME") is not None
    )



tools = [list_categories, find_service_or_category]
llm = _build_llm()

checkpointer = None
if not _running_under_langgraph_api():
    conn = sqlite3.connect(CHECKPOINT_DB_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

graph = create_react_agent(
    model=llm,
    tools=tools,
    prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,  
)
