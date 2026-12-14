from __future__ import annotations

import json
import html
import os
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

from app.agent_tools import (
    AgentToolRegistry,
    CheckDuplicateBugInput,
    CreateBugTicketInput,
    GenerateTestCasesInput,
    SearchQuery,
)


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=8000)
    confirmed_ticket_creation: bool = False
    max_tool_steps: int = Field(default=6, ge=1, le=12)


class AgentToolTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


class AgentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    answer: str
    tool_calls: list[AgentToolTrace] = Field(default_factory=list)


AGENT_SYSTEM_PROMPT = """Ты QA-агент. Используй доступные инструменты для решения задачи.

Для нового требования сначала ищи похожие тест-кейсы и баги, затем при необходимости генерируй кейсы.
Для явного бага сначала проверь дубль в трекере. Если дубль найден, сообщи ссылку или ID и не создавай новый тикет.
Если дубля нет, подготовь тикет и запроси подтверждение пользователя. Никогда не создавай тикет,
если подтверждение не передано отдельным запросом с confirmed_ticket_creation=true.
Не называй инструментом генерации внутренние ответы; передавай только найденный контекст.
Все текстовые результаты для пользователя пиши по-русски."""


def tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "search_similar_testcases",
                "description": "Найти похожие старые тест-кейсы.",
                "parameters": SearchQuery.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_similar_bugs",
                "description": "Найти похожие записи из истории багов.",
                "parameters": SearchQuery.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "generate_testcases",
                "description": "Сгенерировать тест-кейсы с найденным контекстом.",
                "parameters": GenerateTestCasesInput.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_duplicate_bug",
                "description": "Проверить локальный трекер на похожий баг.",
                "parameters": CheckDuplicateBugInput.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "create_bug_ticket",
                "description": "Предложить или создать тикет после подтверждения.",
                "parameters": CreateBugTicketInput.model_json_schema(),
            },
        },
    ]


def _message_value(message: Any, name: str, default: Any = None) -> Any:
    if isinstance(message, dict):
        return message.get(name, default)
    return getattr(message, name, default)


def _tool_call_value(tool_call: Any, name: str, default: Any = None) -> Any:
    if isinstance(tool_call, dict):
        return tool_call.get(name, default)
    return getattr(tool_call, name, default)


def run_agent(
    payload: AgentRequest,
    client: OpenAI,
    registry: AgentToolRegistry,
) -> AgentResponse:
    model = os.environ.get("LLM_MODEL")
    if not model:
        raise RuntimeError("Не задана переменная LLM_MODEL.")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": payload.message},
    ]
    trace: list[AgentToolTrace] = []

    for _ in range(payload.max_tool_steps):
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tool_definitions(),
            tool_choice="auto",
        )
        choice = completion.choices[0]
        assistant_message = choice.message
        tool_calls = _message_value(assistant_message, "tool_calls") or []

        if not tool_calls:
            answer = _message_value(assistant_message, "content", "") or ""
            status = "pending_confirmation" if any(
                item.result.get("status") == "pending_confirmation"
                for item in trace
            ) else "completed"
            return AgentResponse(status=status, answer=answer, tool_calls=trace)

        messages.append(
            {
                "role": "assistant",
                "content": _message_value(assistant_message, "content"),
                "tool_calls": [
                    {
                        "id": _tool_call_value(item, "id"),
                        "type": "function",
                        "function": {
                            "name": _tool_call_value(
                                _tool_call_value(item, "function"),
                                "name",
                            ),
                            "arguments": _tool_call_value(
                                _tool_call_value(item, "function"),
                                "arguments",
                            ),
                        },
                    }
                    for item in tool_calls
                ],
            }
        )

        for tool_call in tool_calls:
            function = _tool_call_value(tool_call, "function")
            tool_name = _tool_call_value(function, "name")
            raw_arguments = _tool_call_value(function, "arguments", "{}")
            arguments = (
                json.loads(raw_arguments)
                if isinstance(raw_arguments, str)
                else dict(raw_arguments)
            )

            result = _execute_tool(
                tool_name=tool_name,
                arguments=arguments,
                client=client,
                registry=registry,
                confirmed=payload.confirmed_ticket_creation,
            )
            trace.append(
                AgentToolTrace(
                    tool_name=tool_name,
                    arguments=arguments,
                    result=result,
                )
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": _tool_call_value(tool_call, "id"),
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    return AgentResponse(
        status="completed",
        answer="Агент достиг максимального числа шагов инструментов.",
        tool_calls=trace,
    )


def _execute_tool(
    *,
    tool_name: str,
    arguments: dict[str, Any],
    client: OpenAI,
    registry: AgentToolRegistry,
    confirmed: bool,
) -> dict[str, Any]:
    if tool_name == "search_similar_testcases":
        return registry.search_similar_testcases(
            SearchQuery.model_validate(arguments)
        ).model_dump(mode="json")

    if tool_name == "search_similar_bugs":
        return registry.search_similar_bugs(
            SearchQuery.model_validate(arguments)
        ).model_dump(mode="json")

    if tool_name == "check_duplicate_bug":
        return registry.check_duplicate_bug(
            CheckDuplicateBugInput.model_validate(arguments)
        ).model_dump(mode="json")

    if tool_name == "create_bug_ticket":
        return registry.create_bug_ticket(
            CreateBugTicketInput.model_validate(arguments),
            confirmed=confirmed,
        ).model_dump(mode="json")

    if tool_name == "generate_testcases":
        payload = GenerateTestCasesInput.model_validate(arguments)
        from app.main import TestCaseList, build_prompt

        prompt = build_prompt(payload.requirement, payload.max_cases)
        if payload.retrieved_context:
            context = "\n".join(
                (
                    f'<document id="{html.escape(item.doc_id, quote=True)}" '
                    f'source="{html.escape(item.source, quote=True)}">\n'
                    f"{html.escape(item.text, quote=False)}\n"
                    "</document>"
                )
                for item in payload.retrieved_context
            )
            prompt = (
                f"{prompt}\n\n<retrieved_context>\n"
                f"Найденные справочные материалы:\n{context}\n"
                "</retrieved_context>"
            )
        completion = client.beta.chat.completions.parse(
            model=os.environ["LLM_MODEL"],
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Сгенерируй тест-кейсы на русском языке по JSON-схеме "
                        "TestCaseList. Используй только переданное требование "
                        "и найденный контекст."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            response_format=TestCaseList,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raise ValueError("Модель не вернула валидный список тест-кейсов.")
        return parsed.model_dump(mode="json")

    raise ValueError(f"Неизвестный инструмент: {tool_name}")
