import os
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from app.agent import AgentRequest, run_agent
from app.agent_tools import AgentToolRegistry
from app.retriever import BM25Retriever, RetrievalDocument


class AgentCycleTests(unittest.TestCase):
    def setUp(self) -> None:
        retriever = BM25Retriever(
            [
                RetrievalDocument(
                    doc_id="CASE-1",
                    title="Сброс пароля",
                    text="Ссылка сброса действительна 15 минут.",
                    source_type="test_case",
                    source_reference="synthetic#case",
                ),
                RetrievalDocument(
                    doc_id="BUG-1",
                    title="Повторная ссылка",
                    text="Одноразовая ссылка на сброс используется повторно.",
                    source_type="bug",
                    source_reference="synthetic#bug",
                ),
            ]
        )
        tracker_path = Path(tempfile.mkstemp(suffix=".json")[1])
        tracker_path.write_text(json.dumps([]), encoding="utf-8")
        self.registry = AgentToolRegistry(
            retriever=retriever,
            tracker_path=tracker_path,
        )
        os.environ["LLM_MODEL"] = "test-model"

    def _client_with_tool_then_answer(self, tool_name: str, arguments: dict) -> Mock:
        client = Mock()
        function = SimpleNamespace(name=tool_name, arguments=__import__("json").dumps(arguments))
        tool_call = SimpleNamespace(id="call-1", function=function)
        first = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=None,
                        tool_calls=[tool_call],
                    )
                )
            ]
        )
        second = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Задача выполнена.",
                        tool_calls=None,
                    )
                )
            ]
        )
        client.chat.completions.create.side_effect = [first, second]
        return client

    def test_search_scenario_records_correct_tool_call(self) -> None:
        client = self._client_with_tool_then_answer(
            "search_similar_testcases",
            {"query": "сброс пароля", "top_k": 5},
        )

        response = run_agent(
            AgentRequest(message="Найди похожие тест-кейсы для сброса пароля."),
            client,
            self.registry,
        )

        self.assertEqual(response.status, "completed")
        self.assertEqual(response.tool_calls[0].tool_name, "search_similar_testcases")

    def test_create_ticket_without_confirmation_stays_pending(self) -> None:
        client = self._client_with_tool_then_answer(
            "create_bug_ticket",
            {
                "title": "PDF отклонён при лимите",
                "description": "PDF размером 10 МБ отклоняется.",
                "severity": "medium",
            },
        )

        response = run_agent(
            AgentRequest(message="Предложи тикет для этого бага."),
            client,
            self.registry,
        )

        self.assertEqual(response.status, "pending_confirmation")
        self.assertEqual(
            response.tool_calls[0].result["status"],
            "pending_confirmation",
        )

    def test_create_ticket_with_confirmation_creates_ticket(self) -> None:
        client = self._client_with_tool_then_answer(
            "create_bug_ticket",
            {
                "title": "PDF отклонён при лимите",
                "description": "PDF размером 10 МБ отклоняется.",
                "severity": "medium",
            },
        )

        response = run_agent(
            AgentRequest(
                message="Да, создай предложенный тикет.",
                confirmed_ticket_creation=True,
            ),
            client,
            self.registry,
        )

        self.assertEqual(response.status, "completed")
        self.assertEqual(response.tool_calls[0].result["status"], "created")


if __name__ == "__main__":
    unittest.main()
