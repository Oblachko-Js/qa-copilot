import json
import tempfile
import unittest
from pathlib import Path

from app.agent_tools import (
    AgentToolRegistry,
    CheckDuplicateBugInput,
    CreateBugTicketInput,
    SearchQuery,
)
from app.retriever import BM25Retriever, RetrievalDocument


class AgentToolTests(unittest.TestCase):
    def setUp(self) -> None:
        documents = [
            RetrievalDocument(
                doc_id="CASE-1",
                title="Сброс пароля",
                text="Проверить сброс пароля по email.",
                source_type="test_case",
                source_reference="synthetic#case",
            ),
            RetrievalDocument(
                doc_id="BUG-1",
                title="Повторная ссылка",
                text="Одноразовая ссылка сброса пароля используется повторно.",
                source_type="bug",
                source_reference="synthetic#bug",
            ),
        ]
        self.registry = AgentToolRegistry(
            retriever=BM25Retriever(documents),
            tracker_path=Path(tempfile.mkstemp(suffix=".json")[1]),
        )
        self.registry.tracker_path.write_text(
            json.dumps(
                [
                    {
                        "ticket_id": "BUG-001",
                        "title": "Повторная ссылка сброса пароля",
                        "description": "Одноразовая ссылка сброса пароля используется повторно.",
                        "severity": "high",
                    }
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def test_search_tools_are_filtered_by_source_type(self) -> None:
        testcase_result = self.registry.search_similar_testcases(
            SearchQuery(query="сброс пароля", top_k=5)
        )
        bug_result = self.registry.search_similar_bugs(
            SearchQuery(query="повторная ссылка", top_k=5)
        )

        self.assertTrue(testcase_result.items)
        self.assertTrue(bug_result.items)
        self.assertTrue(
            all(item.doc_id.startswith("CASE-") for item in testcase_result.items)
        )
        self.assertTrue(
            all(item.doc_id.startswith("BUG-") for item in bug_result.items)
        )

    def test_duplicate_bug_is_detected_in_local_tracker(self) -> None:
        result = self.registry.check_duplicate_bug(
            CheckDuplicateBugInput(
                description="Одноразовая ссылка сброса пароля используется повторно."
            )
        )

        self.assertTrue(result.found)
        self.assertEqual(result.ticket.ticket_id, "BUG-001")

    def test_ticket_creation_requires_confirmation_then_creates_once(self) -> None:
        payload = CreateBugTicketInput(
            title="Новый баг загрузки",
            description="PDF отклоняется при размере ровно 10 МБ.",
            severity="medium",
        )

        proposed = self.registry.create_bug_ticket(payload, confirmed=False)
        self.assertEqual(proposed.status, "pending_confirmation")
        self.assertIsNone(proposed.ticket_id)

        created = self.registry.create_bug_ticket(payload, confirmed=True)
        self.assertEqual(created.status, "created")
        self.assertEqual(created.ticket_id, "BUG-002")


if __name__ == "__main__":
    unittest.main()
