from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from rank_bm25 import BM25Plus

from app.retriever import BM25Retriever, get_retriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACKER = PROJECT_ROOT / "evaluation" / "data" / "bug-ticket-tracker.json"


class SearchQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=8000)
    top_k: int = Field(default=5, ge=1, le=20)


class RetrievedItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str
    title: str
    text: str
    score: float
    source: str


class SearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[RetrievedItem]


class GenerateTestCasesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement: str = Field(min_length=1, max_length=8000)
    retrieved_context: list[RetrievedItem] = Field(default_factory=list)
    max_cases: int = Field(default=5, ge=1, le=15)


class CheckDuplicateBugInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = Field(min_length=1, max_length=8000)


class DuplicateTicket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    title: str
    similarity: float


class DuplicateBugOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    found: bool
    ticket: DuplicateTicket | None = None


class CreateBugTicketInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=300)
    description: str = Field(min_length=1, max_length=8000)
    severity: Literal["low", "medium", "high", "critical"]


class CreateBugTicketOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str | None = None
    status: Literal["created", "pending_confirmation"]
    title: str
    description: str
    severity: Literal["low", "medium", "high", "critical"]


class BugTicket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    title: str
    description: str
    severity: Literal["low", "medium", "high", "critical"]


class AgentToolRegistry:
    def __init__(
        self,
        retriever: BM25Retriever | None = None,
        tracker_path: Path = DEFAULT_TRACKER,
    ) -> None:
        self.retriever = retriever or get_retriever()
        self.tracker_path = tracker_path

    def search_similar_testcases(self, payload: SearchQuery) -> SearchResult:
        return self._search(payload, "test_case")

    def search_similar_bugs(self, payload: SearchQuery) -> SearchResult:
        return self._search(payload, "bug")

    def _search(self, payload: SearchQuery, source_type: str) -> SearchResult:
        matching_documents = [
            document
            for document in self.retriever.documents
            if document.source_type == source_type
        ]
        if not matching_documents:
            return SearchResult(items=[])

        filtered_retriever = BM25Retriever(matching_documents)
        documents = filtered_retriever.retrieve(payload.query, top_k=payload.top_k)
        return SearchResult(
            items=[
                RetrievedItem(
                    doc_id=document.doc_id,
                    title=document.title,
                    text=document.text,
                    score=document.score,
                    source=document.source_reference,
                )
                for document in documents
            ]
        )

    def check_duplicate_bug(self, payload: CheckDuplicateBugInput) -> DuplicateBugOutput:
        tickets = self._load_tickets()
        if not tickets:
            return DuplicateBugOutput(found=False)

        corpus = [f"{ticket.title}\n{ticket.description}" for ticket in tickets]
        tokenized = [BM25Retriever.tokenize(text) for text in corpus]
        bm25 = BM25Plus(tokenized)
        scores = bm25.get_scores(BM25Retriever.tokenize(payload.description))
        best_index = max(range(len(tickets)), key=lambda index: float(scores[index]))
        best_score = float(scores[best_index])
        if best_score <= 0:
            return DuplicateBugOutput(found=False)

        query_tokens = set(BM25Retriever.tokenize(payload.description))
        ticket_tokens = set(
            BM25Retriever.tokenize(
                f"{tickets[best_index].title}\n{tickets[best_index].description}"
            )
        )
        overlap = len(query_tokens & ticket_tokens)
        union = len(query_tokens | ticket_tokens)
        similarity = overlap / union if union else 0.0
        if similarity < 0.18:
            return DuplicateBugOutput(found=False)

        ticket = tickets[best_index]
        return DuplicateBugOutput(
            found=True,
            ticket=DuplicateTicket(
                ticket_id=ticket.ticket_id,
                title=ticket.title,
                similarity=round(similarity, 4),
            ),
        )

    def create_bug_ticket(
        self,
        payload: CreateBugTicketInput,
        *,
        confirmed: bool,
    ) -> CreateBugTicketOutput:
        if not confirmed:
            return CreateBugTicketOutput(
                status="pending_confirmation",
                title=payload.title,
                description=payload.description,
                severity=payload.severity,
            )

        tickets = self._load_tickets()
        existing_ids = [
            int(ticket.ticket_id.removeprefix("BUG-"))
            for ticket in tickets
            if ticket.ticket_id.removeprefix("BUG-").isdigit()
        ]
        next_number = max(existing_ids, default=0) + 1
        ticket = BugTicket(
            ticket_id=f"BUG-{next_number:03d}",
            title=payload.title,
            description=payload.description,
            severity=payload.severity,
        )
        tickets.append(ticket)
        self.tracker_path.parent.mkdir(parents=True, exist_ok=True)
        self.tracker_path.write_text(
            json.dumps(
                [item.model_dump(mode="json") for item in tickets],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return CreateBugTicketOutput(
            ticket_id=ticket.ticket_id,
            status="created",
            title=ticket.title,
            description=ticket.description,
            severity=ticket.severity,
        )

    def _load_tickets(self) -> list[BugTicket]:
        if not self.tracker_path.exists():
            return []
        try:
            raw = json.loads(self.tracker_path.read_text(encoding="utf-8"))
            from pydantic import TypeAdapter

            return TypeAdapter(list[BugTicket]).validate_python(raw)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError(f"Не удалось прочитать трекер багов: {exc}") from exc
