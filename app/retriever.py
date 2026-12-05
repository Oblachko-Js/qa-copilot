from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from rank_bm25 import BM25Plus


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = PROJECT_ROOT / "evaluation" / "data" / "test_requirements.json"
TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


class RetrievalDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source_type: str = Field(min_length=1)
    source_reference: str = Field(min_length=1)


class RetrievedDocument(RetrievalDocument):
    score: float


class BM25Retriever:
    def __init__(self, documents: list[RetrievalDocument]) -> None:
        if not documents:
            raise ValueError("Корпус для BM25 не должен быть пустым.")

        self.documents = documents
        tokenized_documents = [self.tokenize(document.text) for document in documents]
        self._bm25 = BM25Plus(tokenized_documents)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        normalized = text.casefold().replace("ё", "е")
        return TOKEN_PATTERN.findall(normalized)

    @classmethod
    def from_evaluation_dataset(
        cls,
        path: Path = DEFAULT_CORPUS,
    ) -> BM25Retriever:
        try:
            raw_data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Не удалось загрузить корпус {path}: {exc}") from exc

        if not isinstance(raw_data, list):
            raise ValueError("Корпус должен быть JSON-массивом требований.")

        documents: list[RetrievalDocument] = []
        try:
            for requirement in raw_data:
                requirement_id = requirement["id"]
                requirement_text = requirement["requirement"]
                scenarios = requirement["reference_scenarios"]
                for scenario in scenarios:
                    scenario_id = scenario["id"]
                    description = scenario["description"]
                    documents.append(
                        RetrievalDocument(
                            doc_id=f"CASE-{requirement_id}-{scenario_id}",
                            title=f"{requirement_id}: {scenario_id}",
                            text=f"{requirement_text}\n{description}",
                            source_type="reference_test_scenario",
                            source_reference=(
                                "evaluation/data/test_requirements.json"
                                f"#{requirement_id}-{scenario_id}"
                            ),
                        )
                    )
        except (KeyError, TypeError, ValidationError) as exc:
            raise ValueError(f"Некорректная запись в корпусе {path}: {exc}") from exc

        return cls(documents)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedDocument]:
        if top_k < 1:
            raise ValueError("Параметр top_k должен быть не меньше 1.")

        query_tokens = self.tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            enumerate(scores),
            key=lambda item: (-float(item[1]), item[0]),
        )

        results: list[RetrievedDocument] = []
        for index, raw_score in ranked:
            score = float(raw_score)
            if score <= 0:
                break
            document = self.documents[index]
            results.append(
                RetrievedDocument(
                    **document.model_dump(),
                    score=score,
                )
            )
            if len(results) == top_k:
                break

        return results


@lru_cache(maxsize=1)
def get_retriever() -> BM25Retriever:
    return BM25Retriever.from_evaluation_dataset()
