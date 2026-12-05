from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from rank_bm25 import BM25Plus


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS = PROJECT_ROOT / "evaluation" / "data" / "rag-corpus.json"
TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


class RetrievalDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source_type: Literal["test_case", "bug", "documentation"]
    source_reference: str = Field(min_length=1)


class RetrievedDocument(RetrievalDocument):
    score: float


class BM25Retriever:
    def __init__(self, documents: list[RetrievalDocument]) -> None:
        if not documents:
            raise ValueError("Корпус для BM25 не должен быть пустым.")

        self.documents = documents
        tokenized_documents = [
            self.tokenize(f"{document.title}\n{document.text}")
            for document in documents
        ]
        self._bm25 = BM25Plus(tokenized_documents)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        normalized = text.casefold().replace("ё", "е")
        return TOKEN_PATTERN.findall(normalized)

    @classmethod
    def from_json_file(
        cls,
        path: Path = DEFAULT_CORPUS,
    ) -> BM25Retriever:
        try:
            raw_data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Не удалось загрузить корпус {path}: {exc}") from exc

        try:
            documents = TypeAdapter(list[RetrievalDocument]).validate_python(raw_data)
        except ValidationError as exc:
            raise ValueError(f"Некорректная запись в корпусе {path}: {exc}") from exc

        document_ids = [document.doc_id for document in documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError(f"В корпусе {path} обнаружены повторяющиеся doc_id.")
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
    return BM25Retriever.from_json_file()
