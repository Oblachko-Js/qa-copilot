from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from app.retriever import DEFAULT_CORPUS, BM25Retriever, RetrievalDocument


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUERIES = PROJECT_ROOT / "evaluation" / "data" / "rag-evaluation-queries.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation" / "results" / "rag-bm25-evaluation.json"
EXPECTED_SOURCE_TYPES = {
    "similar_test_cases": "test_case",
    "bug_history": "bug",
    "documentation_lookup": "documentation",
}


class EvaluationQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: str = Field(min_length=1)
    scenario_type: Literal[
        "similar_test_cases",
        "bug_history",
        "documentation_lookup",
    ]
    query: str = Field(min_length=10)
    relevant_document_ids: list[str] = Field(min_length=1)


class QueryMetrics(BaseModel):
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank_at_k: float


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_queries(
    path: Path,
    documents_by_id: dict[str, RetrievalDocument],
) -> list[EvaluationQuery]:
    try:
        raw_data = path.read_text(encoding="utf-8")
        queries = TypeAdapter(list[EvaluationQuery]).validate_json(raw_data)
    except (OSError, ValidationError) as exc:
        raise RuntimeError(f"Не удалось загрузить запросы оценки {path}: {exc}") from exc

    return validate_queries(queries, documents_by_id)


def validate_queries(
    queries: list[EvaluationQuery],
    documents_by_id: dict[str, RetrievalDocument],
) -> list[EvaluationQuery]:
    query_ids = [query.query_id for query in queries]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("В наборе оценки обнаружены повторяющиеся query_id.")

    for query in queries:
        relevant_ids = query.relevant_document_ids
        if len(relevant_ids) != len(set(relevant_ids)):
            raise ValueError(
                f"В запросе {query.query_id} есть повторяющиеся ID документов."
            )
        unknown_ids = set(relevant_ids) - documents_by_id.keys()
        if unknown_ids:
            raise ValueError(
                f"Запрос {query.query_id} ссылается на отсутствующие документы: "
                f"{sorted(unknown_ids)}"
            )
        expected_source_type = EXPECTED_SOURCE_TYPES[query.scenario_type]
        wrong_source_ids = [
            document_id
            for document_id in relevant_ids
            if documents_by_id[document_id].source_type != expected_source_type
        ]
        if wrong_source_ids:
            raise ValueError(
                f"Запрос {query.query_id} размечен документами не того источника "
                f"{expected_source_type}: {wrong_source_ids}"
            )
    if not 15 <= len(queries) <= 20:
        raise ValueError("Для оценки требуется от 15 до 20 запросов.")
    return queries


def compute_query_metrics(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> QueryMetrics:
    if k < 1:
        raise ValueError("Параметр k должен быть не меньше 1.")
    top_k = retrieved_ids[:k]
    relevant_ranks = [
        rank
        for rank, document_id in enumerate(top_k, start=1)
        if document_id in relevant_ids
    ]
    hits = len(relevant_ranks)
    reciprocal_rank = 1 / relevant_ranks[0] if relevant_ranks else 0.0
    return QueryMetrics(
        precision_at_k=hits / k,
        recall_at_k=hits / len(relevant_ids),
        reciprocal_rank_at_k=reciprocal_rank,
    )


def aggregate_metrics(rows: list[dict[str, object]]) -> dict[str, float]:
    if not rows:
        raise ValueError("Невозможно усреднить пустой список метрик.")
    return {
        metric: round(
            sum(float(row[metric]) for row in rows) / len(rows),
            4,
        )
        for metric in (
            "precision_at_k",
            "recall_at_k",
            "reciprocal_rank_at_k",
        )
    }


def evaluate(
    retriever: BM25Retriever,
    queries: list[EvaluationQuery],
    k: int,
) -> dict[str, object]:
    if len(retriever.documents) < k:
        raise ValueError(
            f"Для оценки при k={k} нужно не меньше {k} документов в корпусе."
        )

    rows: list[dict[str, object]] = []
    grouped_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    for query in queries:
        results = retriever.retrieve(query.query, top_k=k)
        metrics = compute_query_metrics(
            [result.doc_id for result in results],
            set(query.relevant_document_ids),
            k,
        ).model_dump()
        row: dict[str, object] = {
            "query_id": query.query_id,
            "scenario_type": query.scenario_type,
            "query": query.query,
            "relevant_document_ids": query.relevant_document_ids,
            "retrieved": [
                {
                    "rank": rank,
                    "doc_id": result.doc_id,
                    "source_type": result.source_type,
                    "score": round(result.score, 6),
                }
                for rank, result in enumerate(results, start=1)
            ],
            **metrics,
        }
        rows.append(row)
        grouped_rows[query.scenario_type].append(metrics)

    return {
        "summary": {
            "macro_average": aggregate_metrics(rows),
            "by_scenario_type": {
                scenario_type: {
                    "query_count": len(group_rows),
                    **aggregate_metrics(group_rows),
                }
                for scenario_type, group_rows in sorted(grouped_rows.items())
            },
        },
        "per_query": rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Оценка BM25-ретривера по Precision@k, Recall@k и MRR@k."
    )
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--k", type=int, default=5)
    return parser.parse_args()


def display_path(path: Path) -> str:
    resolved_path = path.resolve()
    try:
        return resolved_path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved_path)


def main() -> None:
    args = parse_args()
    if args.k < 1:
        raise ValueError("Параметр k должен быть не меньше 1.")

    retriever = BM25Retriever.from_json_file(args.corpus)
    queries = load_queries(
        args.queries,
        {document.doc_id: document for document in retriever.documents},
    )
    results = evaluate(retriever, queries, args.k)
    corpus_counts = Counter(
        document.source_type for document in retriever.documents
    )
    report = {
        "metadata": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "algorithm": "BM25Plus",
            "k": args.k,
            "seed": None,
            "seed_note": "Случайность в BM25Plus не используется.",
            "python_version": platform.python_version(),
            "rank_bm25_version": version("rank-bm25"),
            "tokenizer": "Unicode word tokens; casefold; ё -> е; no stemming",
            "corpus_path": display_path(args.corpus),
            "corpus_sha256": sha256_file(args.corpus),
            "corpus_document_count": len(retriever.documents),
            "corpus_source_counts": dict(sorted(corpus_counts.items())),
            "queries_path": display_path(args.queries),
            "queries_sha256": sha256_file(args.queries),
            "query_count": len(queries),
            "implementation_sha256": {
                "app/retriever.py": sha256_file(
                    PROJECT_ROOT / "app" / "retriever.py"
                ),
                "scripts/build_rag_corpus.py": sha256_file(
                    PROJECT_ROOT / "scripts" / "build_rag_corpus.py"
                ),
                "scripts/evaluate_retriever.py": sha256_file(Path(__file__)),
            },
        },
        **results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"\nРезультаты сохранены: {args.output}")


if __name__ == "__main__":
    main()
