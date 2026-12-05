from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from app.retriever import DEFAULT_CORPUS, RetrievalDocument
from scripts.run_evaluation import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_DATASET = PROJECT_ROOT / "evaluation" / "data" / "test_requirements.json"
SUPPLEMENTAL_DATASET = (
    PROJECT_ROOT / "evaluation" / "data" / "rag-supplemental-documents.json"
)


def build_corpus() -> list[RetrievalDocument]:
    documents: list[RetrievalDocument] = []
    for example in load_dataset(BASE_DATASET):
        for scenario in example.reference_scenarios:
            documents.append(
                RetrievalDocument(
                    doc_id=f"CASE-{example.id}-{scenario.id}",
                    title=f"{example.id}: {scenario.description}",
                    text=f"{example.requirement}\n{scenario.description}",
                    source_type="test_case",
                    source_reference=(
                        "evaluation/data/test_requirements.json"
                        f"#{example.id}-{scenario.id}"
                    ),
                )
            )

    try:
        supplemental = TypeAdapter(
            list[RetrievalDocument]
        ).validate_json(SUPPLEMENTAL_DATASET.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise RuntimeError(
            f"Не удалось загрузить дополнительные документы: {exc}"
        ) from exc

    documents.extend(supplemental)
    document_ids = [document.doc_id for document in documents]
    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Обнаружены повторяющиеся идентификаторы документов.")
    return documents


def main() -> None:
    documents = build_corpus()
    DEFAULT_CORPUS.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_CORPUS.write_text(
        json.dumps(
            [document.model_dump(mode="json") for document in documents],
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    counts = Counter(document.source_type for document in documents)
    print(f"Корпус сохранён: {DEFAULT_CORPUS}")
    print(f"Всего документов: {len(documents)}")
    for source_type, count in sorted(counts.items()):
        print(f"- {source_type}: {count}")


if __name__ == "__main__":
    main()
