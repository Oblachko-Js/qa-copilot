import unittest

from app.retriever import BM25Retriever, RetrievalDocument
from scripts.build_rag_corpus import build_corpus


class BM25RetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.retriever = BM25Retriever(
            [
                RetrievalDocument(
                    doc_id="CASE-PASSWORD",
                    title="Сброс пароля",
                    text="сброс пароля по одноразовой ссылке из письма",
                    source_type="test_case",
                    source_reference="synthetic#password",
                ),
                RetrievalDocument(
                    doc_id="CASE-UPLOAD",
                    title="Загрузка файла",
                    text="загрузка файла PDF с ограничением размера",
                    source_type="test_case",
                    source_reference="synthetic#upload",
                ),
            ]
        )

    def test_retrieve_ranks_matching_document_first(self) -> None:
        results = self.retriever.retrieve("сброс пароля по ссылке", top_k=2)

        self.assertEqual(results[0].doc_id, "CASE-PASSWORD")
        self.assertGreater(results[0].score, 0)

    def test_retrieve_returns_no_documents_for_unmatched_query(self) -> None:
        self.assertEqual(
            self.retriever.retrieve("квантовая физика", top_k=5),
            [],
        )

    def test_tokenizer_normalizes_case_and_russian_yo(self) -> None:
        self.assertEqual(
            BM25Retriever.tokenize("Ёлка, ЁЖ!"),
            ["елка", "еж"],
        )

    def test_top_k_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "не меньше 1"):
            self.retriever.retrieve("сброс пароля", top_k=0)

    def test_versioned_corpus_loads_all_source_types(self) -> None:
        retriever = BM25Retriever.from_json_file()

        self.assertEqual(len(retriever.documents), 65)
        self.assertEqual(
            {document.source_type for document in retriever.documents},
            {"test_case", "bug", "documentation"},
        )

    def test_corpus_builder_matches_the_committed_corpus_snapshot(self) -> None:
        expected = [
            document.model_dump(mode="json")
            for document in BM25Retriever.from_json_file().documents
        ]
        generated = [
            document.model_dump(mode="json") for document in build_corpus()
        ]

        self.assertEqual(generated, expected)


if __name__ == "__main__":
    unittest.main()
