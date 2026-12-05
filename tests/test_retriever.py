import unittest

from app.retriever import BM25Retriever, RetrievalDocument


class BM25RetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.retriever = BM25Retriever(
            [
                RetrievalDocument(
                    doc_id="CASE-PASSWORD",
                    title="Сброс пароля",
                    text="сброс пароля по одноразовой ссылке из письма",
                    source_type="reference_test_scenario",
                    source_reference="synthetic#password",
                ),
                RetrievalDocument(
                    doc_id="CASE-UPLOAD",
                    title="Загрузка файла",
                    text="загрузка файла PDF с ограничением размера",
                    source_type="reference_test_scenario",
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

    def test_evaluation_dataset_builds_53_reference_documents(self) -> None:
        retriever = BM25Retriever.from_evaluation_dataset()

        self.assertEqual(len(retriever.documents), 53)
        self.assertTrue(
            all(
                document.source_type == "reference_test_scenario"
                for document in retriever.documents
            )
        )


if __name__ == "__main__":
    unittest.main()
