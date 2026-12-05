import unittest

from app.retriever import BM25Retriever, RetrievalDocument
from scripts.evaluate_retriever import DEFAULT_QUERIES
from scripts.evaluate_retriever import (
    EvaluationQuery,
    compute_query_metrics,
    evaluate,
    load_queries,
    validate_queries,
)


class RetrieverEvaluationTests(unittest.TestCase):
    def test_evaluation_dataset_has_18_valid_source_specific_queries(self) -> None:
        retriever = BM25Retriever.from_json_file()
        queries = load_queries(
            DEFAULT_QUERIES,
            {document.doc_id: document for document in retriever.documents},
        )

        self.assertEqual(len(queries), 18)
        self.assertEqual(
            {query.scenario_type for query in queries},
            {"similar_test_cases", "bug_history", "documentation_lookup"},
        )

    def test_metrics_use_k_as_precision_denominator_and_relevant_count_for_recall(
        self,
    ) -> None:
        metrics = compute_query_metrics(
            retrieved_ids=["DOC-A", "DOC-B"],
            relevant_ids={"DOC-B", "DOC-C"},
            k=5,
        )

        self.assertEqual(metrics.precision_at_k, 0.2)
        self.assertEqual(metrics.recall_at_k, 0.5)
        self.assertEqual(metrics.reciprocal_rank_at_k, 0.5)

    def test_mrr_is_zero_when_no_relevant_document_is_retrieved(self) -> None:
        metrics = compute_query_metrics(
            retrieved_ids=["DOC-A"],
            relevant_ids={"DOC-B"},
            k=5,
        )

        self.assertEqual(metrics.precision_at_k, 0)
        self.assertEqual(metrics.recall_at_k, 0)
        self.assertEqual(metrics.reciprocal_rank_at_k, 0)

    def test_dataset_rejects_references_to_missing_document_ids(self) -> None:
        query = EvaluationQuery(
            query_id="RET-X",
            scenario_type="bug_history",
            query="Find missing document.",
            relevant_document_ids=["UNKNOWN"],
        )
        with self.assertRaisesRegex(ValueError, "отсутствующие документы"):
            validate_queries([query], {})

    def test_dataset_rejects_relevance_labels_from_wrong_source_type(self) -> None:
        query = EvaluationQuery(
            query_id="RET-X",
            scenario_type="bug_history",
            query="Find a synthetic bug report.",
            relevant_document_ids=["CASE-A"],
        )
        document = RetrievalDocument(
            doc_id="CASE-A",
            title="A test case",
            text="A synthetic case.",
            source_type="test_case",
            source_reference="synthetic#case",
        )
        with self.assertRaisesRegex(ValueError, "не того источника"):
            validate_queries([query], {"CASE-A": document})

    def test_evaluation_aggregates_metrics_per_scenario_type(self) -> None:
        retriever = BM25Retriever.from_json_file()
        queries = [
            EvaluationQuery(
                query_id="RET-001",
                scenario_type="bug_history",
                query="повторное списание с одинаковым ключом идемпотентности",
                relevant_document_ids=["BUG-006"],
            )
        ]

        result = evaluate(retriever, queries, k=5)

        self.assertEqual(
            result["summary"]["by_scenario_type"]["bug_history"]["query_count"],
            1,
        )
        self.assertEqual(
            result["per_query"][0]["retrieved"][0]["doc_id"],
            "BUG-006",
        )

if __name__ == "__main__":
    unittest.main()
