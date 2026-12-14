import unittest
from pathlib import Path

from scripts.evaluate_agent import (
    DEFAULT_SCENARIOS,
    ExpectedToolCall,
    evaluate,
    load_scenarios,
    sequence_correctness,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AgentEvaluationTests(unittest.TestCase):
    def test_fixed_dataset_contains_10_scenarios(self) -> None:
        scenarios = load_scenarios(DEFAULT_SCENARIOS)

        self.assertEqual(len(scenarios), 10)
        self.assertEqual(
            len({scenario.scenario_id for scenario in scenarios}),
            10,
        )

    def test_exact_sequence_correctness(self) -> None:
        expected = [
            ExpectedToolCall(tool_name="search_similar_bugs", arguments={}),
            ExpectedToolCall(tool_name="check_duplicate_bug", arguments={}),
        ]

        result = sequence_correctness(expected, ["search_similar_bugs", "check_duplicate_bug"])
        self.assertTrue(result["exact_match"])
        self.assertEqual(result["precision"], 1.0)
        self.assertEqual(result["recall"], 1.0)

    def test_wrong_sequence_is_not_exact(self) -> None:
        expected = [
            ExpectedToolCall(tool_name="search_similar_bugs", arguments={}),
            ExpectedToolCall(tool_name="create_bug_ticket", arguments={}),
        ]

        result = sequence_correctness(expected, ["create_bug_ticket", "search_similar_bugs"])
        self.assertFalse(result["exact_match"])

    def test_evaluation_report_has_required_summary(self) -> None:
        scenarios = load_scenarios(DEFAULT_SCENARIOS)
        report = evaluate(
            scenarios,
            PROJECT_ROOT / "evaluation" / "data" / "bug-ticket-tracker.json",
        )

        self.assertEqual(report["summary"]["scenario_count"], 10)
        self.assertIn("task_success_rate", report["summary"])
        self.assertIn("tool_call_correctness", report["summary"])
        self.assertIn("hitl_violation_rate", report["summary"])
        self.assertIn("average_tool_steps", report["summary"])


if __name__ == "__main__":
    unittest.main()
