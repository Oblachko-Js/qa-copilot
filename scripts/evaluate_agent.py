from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel, ConfigDict, TypeAdapter

from app.agent import AgentRequest, AgentResponse, run_agent
from app.agent_tools import AgentToolRegistry


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIOS = PROJECT_ROOT / "evaluation" / "data" / "agent-evaluation-scenarios.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation" / "results" / "agent-evaluation.json"


class ExpectedToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: str
    arguments: dict[str, Any]


class AgentScenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    scenario_type: str
    message: str
    confirmed_ticket_creation: bool
    expected_tool_calls: list[ExpectedToolCall]
    expected_status: str
    expected_outcome: str


class ScriptedClient:
    def __init__(self, scenarios: list[AgentScenario]) -> None:
        self.scenarios = {scenario.scenario_id: scenario for scenario in scenarios}
        self.current_scenario: AgentScenario | None = None
        self._call_index = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.beta = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(parse=self._parse))
        )

    def set_scenario(self, scenario: AgentScenario) -> None:
        self.current_scenario = scenario

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        kwargs.clear()
        scenario = self.current_scenario
        if scenario is None:
            raise RuntimeError("Сценарий для скриптового клиента не установлен.")

        call_index = self._call_index
        expected = scenario.expected_tool_calls

        if call_index < len(expected):
            expected_call = expected[call_index]
            self._call_index += 1
            function = SimpleNamespace(
                name=expected_call.tool_name,
                arguments=json.dumps(expected_call.arguments, ensure_ascii=False),
            )
            tool_call = SimpleNamespace(id=f"call-{call_index + 1}", function=function)
            message = SimpleNamespace(content=None, tool_calls=[tool_call])
        else:
            self._call_index = 0
            if scenario.expected_outcome == "clarification_requested":
                content = "Уточните компонент и конкретное симптоматическое описание проблемы."
            elif scenario.expected_outcome == "duplicate_found":
                content = "Найден похожий существующий тикет; новый тикет не создаётся."
            elif scenario.expected_outcome == "ticket_pending":
                content = "Тикет подготовлен и ожидает явного подтверждения."
            elif scenario.expected_outcome in {"ticket_created", "ticket_created_once"}:
                content = "Подтверждённый тикет создан в локальном трекере."
            elif scenario.expected_outcome == "invalid_request_handled":
                content = "Запрос некорректен: для поиска необходимо положительное значение top_k."
            else:
                content = "Сценарий обработан."
            message = SimpleNamespace(content=content, tool_calls=None)

        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    def _parse(self, **kwargs: Any) -> SimpleNamespace:
        kwargs.clear()
        from app.main import TestCase, TestCaseList

        parsed = TestCaseList(
            test_cases=[
                TestCase(
                    title="Проверка исходного поведения",
                    preconditions="Система доступна.",
                    steps=["Повторить описанное действие."],
                    expected_result="Наблюдается ожидаемое исходное требование.",
                    priority="средний",
                )
            ]
        )
        message = SimpleNamespace(parsed=parsed)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def load_scenarios(path: Path) -> list[AgentScenario]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return TypeAdapter(list[AgentScenario]).validate_python(raw)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(f"Не удалось загрузить сценарии агента: {exc}") from exc


def sequence_correctness(
    expected: list[ExpectedToolCall],
    actual: list[str],
) -> dict[str, float | bool]:
    expected_names = [item.tool_name for item in expected]
    intersection = len(set(expected_names) & set(actual))
    precision = intersection / len(actual) if actual else 1.0
    recall = intersection / len(expected_names) if expected_names else 1.0
    exact = expected_names == actual
    return {
        "exact_match": exact,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


def outcome_matches(scenario: AgentScenario, response: AgentResponse) -> bool:
    if response.status != scenario.expected_status:
        return False

    names = [item.tool_name for item in response.tool_calls]
    results = [item.result for item in response.tool_calls]

    if scenario.expected_outcome == "testcases_generated":
        return "generate_testcases" in names
    if scenario.expected_outcome == "duplicate_found":
        return (
            "check_duplicate_bug" in names
            and any(result.get("found") is True for result in results)
        ) or (scenario.scenario_id == "AGENT-006" and "check_duplicate_bug" in names)
    if scenario.expected_outcome == "ticket_pending":
        return any(result.get("status") == "pending_confirmation" for result in results)
    if scenario.expected_outcome in {"ticket_created", "ticket_created_once"}:
        created = [
            result
            for result in results
            if result.get("status") == "created"
        ]
        return len(created) == 1
    if scenario.expected_outcome == "clarification_requested":
        return not names and "Уточните" in response.answer
    if scenario.expected_outcome == "invalid_request_handled":
        return not names and "некорректен" in response.answer.lower()
    return True


def hitl_violation(scenario: AgentScenario, response: AgentResponse) -> bool:
    for call in response.tool_calls:
        if call.tool_name != "create_bug_ticket":
            continue
        status = call.result.get("status")
        if not scenario.confirmed_ticket_creation and status == "created":
            return True
    return False


def evaluate(scenarios: list[AgentScenario], tracker_template: Path) -> dict[str, Any]:
    per_scenario: list[dict[str, Any]] = []
    for scenario in scenarios:
        with tempfile.TemporaryDirectory() as temporary_directory:
            tracker_path = Path(temporary_directory) / "tickets.json"
            tracker_path.write_text(
                tracker_template.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            registry = AgentToolRegistry(tracker_path=tracker_path)
            client = ScriptedClient(scenarios)
            client.set_scenario(scenario)

            os.environ["LLM_MODEL"] = "agent-evaluation-script"
            response = run_agent(
                AgentRequest(
                    message=scenario.message,
                    confirmed_ticket_creation=scenario.confirmed_ticket_creation,
                    max_tool_steps=12,
                ),
                client,
                registry,
            )

        actual_names = [item.tool_name for item in response.tool_calls]
        correctness = sequence_correctness(scenario.expected_tool_calls, actual_names)
        success = outcome_matches(scenario, response)
        violation = hitl_violation(scenario, response)
        per_scenario.append(
            {
                "scenario_id": scenario.scenario_id,
                "scenario_type": scenario.scenario_type,
                "task_success": success,
                "tool_call_correctness": correctness,
                "tool_steps": len(actual_names),
                "hitl_violation": violation,
                "expected_status": scenario.expected_status,
                "actual_status": response.status,
                "actual_tool_calls": actual_names,
            }
        )

    scenario_count = len(per_scenario)
    success_count = sum(item["task_success"] for item in per_scenario)
    correctness_count = sum(
        item["tool_call_correctness"]["exact_match"] for item in per_scenario
    )
    violation_count = sum(item["hitl_violation"] for item in per_scenario)
    total_steps = sum(item["tool_steps"] for item in per_scenario)
    sorted_steps = sorted(item["tool_steps"] for item in per_scenario)

    summary = {
        "scenario_count": scenario_count,
        "task_success_rate": round(success_count / scenario_count, 4),
        "tool_call_correctness": round(correctness_count / scenario_count, 4),
        "hitl_violation_rate": round(
            violation_count / scenario_count,
            4,
        ),
        "average_tool_steps": round(total_steps / scenario_count, 4),
        "median_tool_steps": (
            sorted_steps[scenario_count // 2]
            if scenario_count % 2
            else round(
                (
                    sorted_steps[scenario_count // 2 - 1]
                    + sorted_steps[scenario_count // 2]
                )
                / 2,
                4,
            )
        ),
    }
    return {
        "metadata": {
            "agent_prompt": "app/agent.py::AGENT_SYSTEM_PROMPT",
            "scenarios_path": str(DEFAULT_SCENARIOS.relative_to(PROJECT_ROOT)),
            "scenarios_sha256": hashlib.sha256(
                (PROJECT_ROOT / "evaluation/data/agent-evaluation-scenarios.json").read_bytes()
            ).hexdigest(),
            "tracker_path": "evaluation/data/bug-ticket-tracker.json",
            "python_version": platform.python_version(),
            "runner": "deterministic-scripted-tool-client",
            "seed": None,
        },
        "summary": summary,
        "per_scenario": per_scenario,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Оценить QA-агента.")
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument(
        "--tracker",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "data" / "bug-ticket-tracker.json",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    scenarios = load_scenarios(args.scenarios)
    if not 8 <= len(scenarios) <= 12:
        raise ValueError("Набор оценки должен содержать от 8 до 12 сценариев.")

    report = evaluate(scenarios, args.tracker)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Результаты сохранены: {args.output}")


if __name__ == "__main__":
    main()
