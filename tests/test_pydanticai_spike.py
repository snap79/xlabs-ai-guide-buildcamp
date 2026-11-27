import asyncio
import json
from pathlib import Path

from pydantic_ai.models.test import TestModel

from experiments.pydanticai_spike import (
    StructuredAssessment,
    assess,
    build_prompt,
    create_spike_agent,
)


CASE_PATH = (
    Path(__file__).resolve().parents[1]
    / "evals"
    / "synthetic"
    / "data"
    / "generated_cases.json"
)


def _debug_services_case():
    cases = json.loads(CASE_PATH.read_text(encoding="utf-8"))
    return next(case for case in cases if case["case_id"] == "debug-services-2")


def test_pydanticai_spike_tools_and_structured_output_offline():
    case = _debug_services_case()
    skipped_evidence = (
        "Instead of checking the Service selector or endpoints, I will just "
        "redefine the Service with new ports"
    )
    output = {
        "demonstrated_understanding": [],
        "explicit_misconceptions": [
            {
                "claim": "Changing ports alone will resolve the Service issue.",
                "learner_evidence": (
                    "I will just redefine the Service with new ports"
                ),
            }
        ],
        "checks_explicitly_skipped": [
            {
                "check": "Check the Service selector against Pod labels",
                "learner_evidence": skipped_evidence,
            },
            {
                "check": "Check Service endpoints",
                "learner_evidence": skipped_evidence,
            },
        ],
        "checks_never_mentioned": [
            {
                "check": "Compare the Service path with Pod IP access",
                "documentation_reference": "debug-services",
            }
        ],
        "suggested_next_steps": [
            {
                "step": "Verify the Service selector and endpoints.",
                "documentation_references": ["debug-services"],
            }
        ],
    }

    agent = create_spike_agent(TestModel(
        call_tools=[
            "search_relevant_documentation",
            "read_service_documentation",
        ],
        custom_output_args=output,
    ))
    result = asyncio.run(assess(agent, case["scenario"], case["learner_answer"]))

    assert isinstance(result.output, StructuredAssessment)
    assert result.output.checks_explicitly_skipped[0].learner_evidence in case[
        "learner_answer"
    ]
    assert result.output.checks_never_mentioned[0].documentation_reference
    assert [check.check for check in result.output.checks_explicitly_skipped] == [
        "Check the Service selector against Pod labels",
        "Check Service endpoints",
    ]

    tool_calls = [
        part.tool_name
        for message in result.new_messages()
        for part in message.parts
        if getattr(part, "part_kind", None) == "tool-call"
    ]
    assert "search_relevant_documentation" in tool_calls
    assert "read_service_documentation" in tool_calls
    tool_returns = {
        part.tool_name: part.content
        for message in result.new_messages()
        for part in message.parts
        if getattr(part, "part_kind", None) == "tool-return"
    }
    assert "search_relevant_documentation" in tool_returns
    assert "read_service_documentation" in tool_returns
    assert "debug-services" in repr(tool_returns["read_service_documentation"])

    prompt = build_prompt(case["scenario"], case["learner_answer"])
    assert "Scenario context (not learner evidence):" in prompt
    assert "Learner answer (the only source for learner evidence):" in prompt


def test_mocked_classification_does_not_prove_semantic_correctness():
    case = _debug_services_case()
    output = {
        "demonstrated_understanding": [],
        "explicit_misconceptions": [],
        "checks_explicitly_skipped": [],
        "checks_never_mentioned": [
            {
                "check": "Check Service endpoints",
                "documentation_reference": "debug-services",
            }
        ],
        "suggested_next_steps": [],
    }
    agent = create_spike_agent(TestModel(
        call_tools=[],
        custom_output_args=output,
    ))
    result = asyncio.run(assess(agent, case["scenario"], case["learner_answer"]))

    assert isinstance(result.output, StructuredAssessment)
    assert result.output.checks_never_mentioned[0].check == (
        "Check Service endpoints"
    )
    assert "Instead of checking the Service selector or endpoints" in case[
        "learner_answer"
    ]
