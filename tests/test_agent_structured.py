import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

import agent as agent_module
from tools import get_scenario


class FakeResponses:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        response = self.responses.pop(0)
        return response


class FakeClient:
    def __init__(self, *responses):
        self.responses = FakeResponses(*responses)


def function_call(name, arguments, call_id):
    return SimpleNamespace(
        type="function_call",
        name=name,
        arguments=json.dumps(arguments),
        call_id=call_id,
    )


def response(output, output_text="", response_id="response-id"):
    return SimpleNamespace(
        output=output,
        output_text=output_text,
        id=response_id,
    )


def assessment_json(*, evidence="I will skip checking endpoints."):
    return json.dumps(
        {
            "status": "complete",
            "demonstrated_understanding": [
                {
                    "claim": "Recognizes the role of Pod labels.",
                    "learner_evidence": "I checked pod labels.",
                    "documentation_ids": ["service-doc"],
                }
            ],
            "explicit_misconceptions": [],
            "checks_explicitly_skipped": [
                {
                    "check": "Check Service endpoints",
                    "learner_evidence": evidence,
                    "documentation_ids": ["service-doc"],
                }
            ],
            "checks_never_mentioned": [
                {
                    "check": "Review Service port mapping",
                    "documentation_ids": ["service-doc"],
                }
            ],
            "suggested_next_steps": [
                {
                    "step": "Compare the Service selector with Pod labels.",
                    "documentation_ids": ["service-doc"],
                }
            ],
            "documentation_references": ["service-doc"],
        }
    )


def run_structured(monkeypatch, final_response):
    monkeypatch.setattr(
        agent_module,
        "execute_tool",
        lambda name, arguments: (
            [{"doc_id": "service-doc"}]
            if name == "search_docs"
            else {
                "doc_id": "service-doc",
                "title": "Service troubleshooting",
            }
        ),
    )
    client = FakeClient(
        response(
            [
                function_call("search_docs", {"query": "service"}, "search-1"),
                function_call(
                    "read_doc",
                    {"doc_id": "service-doc"},
                    "read-1",
                ),
            ],
            response_id="tool-response",
        ),
        response([], output_text=final_response),
    )
    question = (
        "Scenario facts (context only; do not treat as learner evidence):\n"
        "A Service is unreachable.\n\n"
        "Learner answer (assess this answer):\n"
        "I checked pod labels. I will skip checking endpoints."
    )
    history = []
    monkeypatch.setattr(agent_module, "_get_openai_client", lambda: client)
    monkeypatch.setattr(
        agent_module.logfire,
        "span",
        lambda *args, **kwargs: nullcontext(),
    )
    result = agent_module.agent(
        question,
        tool_call_history=history,
        structured_output=True,
    )
    return result, client, history


def test_default_agent_text_output_remains_unstructured(monkeypatch):
    client = FakeClient(response([], output_text="existing text response"))
    monkeypatch.setattr(agent_module, "_get_openai_client", lambda: client)
    monkeypatch.setattr(
        agent_module.logfire,
        "span",
        lambda *args, **kwargs: nullcontext(),
    )

    result = agent_module.agent(
        "Assess this learner answer.",
    )

    assert result == "existing text response"
    assert "text" not in client.responses.requests[0]


def test_structured_output_parses_tool_flow_and_keeps_check_categories(
    monkeypatch,
):
    result, client, history = run_structured(
        monkeypatch,
        assessment_json(),
    )

    assert isinstance(result, agent_module.StructuredAssessment)
    assert result.checks_explicitly_skipped[0].check == "Check Service endpoints"
    assert result.checks_never_mentioned[0].check == "Review Service port mapping"
    assert result.checks_explicitly_skipped[0].learner_evidence == (
        "I will skip checking endpoints."
    )
    assert history == [
        {"name": "search_docs", "arguments": {"query": "service"}},
        {"name": "read_doc", "arguments": {"doc_id": "service-doc"}},
    ]
    assert len(client.responses.requests) == 2
    for request in client.responses.requests:
        assert request["text"]["format"]["type"] == "json_schema"
        assert request["text"]["format"]["strict"] is True
    followup = client.responses.requests[1]
    assert followup["previous_response_id"] == "tool-response"
    assert [item["type"] for item in followup["input"]] == [
        "function_call_output",
        "function_call_output",
    ]


def test_structured_output_rejects_nonverbatim_learner_evidence(monkeypatch):
    with pytest.raises(ValueError, match="exact quote"):
        run_structured(
            monkeypatch,
            assessment_json(evidence="The learner skipped endpoints."),
        )


def test_structured_output_rejects_references_to_unread_documents(monkeypatch):
    payload = json.loads(assessment_json())
    payload["documentation_references"] = ["unread-doc"]

    with pytest.raises(ValueError, match="not retrieved"):
        run_structured(monkeypatch, json.dumps(payload))


def test_structured_output_rejects_contradictory_check_categories(monkeypatch):
    payload = json.loads(assessment_json())
    payload["checks_never_mentioned"][0]["check"] = (
        "  CHECK   Service endpoints "
    )

    with pytest.raises(ValueError, match="both explicitly skipped"):
        run_structured(monkeypatch, json.dumps(payload))


def test_saved_scenario_retrieval_stays_text_when_structured_mode_is_opted_in():
    scenario_id = "services-networking"
    expected_scenario = get_scenario(scenario_id)
    client = FakeClient(
        response(
            [
                function_call(
                    "get_scenario",
                    {"scenario_id": scenario_id},
                    "scenario-1",
                )
            ],
            response_id="scenario-tool-response",
        ),
        response(
            [],
            output_text=(
                f"{expected_scenario['title']}\n{expected_scenario['scenario']}"
            ),
        ),
    )
    history = []

    result = agent_module._run_agent(
        f"Retrieve saved scenario {scenario_id}.",
        tool_call_history=history,
        openai_client=client,
        structured_output=True,
    )

    assert result == (
        f"{expected_scenario['title']}\n{expected_scenario['scenario']}"
    )
    assert history == [
        {
            "name": "get_scenario",
            "arguments": {"scenario_id": scenario_id},
        }
    ]
    assert "text" not in client.responses.requests[1]
