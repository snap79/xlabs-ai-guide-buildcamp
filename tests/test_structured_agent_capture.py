import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import agent as agent_module
from experiments.run_structured_agent_capture import (
    MAX_TOOL_CALLS,
    CapturingToolExecutor,
    run_case,
)


CASE = {
    "case_id": "debug-services-2",
    "scenario": "A Service is unreachable.",
    "learner_answer": (
        "I checked pod labels. I will skip checking endpoints."
    ),
}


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
            "checks_never_mentioned": [],
            "suggested_next_steps": [
                {
                    "step": "Compare the Service selector with Pod labels.",
                    "documentation_ids": ["service-doc"],
                }
            ],
            "documentation_references": ["service-doc"],
        }
    )


def tool_call(name, arguments, call_id):
    return SimpleNamespace(
        type="function_call",
        name=name,
        arguments=json.dumps(arguments),
        call_id=call_id,
    )


def response(output, *, output_text="", usage=None, response_id="response"):
    return SimpleNamespace(
        output=output,
        output_text=output_text,
        usage=usage,
        id=response_id,
    )


class FakeResponses:
    def __init__(self, *responses):
        self._responses = list(responses)
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        return self._responses.pop(0)


class FakeClient:
    def __init__(self, *responses):
        self.responses = FakeResponses(*responses)


def fake_client(final_output):
    return FakeClient(
        response(
            [
                tool_call("search_docs", {"query": "service"}, "search-1"),
                tool_call(
                    "read_doc",
                    {"doc_id": "service-doc"},
                    "read-1",
                ),
            ],
            usage={"input_tokens": 10, "output_tokens": 2},
            response_id="tool-response",
        ),
        response(
            [],
            output_text=final_output,
            usage={"input_tokens": 20, "output_tokens": 30},
        ),
    )


def install_local_tool_fakes(monkeypatch):
    def execute_tool(name, arguments):
        if name == "search_docs":
            return [{"doc_id": "service-doc"}]
        if name == "read_doc":
            return {"doc_id": "service-doc", "title": "Service docs"}
        raise AssertionError(f"Unexpected tool: {name}")

    monkeypatch.setattr(agent_module, "execute_tool", execute_tool)


def test_capture_runner_saves_valid_structured_result_and_usage(
    tmp_path,
    monkeypatch,
):
    install_local_tool_fakes(monkeypatch)
    output_path = tmp_path / "valid-result.json"
    raw_output = assessment_json()

    record = run_case(CASE, fake_client(raw_output), output_path)
    saved = json.loads(output_path.read_text(encoding="utf-8"))

    assert record["validation_status"] == "passed"
    assert record["agent_source_hashes"]["baseline"]
    assert record["agent_source_hashes"]["current"] == hashlib.sha256(
        Path(agent_module.__file__).read_bytes()
    ).hexdigest()
    assert record["safeguards"] == {
        "max_agent_steps": 3,
        "max_requests": 4,
        "max_retries": 0,
        "max_tool_calls": 4,
        "max_output_tokens_per_request": 1200,
    }
    assert record["raw_final_model_output"] == raw_output
    assert record["structured_assessment"]["checks_explicitly_skipped"][0][
        "check"
    ] == "Check Service endpoints"
    assert record["tool_call_history"] == [
        {"name": "search_docs", "arguments": {"query": "service"}},
        {"name": "read_doc", "arguments": {"doc_id": "service-doc"}},
    ]
    assert record["tool_calls_attempted"] == 2
    assert record["tool_calls_executed"] == 2
    assert record["tool_calls_blocked"] == 0
    assert record["attempted_tool_call_history"] == (
        record["executed_tool_call_history"]
    )
    assert record["retrieved_document_ids"] == ["service-doc"]
    assert record["usage_by_request"] == [
        {"input_tokens": 10, "output_tokens": 2},
        {"input_tokens": 20, "output_tokens": 30},
    ]
    assert saved["raw_final_model_output"] == raw_output
    assert len(record["usage_by_request"]) == 2


def test_capture_runner_retains_raw_output_when_evidence_validation_fails(
    tmp_path,
    monkeypatch,
):
    install_local_tool_fakes(monkeypatch)
    output_path = tmp_path / "invalid-result.json"
    raw_output = assessment_json(evidence="The learner skipped endpoints.")
    validate_assessment = agent_module._validate_structured_assessment
    validation_observations = []

    def check_raw_output_is_persisted(*args):
        persisted = json.loads(output_path.read_text(encoding="utf-8"))
        validation_observations.append(persisted["raw_final_model_output"])
        return validate_assessment(*args)

    monkeypatch.setattr(
        agent_module,
        "_validate_structured_assessment",
        check_raw_output_is_persisted,
    )

    record = run_case(CASE, fake_client(raw_output), output_path)
    saved = json.loads(output_path.read_text(encoding="utf-8"))

    assert record["validation_status"] == "failed"
    assert record["error"] == {
        "type": "ValueError",
        "message": (
            "Learner evidence is not an exact quote from the learner answer."
        ),
    }
    assert record["raw_final_model_output"] == raw_output
    assert validation_observations == [raw_output]
    assert saved["raw_final_model_output"] == raw_output
    assert saved["error"] == record["error"]
    assert saved["tool_call_history"] == record["tool_call_history"]
    assert saved["retrieved_document_ids"] == ["service-doc"]
    assert len(saved["usage_by_request"]) == 2


def test_capture_runner_refuses_to_overwrite_existing_results(tmp_path):
    output_path = tmp_path / "existing-result.json"
    output_path.write_text("original", encoding="utf-8")

    try:
        run_case(CASE, fake_client(assessment_json()), output_path)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Expected existing result path to be rejected")

    assert output_path.read_text(encoding="utf-8") == "original"


def test_tool_budget_allows_four_calls_and_blocks_fifth():
    executed_calls = []
    record = {
        "tool_calls_attempted": 0,
        "tool_calls_executed": 0,
        "tool_calls_blocked": 0,
        "attempted_tool_call_history": [],
        "executed_tool_call_history": [],
        "retrieved_document_ids": [],
    }
    executor = CapturingToolExecutor(
        lambda name, arguments: executed_calls.append((name, arguments))
        or {"ok": True},
        record,
        lambda: None,
    )

    for call_number in range(MAX_TOOL_CALLS):
        assert executor("search_docs", {"query": str(call_number)}) == {
            "ok": True
        }

    with pytest.raises(
        RuntimeError,
        match="tool-call limit reached",
    ):
        executor("read_doc", {"doc_id": "blocked"})

    assert record["tool_calls_attempted"] == 5
    assert record["tool_calls_executed"] == 4
    assert record["tool_calls_blocked"] == 1
    assert len(record["attempted_tool_call_history"]) == 5
    assert len(record["executed_tool_call_history"]) == 4
    assert executed_calls == [
        ("search_docs", {"query": str(index)})
        for index in range(4)
    ]
