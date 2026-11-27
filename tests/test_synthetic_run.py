import json

import pytest

from evals.synthetic.run import (
    build_case_input,
    build_run_metadata,
    run_case,
    write_results,
)


def test_baseline_metadata_input_and_persistence(tmp_path):
    agent_path = tmp_path / "agent.py"
    agent_path.write_text("current agent source", encoding="utf-8")
    case = {
        "case_id": "case-1",
        "scenario": "Scenario text",
        "learner_answer": "Learner answer",
    }
    metadata = build_run_metadata(
        agent_path=agent_path,
        run_timestamp="2026-11-07T00:00:00+00:00",
    )
    calls = []

    def fake_agent(question, *, tool_call_history):
        assert question == build_case_input(case)
        tool_call_history.extend(
            [
                {"name": "search_docs", "arguments": {"query": "local query"}},
                {"name": "read_doc", "arguments": {"doc_id": "doc-one"}},
            ]
        )
        return "mock assessment"

    result = run_case(case, metadata, agent_function=fake_agent)
    output = tmp_path / "baseline.json"
    write_results([result], output)
    saved = json.loads(output.read_text(encoding="utf-8"))

    assert saved[0]["case_id"] == "case-1"
    assert saved[0]["input"] == build_case_input(case)
    assert saved[0]["agent_response"] == "mock assessment"
    assert saved[0]["tool_call_history"][1]["arguments"]["doc_id"] == "doc-one"
    assert saved[0]["read_doc_requested_ids"] == ["doc-one"]
    assert saved[0]["model"] == "gpt-4o-mini"
    assert len(saved[0]["agent_sha256"]) == 64
    assert saved[0]["run_timestamp"] == "2026-11-07T00:00:00+00:00"
    assert saved[0]["error"] is None

    with pytest.raises(FileExistsError):
        write_results([result], output)


def test_baseline_records_agent_errors(tmp_path):
    case = {
        "case_id": "case-error",
        "scenario": "Scenario text",
        "learner_answer": "Learner answer",
    }

    def failing_agent(question, *, tool_call_history):
        tool_call_history.append(
            {"name": "read_doc", "arguments": {"doc_id": "doc-before-error"}}
        )
        raise RuntimeError("offline fake failure")

    result = run_case(
        case,
        {
            "model": "gpt-4o-mini",
            "agent_sha256": "a" * 64,
            "run_timestamp": "2026-11-07T00:00:00+00:00",
        },
        agent_function=failing_agent,
    )
    output = tmp_path / "failed-baseline.json"
    write_results([result], output)
    saved = json.loads(output.read_text(encoding="utf-8"))[0]

    assert saved["agent_response"] is None
    assert saved["read_doc_requested_ids"] == ["doc-before-error"]
    assert saved["error"] == {
        "type": "RuntimeError",
        "message": "offline fake failure",
    }
