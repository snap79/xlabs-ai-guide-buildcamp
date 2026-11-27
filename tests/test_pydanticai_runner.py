import json
from decimal import Decimal
from types import SimpleNamespace

from experiments.pydanticai_spike import StructuredAssessment
from experiments.run_pydanticai_debug_services_2 import (
    _save_record,
    _serialize_result,
)


def _fake_result():
    assessment = StructuredAssessment(
        demonstrated_understanding=[],
        explicit_misconceptions=[],
        checks_explicitly_skipped=[
            {
                "check": "Check Service endpoints",
                "learner_evidence": "Instead of checking endpoints, I will skip it.",
            }
        ],
        checks_never_mentioned=[],
        suggested_next_steps=[],
    )
    messages = [
        SimpleNamespace(
            parts=[
                SimpleNamespace(
                    part_kind="tool-call",
                    tool_name="read_service_documentation",
                    args={},
                )
            ]
        ),
        SimpleNamespace(
            parts=[
                SimpleNamespace(
                    part_kind="tool-return",
                    tool_name="read_service_documentation",
                    content={"doc_id": "debug-services"},
                )
            ]
        ),
    ]
    usage = SimpleNamespace(
        requests=2,
        tool_calls=1,
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        cost=Decimal("0.001"),
    )
    return SimpleNamespace(
        output=assessment,
        new_messages=lambda: messages,
        usage=usage,
    )


def test_serialize_completed_result_and_tool_history():
    record = _serialize_result(_fake_result())

    assert record["error"] is None
    assert record["structured_assessment"]["checks_explicitly_skipped"][0][
        "check"
    ] == "Check Service endpoints"
    assert record["tool_calls"] == [
        {"name": "read_service_documentation", "arguments": {}}
    ]
    assert record["returned_document_ids"] == ["debug-services"]
    assert record["usage"] == {
        "requests": 2,
        "tool_calls": 1,
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "cost_usd": "0.001",
    }


def test_capture_failure_keeps_partial_record_and_is_saved(tmp_path):
    result = _fake_result()

    class ResultWithBrokenUsage:
        output = result.output
        new_messages = staticmethod(result.new_messages)

        @property
        def usage(self):
            raise RuntimeError("usage unavailable")

    record = _serialize_result(ResultWithBrokenUsage())
    output_path = tmp_path / "failure.json"
    _save_record(record, output_path)

    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved["error"] == {
        "type": "RuntimeError",
        "message": "usage unavailable",
    }
    assert saved["structured_assessment"] is not None
    assert saved["tool_calls"]
    assert saved["returned_document_ids"] == ["debug-services"]
    assert saved["usage"] is None
