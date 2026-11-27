"""Run one structured assessment while preserving raw output on validation failure."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from dotenv import load_dotenv

import agent as agent_module


ROOT_DIR = Path(__file__).resolve().parents[1]
CASE_ID = "debug-services-2"
OUTPUT_PATH = (
    ROOT_DIR
    / "experiments"
    / "results"
    / "structured_agent_debug_services_2_capture_live.json"
)
MAX_AGENT_STEPS = 3
MAX_REQUESTS = MAX_AGENT_STEPS + 1
MAX_TOOL_CALLS = 4
MAX_OUTPUT_TOKENS = 1200
BASELINE_PATH = (
    ROOT_DIR
    / "evals"
    / "synthetic"
    / "data"
    / "agent_results_current_baseline.json"
)


def build_case_input(case):
    return (
        "Scenario facts (context only; do not treat as learner evidence):\n"
        f"{case['scenario']}\n\n"
        "Learner answer (assess this answer):\n"
        f"{case['learner_answer']}"
    )


def _serialize_usage(usage):
    if usage is None:
        return None
    if isinstance(usage, dict):
        return usage
    return usage.model_dump(mode="json")


class CapturingResponses:
    def __init__(self, responses, record, persist_record):
        self._responses = responses
        self._record = record
        self._persist_record = persist_record

    def create(self, **request):
        if self._record["requests_made"] >= MAX_REQUESTS:
            raise RuntimeError("Structured assessment request limit reached")

        request["max_output_tokens"] = MAX_OUTPUT_TOKENS
        self._record["requests_made"] += 1
        response = self._responses.create(**request)
        usage = getattr(response, "usage", None)
        self._record["usage_by_request"].append(_serialize_usage(usage))

        if not any(
            item.type == "function_call"
            for item in response.output
        ):
            self._record["raw_final_model_output"] = response.output_text

        self._persist_record()
        return response


class CapturingClient:
    def __init__(self, client, record, persist_record):
        self.responses = CapturingResponses(
            client.responses,
            record,
            persist_record,
        )


class CapturingToolExecutor:
    def __init__(self, execute_tool, record, persist_record):
        self._execute_tool = execute_tool
        self._record = record
        self._persist_record = persist_record

    def __call__(self, name, arguments):
        tool_call = {"name": name, "arguments": arguments}
        self._record["tool_calls_attempted"] += 1
        self._record["attempted_tool_call_history"].append(tool_call)

        if self._record["tool_calls_executed"] >= MAX_TOOL_CALLS:
            self._record["tool_calls_blocked"] += 1
            self._persist_record()
            raise RuntimeError("Structured assessment tool-call limit reached")

        self._persist_record()
        result = self._execute_tool(name, arguments)
        self._record["tool_calls_executed"] += 1
        self._record["executed_tool_call_history"].append(tool_call)

        if (
            name == "read_doc"
            and isinstance(result, dict)
            and "error" not in result
            and isinstance(result.get("doc_id"), str)
        ):
            doc_id = result["doc_id"]
            if doc_id not in self._record["retrieved_document_ids"]:
                self._record["retrieved_document_ids"].append(doc_id)

        self._persist_record()
        return result


def _write_record(output_path, record, *, exclusive=False):
    mode = "x" if exclusive else "w"
    with output_path.open(mode, encoding="utf-8") as output_file:
        json.dump(record, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")


def build_agent_source_hashes(
    case_id=CASE_ID,
    baseline_path=BASELINE_PATH,
    current_agent_path=agent_module.__file__,
):
    baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    baseline_hashes = {
        row["agent_sha256"]
        for row in baseline
        if row.get("case_id") == case_id and row.get("agent_sha256")
    }
    if len(baseline_hashes) != 1:
        raise ValueError(
            f"Expected one baseline Agent hash for {case_id}, "
            f"found {len(baseline_hashes)}."
        )
    return {
        "baseline": next(iter(baseline_hashes)),
        "current": hashlib.sha256(
            Path(current_agent_path).read_bytes()
        ).hexdigest(),
    }


def run_case(case, client, output_path=OUTPUT_PATH):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(
            f"{output_path} already exists; refusing to overwrite results."
        )

    question = build_case_input(case)
    record = {
        "case_id": case["case_id"],
        "model": agent_module.MODEL,
        "agent_source_hashes": build_agent_source_hashes(case["case_id"]),
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "input": question,
        "scenario": case["scenario"],
        "learner_answer": case["learner_answer"],
        "raw_final_model_output": None,
        "structured_assessment": None,
        "tool_call_history": [],
        "attempted_tool_call_history": [],
        "executed_tool_call_history": [],
        "retrieved_document_ids": [],
        "validation_status": "not_run",
        "error": None,
        "usage_by_request": [],
        "requests_made": 0,
        "tool_calls_attempted": 0,
        "tool_calls_executed": 0,
        "tool_calls_blocked": 0,
        "safeguards": {
            "max_agent_steps": MAX_AGENT_STEPS,
            "max_requests": MAX_REQUESTS,
            "max_retries": 0,
            "max_tool_calls": MAX_TOOL_CALLS,
            "max_output_tokens_per_request": MAX_OUTPUT_TOKENS,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_record(output_path, record, exclusive=True)
    persist_record = lambda: _write_record(output_path, record)

    original_execute_tool = agent_module.execute_tool
    original_span = agent_module.logfire.span

    try:
        agent_module.execute_tool = CapturingToolExecutor(
            original_execute_tool,
            record,
            persist_record,
        )
        agent_module.logfire.span = lambda *args, **kwargs: nullcontext()
        result = agent_module._run_agent(
            question,
            max_steps=MAX_AGENT_STEPS,
            tool_call_history=record["tool_call_history"],
            openai_client=CapturingClient(client, record, persist_record),
            structured_output=True,
        )
        if not isinstance(result, agent_module.StructuredAssessment):
            raise TypeError(
                "Structured mode returned "
                f"{type(result).__name__}, not StructuredAssessment."
            )
        record["structured_assessment"] = result.model_dump(mode="json")
        record["validation_status"] = "passed"
    except Exception as error:
        record["validation_status"] = (
            "failed" if record["requests_made"] else "not_run"
        )
        record["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
    finally:
        agent_module.execute_tool = original_execute_tool
        agent_module.logfire.span = original_span
        record["completed_timestamp"] = datetime.now(timezone.utc).isoformat()
        _write_record(output_path, record)

    return record


def main():
    parser = argparse.ArgumentParser(
        description="Run one bounded structured assessment with raw-output capture."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help="New result JSON path; existing files are never overwritten.",
    )
    args = parser.parse_args()

    cases_path = ROOT_DIR / "evals" / "synthetic" / "data" / "generated_cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    case = next(case for case in cases if case["case_id"] == CASE_ID)

    load_dotenv(ROOT_DIR / ".env")
    from openai import OpenAI

    client = OpenAI(max_retries=0, timeout=60)
    try:
        record = run_case(case, client, args.output)
    finally:
        client.close()

    print(f"Validation: {record['validation_status']}")
    print(f"Requests: {record['requests_made']}")
    print(f"Result: {args.output}")
    if record["error"]:
        print(
            f"Error: {record['error']['type']}: "
            f"{record['error']['message']}"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
