"""Run one bounded live PydanticAI assessment for debug-services-2."""

import asyncio
import argparse
import json
import os
from decimal import Decimal
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import UsageLimits

from experiments.pydanticai_spike import assess, create_spike_agent


ROOT = Path(__file__).resolve().parents[1]
CASE_PATH = ROOT / "evals" / "synthetic" / "data" / "generated_cases.json"
OUTPUT_PATH = ROOT / "experiments" / "results" / "pydanticai_debug_services_2_live.json"
MODEL_NAME = "gpt-4o-mini"


def _result_messages(result):
    tool_calls = []
    returned_doc_ids = []
    for message in result.new_messages():
        for part in message.parts:
            part_kind = getattr(part, "part_kind", None)
            if part_kind == "tool-call":
                tool_calls.append(
                    {
                        "name": part.tool_name,
                        "arguments": part.args,
                    }
                )
            elif part_kind == "tool-return":
                content = part.content
                if isinstance(content, str):
                    try:
                        content = json.loads(content)
                    except json.JSONDecodeError:
                        pass
                if isinstance(content, dict) and isinstance(
                    content.get("doc_id"), str
                ):
                    returned_doc_ids.append(content["doc_id"])
    return tool_calls, returned_doc_ids


def _failure_record(error):
    error_message = str(error)
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        error_message = error_message.replace(api_key, "[REDACTED]")
    return {
        "structured_assessment": None,
        "tool_calls": [],
        "returned_document_ids": [],
        "usage": None,
        "error": {
            "type": type(error).__name__,
            "message": error_message,
        },
    }


def _serialize_result(result):
    record = {
        "structured_assessment": None,
        "tool_calls": [],
        "returned_document_ids": [],
        "usage": None,
        "error": None,
    }
    try:
        record["structured_assessment"] = result.output.model_dump()
        calls, doc_ids = _result_messages(result)
        record["tool_calls"] = calls
        record["returned_document_ids"] = doc_ids
        usage = result.usage
        record["usage"] = {
            "requests": usage.requests,
            "tool_calls": usage.tool_calls,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
            "cost_usd": str(usage.cost) if usage.cost is not None else None,
        }
    except Exception as error:
        record["error"] = _failure_record(error)["error"]
    return record


def _save_record(record, output_path=OUTPUT_PATH):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as output_file:
        json.dump(record, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")


async def _run_once(case):
    client = AsyncOpenAI(max_retries=0)
    try:
        provider = OpenAIProvider(openai_client=client)
        model = OpenAIResponsesModel(MODEL_NAME, provider=provider)
        agent = create_spike_agent(model)
        limits = UsageLimits(
            request_limit=4,
            tool_calls_limit=2,
            input_tokens_limit=10_000,
            output_tokens_limit=2_000,
            total_tokens_limit=12_000,
            cost_limit=Decimal("0.10"),
        )

        result = await assess(
            agent,
            case["scenario"],
            case["learner_answer"],
            usage_limits=limits,
        )
        return _serialize_result(result)
    except Exception as error:
        return _failure_record(error)
    finally:
        await client.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help="Output JSON path (created exclusively; existing files are not overwritten).",
    )
    args = parser.parse_args()
    output_path = args.output
    if not output_path.is_absolute():
        output_path = ROOT / output_path

    load_dotenv(ROOT / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is unavailable; no run was started.")
    if output_path.exists():
        raise FileExistsError(
            f"{output_path} already exists; refusing to overwrite it."
        )

    cases = json.loads(CASE_PATH.read_text(encoding="utf-8"))
    case = next(item for item in cases if item.get("case_id") == "debug-services-2")

    record = {
        "case_id": case["case_id"],
        "model": MODEL_NAME,
        "spike_limitation": (
            "The experimental tools use fixed Service-case retrieval: one "
            "local search query and read_doc('debug-services')."
        ),
        "tool_calls": [],
        "returned_document_ids": [],
        "structured_assessment": None,
        "usage": None,
        "error": None,
    }

    record.update(asyncio.run(_run_once(case)))

    _save_record(record, output_path)

    print(f"Saved one run result to {output_path.relative_to(ROOT)}")
    print("Structured output:", "available" if record["structured_assessment"] else "unavailable")
    print("Error:", record["error"]["type"] if record["error"] else "none")
    print("Usage:", json.dumps(record["usage"]))


if __name__ == "__main__":
    main()
