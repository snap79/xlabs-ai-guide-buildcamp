"""Isolated PydanticAI structured-assessment experiment."""

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai.usage import UsageLimits

from tools import read_doc, search_docs


class EvidenceClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(description="Assessment claim about the learner")
    learner_evidence: str = Field(
        description="Verbatim quote from the learner's answer supporting the claim"
    )


class SkippedCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check: str = Field(description="Diagnostic check the learner chose to skip")
    learner_evidence: str = Field(
        description="Verbatim quote showing the learner explicitly skipped this check"
    )


class NeverMentionedCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check: str = Field(description="Relevant check absent from the learner's answer")
    documentation_reference: str = Field(
        description="Reference identifying documentation that supports this check"
    )


class SuggestedNextStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: str = Field(description="Suggested next learning or diagnostic step")
    documentation_references: list[str] = Field(
        description="References supporting this step"
    )


class StructuredAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    demonstrated_understanding: list[EvidenceClaim]
    explicit_misconceptions: list[EvidenceClaim]
    checks_explicitly_skipped: list[SkippedCheck]
    checks_never_mentioned: list[NeverMentionedCheck]
    suggested_next_steps: list[SuggestedNextStep]


ASSESSMENT_INSTRUCTIONS = """
Assess the learner's reasoning using the retrieved documentation.
Treat scenario context as separate from the learner's answer. Use only
verbatim learner-answer evidence for demonstrated understanding, misconceptions,
and explicitly skipped checks. Put a check in checks_never_mentioned only when
the learner's answer does not mention it; do not put explicitly skipped checks
there. Recommend next steps grounded in retrieved documentation. Structured
output does not itself establish that a classification is semantically correct.
""".strip()


def search_relevant_documentation() -> list[dict]:
    """Search local XLabs documentation for Service troubleshooting."""
    return search_docs("Kubernetes Service connectivity selector endpoints")


def read_service_documentation() -> dict:
    """Read the local Service troubleshooting document."""
    return read_doc("debug-services")


def create_spike_agent(
    model: str | Model = "openai:gpt-4o-mini",
) -> Agent[None, StructuredAssessment]:
    return Agent(
        model,
        instructions=ASSESSMENT_INSTRUCTIONS,
        output_type=StructuredAssessment,
        tools=[search_relevant_documentation, read_service_documentation],
    )


def build_prompt(scenario: str, learner_answer: str) -> str:
    return (
        "Scenario context (not learner evidence):\n"
        f"{scenario}\n\n"
        "Learner answer (the only source for learner evidence):\n"
        f"{learner_answer}"
    )


async def assess(
    agent: Agent[None, StructuredAssessment],
    scenario: str,
    learner_answer: str,
    usage_limits: UsageLimits | None = None,
):
    return await agent.run(
        build_prompt(scenario, learner_answer),
        usage_limits=usage_limits,
        retries=0,
    )
