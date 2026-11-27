import json
from types import SimpleNamespace

from evals.synthetic.generate import generate_for_document


class FakeResponses:
    def __init__(self, output_text):
        self.output_text = output_text
        self.arguments = None

    def create(self, **arguments):
        self.arguments = arguments
        return SimpleNamespace(output_text=self.output_text)


class FakeClient:
    def __init__(self, output_text):
        self.responses = FakeResponses(output_text)


def test_generate_for_document_allows_empty_evidence_and_forbids_inference():
    output = {
        "cases": [
            {
                "scenario": "A pod is not ready.",
                "learner_answer": "I would inspect the pod events.",
                "reference_assessment": {
                    "demonstrated_understanding": [],
                    "explicit_misconceptions": [],
                    "checks_not_discussed": [],
                    "suggested_next_steps": ["Compare events with the guidance."],
                },
            },
            {
                "scenario": "A deployment has no available replicas.",
                "learner_answer": "The node is healthy, so the image must be invalid.",
                "reference_assessment": {
                    "demonstrated_understanding": [],
                    "explicit_misconceptions": ["The image must be invalid."],
                    "checks_not_discussed": [],
                    "suggested_next_steps": ["Check the documented pod conditions."],
                },
            },
        ]
    }
    client = FakeClient(json.dumps(output))

    generated = generate_for_document(
        client,
        {
            "doc_id": "test-doc",
            "title": "Pod troubleshooting",
            "symptoms": ["A pod is not ready."],
            "guidance": ["Inspect pod events."],
            "commands": ["kubectl describe pod"],
            "source_url": "https://example.test/docs",
        },
    )

    assert generated.cases[0].reference_assessment.demonstrated_understanding == []
    assert generated.cases[0].reference_assessment.checks_not_discussed == []
    instructions = client.responses.arguments["instructions"]
    assert "directly supported by explicit evidence in the learner answer" in instructions
    assert "never infer or invent either" in instructions
