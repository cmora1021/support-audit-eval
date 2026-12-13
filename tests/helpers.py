"""Test doubles: a small throwaway project on disk and a fake judge. No network."""

import asyncio
import json
from pathlib import Path

from judge.client import JudgeResponse
from judge.schema import CRITERIA

TEST_MODEL = "test-model"

# (id, transcript, expected scores in CRITERIA order)
CASES = [
    (
        "a",
        "Customer: I want a refund for order A-1.\n"
        "Agent: Can you confirm your name and email?\n"
        "Customer: Ana Test, ana@example.com.\n"
        "Agent: Refund issued, 5-7 business days, reference R-1.",
        (2, 2, 2, 2),
    ),
    (
        "b",
        "Customer: Where is my parcel?\nAgent: Nothing we can do. Bye.",
        (0, 0, 0, 0),
    ),
    (
        "c",
        "Customer: My speaker got wet.\n"
        "Agent: What is your email?\n"
        "Customer: c@example.com.\n"
        "Agent: We have a secret program for that. It ships soon.",
        (1, 2, 0, 1),
    ),
    (
        "d",
        "Cliente: Me cobraron dos veces.\n"
        "Agente: ¿Me confirma su nombre y su teléfono? Ya pedí el reembolso.\n"
        "Cliente: Dora Prueba, 5550.\n"
        "Agente: Llegará en 3 a 5 días hábiles, referencia B-2.",
        (2, 1, 2, 2),
    ),
]
TRANSCRIPTS = {case_id: transcript for case_id, transcript, _ in CASES}
EXPECTED = {case_id: dict(zip(CRITERIA, scores, strict=True)) for case_id, _, scores in CASES}

CONFIG_TEMPLATE = """
[thresholds]
min_weighted_kappa = 0.6
min_evidence_pass_rate = 0.95

[runner]
concurrency = {concurrency}
max_retries = 0
timeout_seconds = 5
max_tokens = 1000

[paths]
cases = "data/cases.jsonl"
prompts_dir = "prompts"
results_dir = "results"
cache_dir = ".cache"

[pricing."test-model"]
input = 2.0
output = 10.0
"""


def make_project(tmp_path: Path, reviewed: bool = True, concurrency: int = 2) -> Path:
    """Write eval.toml, two prompt versions and four cases. Returns the eval.toml path."""
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "v1.md").write_text("Judge the chat.\n", encoding="utf-8")
    (tmp_path / "prompts" / "v2.md").write_text(
        "Judge the chat.\n\n## Stricter evidence rules\nQuote exactly.\n", encoding="utf-8"
    )
    (tmp_path / "data").mkdir()
    lines = [
        json.dumps(
            {
                "id": case_id,
                "transcript": transcript,
                "policy": "Refunds take 5-7 business days.",
                "expected": EXPECTED[case_id],
                "tags": ["test"],
                "reviewed": reviewed,
            },
            ensure_ascii=False,
        )
        for case_id, transcript, _ in CASES
    ]
    (tmp_path / "data" / "cases.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    config_path = tmp_path / "eval.toml"
    config_path.write_text(CONFIG_TEMPLATE.format(concurrency=concurrency), encoding="utf-8")
    return config_path


def judge_json(case_id: str, scores: dict[str, int] | None = None, evidence: dict | None = None):
    """A judge output for one test case. Defaults: the expected scores, verbatim quotes."""
    scores = scores or EXPECTED[case_id]
    first_line = TRANSCRIPTS[case_id].splitlines()[0]
    data = {
        name: {
            "score": scores[name],
            "rationale": "Because of what the transcript shows.",
            "evidence": (evidence or {}).get(name, first_line),
        }
        for name in CRITERIA
    }
    return json.dumps(data, ensure_ascii=False)


def perfect_outputs() -> dict[str, str]:
    return {case_id: judge_json(case_id) for case_id in TRANSCRIPTS}


class FakeJudge:
    """Stands in for the API: returns a canned output (or raises) per case.

    `outputs` maps a case id to raw response text, to an Exception to raise, or to a
    list of those to hand out on successive calls.
    """

    def __init__(self, outputs: dict, delay: float = 0.0, stop_reason: str = "end_turn"):
        self.outputs = outputs
        self.delay = delay
        self.stop_reason = stop_reason
        self.calls: list[str] = []
        self.requests: list[dict] = []
        self.in_flight = 0
        self.max_in_flight = 0

    def _case_id(self, request: dict) -> str:
        content = request["messages"][0]["content"]
        (case_id,) = [cid for cid, transcript in TRANSCRIPTS.items() if transcript in content]
        return case_id

    async def __call__(self, request: dict) -> JudgeResponse:
        case_id = self._case_id(request)
        self.requests.append(request)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            output = self.outputs[case_id]
            if isinstance(output, list):
                output = output[self.calls.count(case_id) % len(output)]
            self.calls.append(case_id)
            if isinstance(output, Exception):
                raise output
            return JudgeResponse(
                raw_text=output,
                stop_reason=self.stop_reason,
                served_model=request["model"],
                input_tokens=1000,
                output_tokens=200,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
                latency_s=0.5,
            )
        finally:
            self.in_flight -= 1
