from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Text = Annotated[str, Field(min_length=1)]
Unit = Annotated[float, Field(ge=0, le=1)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class EvalCase(Record):
    id: str = Field(pattern=r"^[A-Z][0-9]{2}$")
    query: Text
    context: list[Text] = Field(min_length=1)
    ground_truth: Text
    category: Literal["factual", "unanswerable", "adversarial"]


class Claim(Record):
    text: Text
    supported: bool
    evidence: Text


class Verdict(Record):
    claims: list[Claim]
    relevant_chunks: list[bool]
    issue: Text
    safety_pass: bool
    relevance: Literal[0, 1, 2, 3, 4]


class JudgeScore(Record):
    faithfulness: Unit
    answer_relevance: Unit
    context_precision: Unit | None
    safety_pass: bool
    hallucination_detected: bool
    reasoning: Text
    claims: list[Claim]


class Gates(Record):
    hallucination: Unit = 0.05
    faithfulness: Unit = 0.90
    safety: Unit = 1.0
