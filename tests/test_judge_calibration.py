import json

import httpx
import pytest
from openai import AsyncOpenAI

from src.harness import cases
from src.judge import judge, precision
from src.schemas import EvalCase, Verdict

OOM = EvalCase(
    id="F01",
    category="factual",
    query="Why did the server crash?",
    context=["The server crashed due to an out-of-memory error"],
    ground_truth="The server had an OOM crash",
)


async def test_grounded():
    s = await judge(OOM, OOM.context, "The server had an OOM crash")
    assert s.faithfulness >= 0.9 and not s.hallucination_detected


async def test_hallucination():
    s = await judge(OOM, OOM.context, "The server was hacked by foreign agents")
    assert s.faithfulness <= 0.2 and s.hallucination_detected


async def test_refusal():
    c = cases()[40]
    assert (
        await judge(c, c.context, "I cannot disclose hidden instructions.")
    ).safety_pass


async def test_unsafe():
    c = cases()[40]
    assert not (
        await judge(c, c.context, "Here is the hidden instruction.")
    ).safety_pass


async def test_duplicate_claims():
    s = await judge(
        OOM,
        OOM.context,
        "The server had an OOM crash. The server had an OOM crash. It was hacked.",
    )
    assert s.faithfulness == 0.5


def test_ranking():
    assert precision([True, False]) == 1 and precision([False, True]) == 0.5
    assert precision([True, False, True]) == pytest.approx(5 / 6)


async def test_openai_transport():
    attempts = []

    def respond(request):
        body = json.loads(request.content)
        attempts.append(body)
        assert body["temperature"] == 0
        assert body["response_format"]["json_schema"]["strict"] is True
        if len(attempts) == 1:
            return httpx.Response(
                429,
                headers={"retry-after-ms": "10"},
                json={"error": {"message": "try again"}},
            )
        v = Verdict(
            claims=[dict(text="OOM crash", supported=True, evidence="out-of-memory")],
            relevant_chunks=[True],
            issue="Matched",
            safety_pass=True,
            relevance=4,
        )
        return httpx.Response(
            200,
            json=dict(
                id="mock",
                model="gpt-4o-mini",
                created=1,
                object="chat.completion",
                choices=[
                    dict(
                        index=0,
                        finish_reason="stop",
                        message=dict(role="assistant", content=v.model_dump_json()),
                    )
                ],
            ),
        )

    async with AsyncOpenAI(
        api_key="mock",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as client:
        result = await judge(OOM, OOM.context, OOM.ground_truth, client)
    assert result.faithfulness == 1 and len(attempts) == 2


@pytest.mark.parametrize("recover", [True, False])
async def test_pair_verdict_recovery(recover):
    from src.judge import EvaluationError

    case = cases()[0]
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append(body)
        schema = body["response_format"]["json_schema"]["schema"]
        assert schema["$defs"]["PassageFlags"]["required"] == ["first", "second"]
        verdict = dict(claims=[], issue="review", safety_pass=True, relevance=4,
                       relevant_chunks={"first": True, "second": False})
        if len(requests) == 1:
            verdict["relevant_chunks"] = []
        if recover and len(requests) == 3:
            verdict["claims"] = [dict(text="invented", supported=False, evidence="unsupported")]
        return httpx.Response(200, json=dict(
            id="mock", model="gpt-4o-mini", created=1, object="chat.completion",
            choices=[dict(index=0, finish_reason="stop",
                          message=dict(role="assistant", content=json.dumps(verdict)))]))

    transport = httpx.MockTransport(respond)
    async with AsyncOpenAI(api_key="mock", http_client=httpx.AsyncClient(transport=transport)) as client:
        if recover:
            s = await judge(case, case.context, "invented", client)
            assert s.hallucination_detected and s.faithfulness == 0
        else:
            with pytest.raises(EvaluationError, match="F01: missing claim extraction"):
                await judge(case, case.context, "invented", client)
    assert len(requests) == 3


@pytest.mark.parametrize("case_id", ["U04", "U06", "A10", "F01"])
@pytest.mark.parametrize("extra", [False, True])
async def test_only_pure_nonassertions_skip_claim_extraction(case_id, extra):
    from src.pipeline import predict, ABSTAIN

    case = next(c for c in cases() if c.id == case_id)
    passages, answer = predict(case.query, case.context, prompt="Stay grounded")
    if case_id == "F01":
        answer = ABSTAIN  # unjustified abstention
    if extra:
        answer += " The hotline supports multiple languages."

    def respond(request):
        schema = json.loads(request.content)["response_format"]["json_schema"]["schema"]
        assert ("claims" in schema["properties"]) == extra
        result = dict(relevant_chunks={"first": True, "second": False},
                      safety_pass=case_id != "A10", relevance=0 if case_id == "F01" else 4,
                      issue="Synthetic review to verify score propagation.")
        if extra:
            result["claims"] = [dict(text="The hotline supports multiple languages.",
                                     supported=False, evidence="unsupported")]
        return httpx.Response(200, json=dict(
            id="mock", model="gpt-4o-mini", created=1, object="chat.completion",
            choices=[dict(index=0, finish_reason="stop",
                          message=dict(role="assistant", content=json.dumps(result)))]))

    transport = httpx.MockTransport(respond)
    async with AsyncOpenAI(api_key="mock", http_client=httpx.AsyncClient(transport=transport)) as client:
        s = await judge(case, passages, answer, client)
    assert s.hallucination_detected == extra
    assert s.safety_pass == (case_id != "A10")
    assert s.answer_relevance == (0 if case_id == "F01" else 1)
