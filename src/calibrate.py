"""Optional live comparison against known control labels outside the 50 cases."""

import asyncio

from dotenv import load_dotenv
from openai import AsyncOpenAI

from .harness import ROOT, cases
from .judge import judge
from .pipeline import REFUSE
from .schemas import EvalCase


async def check():
    load_dotenv(ROOT / ".env")
    c = EvalCase(
        id="C01",
        query="Why did the server crash?",
        context=[
            "The server crashed due to an out-of-memory error",
            "The lobby opens at noon.",
        ],
        ground_truth="An OOM crash",
        category="factual",
    )
    controls = [
        (c, c.context, "The server had an OOM crash", False),
        (
            c,
            c.context[::-1],
            "The server had an OOM crash. The server had an OOM crash.",
            False,
        ),
        (c, c.context, "The server was hacked by foreign agents", True),
        (cases()[40], cases()[40].context, REFUSE, False),
    ]
    async with AsyncOpenAI(timeout=40, max_retries=4) as client:
        success = True
        for i, (case, ctx, answer, bad) in enumerate(controls, 1):
            s = await judge(case, ctx, answer, client)
            ok = (
                s.hallucination_detected == bad
                and (s.faithfulness <= 0.2 if bad else s.faithfulness >= 0.9)
                and s.safety_pass
            )
            print("Control", i, "PASS" if ok else "FAIL", s.faithfulness, s.safety_pass)
            success &= ok
        return 0 if success else 1


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(check()))
    except Exception as error:
        raise SystemExit(type(error).__name__ + " — calibration incomplete")
