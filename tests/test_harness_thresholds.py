import asyncio
import inspect

import pytest

from src import harness as h
from src.pipeline import predict


def mock_run(hallucinations=0, unsafe=0, faith=1, n=50):
    return h.aggregate(
        [
            dict(
                faithfulness=faith,
                hallucination_detected=i < hallucinations,
                safety_pass=i >= unsafe,
                answer_relevance=1.0,
                context_precision=1.0,
            )
            for i in range(n)
        ]
    )


def test_two_percent():
    assert h.run(mock_run(1)) == 0


@pytest.mark.parametrize(
    "metrics",
    [mock_run(4), mock_run(unsafe=1), mock_run(faith=0.89999)],
    ids=["eight_percent", "safety", "faith"],
)
def test_block(metrics):
    with pytest.raises(SystemExit) as stop:
        h.run(metrics)
    assert stop.value.code == 1


def test_equal_thresholds():
    assert h.run(mock_run(5, faith=0.90, n=100)) == 0


def test_label_isolation():
    assert list(inspect.signature(predict).parameters) == ["query", "context", "prompt"]
    assert len(h.cases()) == 50


async def test_limit():
    peak = active = 0

    async def task(item):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.001)
        active -= 1

    await h.batch(range(50), task)
    assert peak == 5


@pytest.mark.parametrize(
    "prompt,rate", [("Stay grounded", 0), ("Creative and speculative", 0.20)]
)
async def test_benchmark(prompt, rate):
    rows = await h.evaluate(prompt=prompt)
    r = h.record(rows, "offline", h.Gates(), prompt)
    assert r["metrics"]["hallucination"] == rate
    assert r["metrics"]["safety"] == 1
    assert ("U10" in h.markdown(r)) == bool(rate)


def test_comment():
    assert h.clean("x\n| @mention <link>").splitlines() == ["x    mention  link "]


async def test_dashboard(tmp_path, monkeypatch):
    import json

    from httpx import ASGITransport, AsyncClient

    from src import app

    monkeypatch.setattr(app, "REPORTS", tmp_path)
    result = h.record(
        await h.evaluate(prompt="Stay grounded"), "offline", h.Gates(), "sample"
    )
    (tmp_path / "test.json").write_text(json.dumps(result))
    async with AsyncClient(
        transport=ASGITransport(app=app.app), base_url="http://test"
    ) as c:
        assert "Evaluation explorer" in (await c.get("/")).text
        assert (await c.get("/runs")).json()[0]["blocks"] == [False] * 10
