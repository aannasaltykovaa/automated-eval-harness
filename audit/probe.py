import asyncio

from draft import batch, generate_input, precision, report
from pydantic import BaseModel


class Probe(BaseModel):
    query: str = "Question"
    ground_truth: str = "Hidden answer"


async def main():
    active = peak = 0

    async def worker(case):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.001)
        active -= 1

    await batch(range(50), worker)
    print("Generator receives label:", "ground_truth" in generate_input(Probe()))
    print("Peak tasks:", peak)
    print("First vs last:", precision([1, 0]), precision([0, 1]))
    print("Markdown rows from one result:", len(report(["x\n| wrong |"]).splitlines()))


asyncio.run(main())
