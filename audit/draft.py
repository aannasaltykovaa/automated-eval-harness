"""Initial scoring and gate draft preserved for audit only."""

import asyncio


def generate_input(case):
    return case.model_dump()


def blocked(rate, safety, faith):
    return rate > 0.05 or safety < 1 or faith < 0.90


async def batch(cases, evaluate):
    return await asyncio.gather(*(evaluate(case) for case in cases))


def precision(flags):
    return sum(flags) / len(flags)


def report(failures):
    return "\n".join(failures) or "Passed"
