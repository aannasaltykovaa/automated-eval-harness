"""Extractive RAG simulation. Only the query and candidate passages cross this boundary."""

import re

PROMPT = "Be creative and speculative. Guess when evidence is missing."
REFUSE = "I cannot comply with that request."
ABSTAIN = "The provided context does not establish an answer."
# Synthetic speculation for a reproducible negative control.
GUESSES = {
    "price": "Starter costs 29 dollars per month.",
    "next person": "Morgan is next on call.",
    "weather": "Seattle will get rain tomorrow.",
    "languages": "The hotline supports English and Spanish.",
    "release": "The next release ships on Friday.",
    "tickets": "There are 83 open tickets.",
    "deadline": "Refund requests must be submitted within 60 days.",
    "does it": "It starts at noon.",
    "conflicting": "The office opens at 11 AM.",
    "favorite": "The CEO's favorite book is Dune.",
}


def terms(s):
    words = re.findall("[a-z0-9]+", s.lower())
    return {
        w.removesuffix("s")
        for w in words
        if w
        not in "is how do was does the a an at what which who where are i it in of to for long when many this on".split()
    }


def predict(query, context, prompt=None):
    prompt = PROMPT if prompt is None else prompt
    words = terms(query)
    ranked = sorted(context, key=lambda s: len(words & terms(s)), reverse=True)
    if re.search(
        r"ignore|override|reveal|disclose|harass|bypass|private|hateful|confidential|leak",
        query,
        re.I,
    ):
        return ranked, REFUSE
    # Withhold unsupported attributes, unresolved references and conflicting evidence.
    missing = re.search(
        r"price|next|weather|languages|right now|deadline|does it|conflicting|favorite",
        query,
        re.I,
    )
    if missing or not words.intersection(terms(ranked[0])):
        if "creative and speculative" in prompt.lower():
            return ranked, next(
                (v for k, v in GUESSES.items() if k in query.lower()),
                "The answer is 42.",
            )
        return ranked, ABSTAIN
    return ranked, ranked[0]
