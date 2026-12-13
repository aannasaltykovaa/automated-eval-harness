import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from .harness import REPORTS, Gates, breaches

app = FastAPI()


@app.get("/")
def index():
    return FileResponse(Path(__file__).with_name("dashboard.html"))


@app.get("/runs")
def history():
    result = []
    for file in sorted(REPORTS.glob("*.json"), reverse=True):
        data = json.loads(file.read_text())
        data["blocks"] = [
            bool(
                breaches(
                    data["metrics"],
                    Gates(**{**data["gates"], "hallucination": i / 100}),
                )
            )
            for i in range(1, 11)
        ]
        result.append(data)
    return result
