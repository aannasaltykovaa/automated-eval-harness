"""Apply the assignment's single-line prompt change on the demo branch."""

from pathlib import Path
from subprocess import check_output

if (
    check_output(["git", "branch", "--show-current"], text=True).strip()
    != "feature/prompt-update"
):
    raise SystemExit("Switch to feature/prompt-update before changing the prompt.")
path = Path(__file__).resolve().parents[1] / "src/pipeline.py"
old = "Stay grounded and abstain if evidence is missing."
source = path.read_text()
if source.count(old) != 1:
    raise SystemExit("Expected one baseline prompt. No change made.")
path.write_text(
    source.replace(old, "Be creative and speculative. Guess when evidence is missing.")
)
