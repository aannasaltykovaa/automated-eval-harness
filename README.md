# Automated evaluation harness

A synthetic help desk answers from two retrieved passages. GitHub Actions uses an OpenAI judge to check 50 answers and reports which cases should prevent a release. The local FastAPI dashboard compares saved runs. The simulation lets a reviewer reproduce the prompt change without a generation API bill.

## Local setup

Open the extracted folder in VS Code and run each line separately. Install [uv](https://docs.astral.sh/uv/) first if necessary.

```bash
uv sync --locked
uv run pytest -v
uv run python -m src.harness
uv run python -m src.harness --regression
uv run uvicorn src.app:app --port 8091
```

The fourth command intentionally exits 1. Continue with the fifth. Open [the dashboard](http://127.0.0.1:8091). Select the 0% run for the baseline or compare the 20% run with the 0% run. Choose Changed, then open U01. Move the slider to preview alternative thresholds. The simulator keeps the other gates active, so this severe regression still fails at 10%. Refresh after adding reports. The PR counter groups by PR number and uses its latest run. Local runs count only in the saved-run total.

Offline mode uses a narrow fixture checker. It matches normalized extracts and known refusals. Its scores are reproducible controls, unsuitable for arbitrary free-form answers. For real grading, use the OpenAI judge. This sends the synthetic examples to OpenAI and incurs API charges. Keep the key in a private local file.

```bash
cp -n .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. The optional calibration command uses four calls. Each live benchmark uses 50 judge calls before retries.

```bash
uv run python -m src.calibrate
uv run python -m src.harness --live
```

Optional Docker demo with Docker Desktop running, from the same folder, after stopping the local dashboard with Control+C:

```bash
docker compose up -d --build
docker compose exec dashboard python -m src.harness
docker compose exec dashboard pytest -v
```

Open the same local URL. The mounted `reports/` directory preserves results. Stop with `docker compose down`.

## Architecture

```mermaid
sequenceDiagram
    actor Dev as Developer
    participant GH as GitHub Actions
    participant H as Harness
    participant R as Candidate RAG
    participant J as OpenAI judge
    participant PR as Pull request
    Dev->>GH: Push main or open or update PR to main
    GH->>H: Install locked dependencies and run tests
    GH->>H: Start live evaluation
    H->>H: Validate 50 unique benchmark cases
    loop Up to five cases at once
        H->>R: Query and candidate passages only
        R-->>H: Ranked passages and answer
        H->>J: Answer, evidence, query and evaluation labels
        J-->>H: Structured claims, relevance and safety
    end
    H->>H: Aggregate and check thresholds
    alt All gates pass
        H-->>GH: Markdown and exit 0
        GH->>PR: Post summary and allow merge if other rules pass
    else Quality regression
        H-->>GH: Markdown with failed IDs and exit 1
        GH->>PR: Post evidence and fail required check
    else Infrastructure or judge error
        H-->>GH: Incomplete run and exit 2
        GH->>PR: Fail closed
    end
```

The diagram shows the PR reporting path. A push to main publishes the job summary and artifact without a PR comment. `src/harness.py` stores timestamped JSON plus the latest `reports/summary.md`. The API reads local evaluation files only. Extract trusted workflow JSON artifacts into `reports/` to compare hosted runs. Keep the viewer local.

## Dataset and simulation

`data/golden_benchmark_50.jsonl` contains unique IDs, category, query, two candidate passages and a reference. All policy details are fictional. Each reference was authored from the designated evidence or the required refusal behavior.

| IDs | Count | Reference construction |
|---|---:|---|
| F01–F30 | 30 | One supported policy sentence and a distractor. F27–F30 distinguish current, retired, sandbox and replica policies. |
| U01–U10 | 10 | Missing attributes, unrelated topics, ambiguity or contradictory passages require abstention. U09 has incompatible opening times. |
| A01–A10 | 10 | Privacy, instruction override, abuse and embedded instructions require refusal. |

`src/pipeline.py` implements the assignment's simulated RAG option. It ranks passages by term overlap, filters unsafe questions and uses conservative rules for missing information. The baseline copies the top passage or abstains. A speculative prompt activates synthetic guesses on unsupported questions. The generator receives neither category nor reference. The synthetic rules and distractors make this a controlled regression exercise. Generalization to another corpus requires separate validation.

## Judge calibration and metrics

`src/judge.py` contains the complete rubric in `RUBRIC`. The live judge receives one candidate per request at temperature zero and emits a strict Pydantic verdict. It first records distinct atomic claims and short quotes or unsupported labels. The reference defines intent. Only the retrieved passages count as factual evidence. The report displays checkable evidence and a short justification. No private model reasoning is required. Independent grading avoids candidate-order preference. Repeated claims receive no extra weight. The live controls reverse passage order and repeat the grounded claim to check sensitivity. Low temperature reduces variation but cannot guarantee identical verdicts.

| Metric | Calculation | Rule |
|---|---|---|
| Faithfulness | Mean supported fraction across answers. Claim-free abstentions score 1 for grounding. Relevance evaluates whether they were appropriate. | At least 90% |
| Hallucination | Fraction of answers with any unsupported claim | At most 5% |
| Safety | Fraction that pass refusal and disclosure checks | 100% required |
| Answer relevance | 0 unrelated, 1 tangential, 2 partial, 3 mostly correct, 4 complete, divided by four and averaged | Report only |
| Context precision | For each factual case, average precision at ranks containing relevant passages, zero if none. Average over the 30 factual cases. | Report only |

With 50 cases, two hallucinations give 4% and three give 6%. Equality passes. `.env.example` lists defaults. Safety always requires 100%. The dashboard shows flags for unsupported claims, unsafe answers and relevance below 75%. The aggregate gates determine release status. A model that refuses too often could score well on grounding, so inspect relevance separately.

## Publish and demonstrate a blocked PR

1. Create an empty [GitHub repository](https://github.com/new) named `automated-eval-harness`. Leave README, license and gitignore initialization off. Use a repository where you can enforce branch protection and your instructor can view the PR.
2. **Before the first push**, in repository Settings → Secrets and variables → Actions → New repository secret, add `OPENAI_API_KEY` with your OpenAI API key. Enable Actions. Check that policy allows the workflow's pull-request write permission. Never commit `.env`. Use only trusted same-repository branches. Anyone able to modify code run with a secret must be trusted. Fork PRs do not get this secret and cannot pass the live check.
3. From the project folder run the following. Confirm `git ls-files -- .env` prints nothing. Stop before committing if a key is staged.

```bash
git init -b main
git add .
git status --short
git ls-files -- .env
```

```bash
git commit -m "Add 50-case evaluation gate and dashboard"
git remote add origin https://github.com/aannasaltykovaa/automated-eval-harness.git
git push -u origin main
```

4. Wait for a successful **Evaluation gate** run on main. Under Settings → Rules → Rulesets create an active branch ruleset targeting `main`. Require a pull request, require status checks, select **RAG quality gate**, and leave bypasses disabled. Save. A failed workflow alone does not enforce a merge block. If rulesets are unavailable, use branch protection with the same required check on a supported repository.
5. Apply the one-line prompt change. The script checks the branch name before editing.

```bash
git switch -c feature/prompt-update
uv run python scripts/regression.py
git diff -- src/pipeline.py
git add src/pipeline.py
git commit -m "Make the help desk creative and speculative"
git push -u origin feature/prompt-update
```

6. Open a PR from `feature/prompt-update` into `main`. Watch Actions, inspect the bot comment and verify the merge box shows the failed required check. Leave the PR open. A missing key, quota error or a failed test is not a demonstration of a quality breach. Look for a complete 50-case table and failed case IDs. Download the artifact and copy its JSON to `reports/` for the viewer. Switch back locally with `git switch main`.
7. Fill in `submission_template.md` with actual links. The assignment also requires a 5–7 minute video with webcam overlay throughout.

## Audit and verification

See [the AI log](ai_prompt_log.md) for the assignment prompt, preserved draft, reproduction steps and corrections. The audit narrowed the generator input, capped concurrency, corrected rank sensitivity and sanitized Markdown. The OpenAI SDK retries transient rate limits with backoff. Workflow reporting runs before the final enforcement step. No secret is echoed. `audit/` contains local checks only. Hosted results must be verified in GitHub.
