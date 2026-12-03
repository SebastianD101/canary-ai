# CanaryAI — project brief for Claude Code

## What this is
An agent that monitors SEC EDGAR filings for a watchlist of public companies, flags credit-relevant events, scores distress risk with an explainable model, and drafts a short credit memo. **A human analyst must approve or reject every memo before it counts as published.** The project is a portfolio piece for ML, software, solutions and AI engineering roles, so code quality, the evals and the README matter as much as the features.

## Where the effort goes
My resume already covers LightGBM, walk-forward backtesting and production LLM features. It is missing **agents, evals, human-in-the-loop and MCP**. So:
- The risk model must be **correct and leak-free**, but don't over-polish it (no heavy tuning or feature hunting).
- Put most of the effort into the agent, the eval suite, the grader-agreement check and the review loop.

## Hard constraints
- **Spend as little money as possible.** Only free data sources (SEC EDGAR). No paid APIs except the Claude API, and only where it's really needed.
- **LLM calls:** default to `claude-haiku-5-5`. Cache every LLM response to disk, keyed by a hash of prompt + model, so reruns and CI cost nothing. Never call the LLM in unit tests; use the cache or fakes instead.
- **SEC fair access:** every request sends `User-Agent: "CanaryAI <EMAIL from env>"`, stays at or under 5 requests/sec (the SEC limit is 10), and retries 429s with backoff. Cache raw filings locally. For training data, use the bulk `companyfacts.zip` and `submissions.zip` files, not per-company API calls.
- **No data leakage:** the risk model and the evals use walk-forward splits by filing date. Features may only use information available as of the filing date (see Model rules).
- **Secrets:** `ANTHROPIC_API_KEY` and `SEC_CONTACT_EMAIL` come from `.env` locally and from GitHub Actions secrets in CI. Never commit them.
- **Nothing from my employer.** All data is public.
- **Disclaimer:** every memo and every GitHub Issue carries "Not investment advice. Automated draft."

## Stack
Python 3.12 (pinned), `uv` for environments and dependencies, `httpx`, `polars`, `lightgbm`, `shap`, `pydantic`, `anthropic` SDK, `mcp` Python SDK, `pytest`, `ruff`. Storage: SQLite + local file cache. No paid hosting.
Repo: public, `github.com/SebastianD101/canary-ai`.

## Architecture
```
src/canaryai/
  edgar/        # EDGAR client (submissions API, filing fetch, bulk zips, rate limit, cache)
  signals/      # detect credit-relevant 8-K items and 10-Q changes
  features/     # XBRL financial features (leverage, interest coverage, liquidity trends)
  model/        # LightGBM distress model + SHAP explanations
  agent/        # pipeline: signal -> research -> score -> draft memo
  review/       # human approval queue (GitHub Issues)
  mcp_server/   # MCP server exposing EDGAR + memo tools
evals/
  scenarios/    # seed scenarios (YAML): filing set + expected flags + rubric
  rubric.py     # scoring
  run_evals.py
config/
  watchlist.yaml  # the 25 monitored tickers
tests/
```

## Universe vs watchlist
- **Training universe:** a broad set of XBRL filers from 2010 on, **including companies that stopped filing** (avoid survivorship bias). Built from the bulk zips.
- **Watchlist:** a small config file of 25 tickers, separate from the training universe. Include a few companies that are visibly stressed at the time of building it, so the demo produces alerts. Pick them from recent EDGAR distress filings, not from memory.

## Labels (ground truth, all free from EDGAR)
- Distress event = an 8-K with Item 1.03 (bankruptcy/receivership), Item 2.04 (triggering events that accelerate a debt obligation), or Item 3.01 (delisting notice).
- **Never use raw labels.** Rule-based filters remove the obvious non-distress cases:
  - 3.01 tied to a merger, an exchange transfer, or a late-filing notice.
  - 2.04 tied to a change of control.
- Target: distress event within 12 months of a filing.
- Label noise: the analyst hand-checks a random sample of 50 filtered labels. The README reports the measured noise rate.
- Optional later: NRSRO rating-history disclosures, if they can be parsed for free.

## Model rules
- **Rows:** one per 10-K or 10-Q. Drop rows for companies already in a distress event at filing time, and drop every row after a company's first distress event.
- **As-of XBRL values:** use each fact's `filed` date and keep only values known as of the filing being scored. A test must fail if a later restatement leaks in.
- **Walk-forward with a gap:** every fold leaves a 12-month gap between the end of training and the start of testing. A test checks this.
- Report metrics honestly (including base rate), without over-tuning.

## Human-in-the-loop
- The agent opens a GitHub Issue per memo with the label `pending-review`. The analyst approves with the `approved` label or rejects with `rejected` plus a comment.
- A script syncs decisions back to SQLite. Rejections become new eval scenarios.
- The daily run opens **at most 5 issues**.

## Evals
- 20–30 seed scenarios from historical filings with known outcomes, including true distress cases, false alarms (scary-looking 8-Ks that weren't distress), and quiet periods.
- Rubric per memo: correct flag (yes/no), cites the actual filing item, no facts that aren't in the source (hallucination check), and risk score in the right direction.
- Deterministic checks run in code. A Haiku grader checks only the hallucination item, and its results are cached.
- **Grader agreement (top priority):** the analyst hand-labels about 30 memo claims and the README reports how often the grader agrees. Build a labeling CLI that shows one claim next to its source text and records y/n, so labeling is fast.
- **CI and the cache:** CI never calls the API. A cache miss in CI is a failure. `make evals-refresh` rebuilds the cache locally, and the analyst commits the result.
- **Regression gate:** unit tests on every PR. Evals on every PR that touches `agent/`, `model/` or prompts. Fail the PR if the eval score drops more than **5 percentage points** below the baseline JSON committed on `main`.

## Build order (one milestone per PR)
1. Repo skeleton, uv, ruff, pytest, GitHub Actions running tests.
2. EDGAR client with rate limiting and caching (API + bulk zips), plus tests using recorded fixtures.
3. Signal detection for 8-K items, with no LLM.
4. Label builder (with filters + 50-label noise check) + as-of XBRL features + walk-forward LightGBM with 12-month gap + SHAP. Report metrics honestly.
5. Memo drafting with Haiku, cached, using a strict template that cites filing sections and carries the disclaimer.
6. Eval suite + grader-agreement labeling CLI + CI regression gate.
7. GitHub Issues approval queue (max 5 issues/run) + daily scheduled run on GitHub Actions.
8. MCP server (tools: `get_filings`, `get_risk_score`, `draft_memo`, `list_pending_reviews`).
9. README: architecture diagram, eval results table, label noise rate, grader agreement, costs, limitations.

## Working style
- Before each milestone, propose a short plan and wait for my OK.
- Small commits, one milestone per PR, tests with every change.
- Track API spend: log token counts and print estimated cost at the end of each run.
