# Team workplan — GSB FAR-Trans Final, 12–16 December 2026

**Submission deadline: Wednesday, 16 December 2026, 09:00 MSK.** Defence: 16 December, according to slot. Internal freeze target: Tuesday, 15 December, 20:00 MSK. Team credit must identify exactly who did what, with commit IDs / files / run artifacts. One submission per team.

## Member 1 — Data/evaluation/integration lead (Mikhail)

- Own `official/` protocol (433 IDs, cutoff 2021-09-01, 60-day labels) and `scripts/build_contexts.py` / `scripts/score_dev.py`.
- Verify original source CSV checksums, four original classical results and official reference `latest_buy=0.5017324973355878`.
- Maintain common branch and merge requests; protect pre-cutoff rule and fixed candidates.
- Receive GPU-produced `predictions.csv` and generation log from Member 2; verify full coverage and exact scorer output.
- Submit correct 4330-row final CSV, precise commit hash, linked paper, PaperReview token/link.

**Current result:** 458-person development cohort; four classical methods reproduced; fixed recency score 0.5098451534 on development. Official 433-person recency control passes and scores 0.5017324973.

## Member 2 — LLM/GPU experiments lead

- Ask instructor to confirm GSB SSH/Tailscale account access. Use only the account explicitly authorized by the instructor for this team.
- Test local Qwen3-1.7B checkpoint with a single inference; log model revision, GPU, torch/transformers versions.
- Run 5-user pilot, inspect JSON validity and wall-clock time; then **two full 458-user dev runs** with identical candidate IDs, model, decoding: BUY-only and BUY/SELL.
- Use separate output directories and retain raw responses, fallback counts, prompt SHA256 and generation times.
- After Member 1 and 3 review development evidence, run **one frozen** 433-user final method; return CSV + SHA256 + run manifest.

**Deliverables:** `outputs/dev/qwen_buy/`, `outputs/dev/qwen_buy_sell/`, `outputs/official/chosen/`, exact inference commands and total generation seconds. Never claim a model run from a prepare-only prompt export.

## Member 3 — Research, evidence, AI review and defence lead

- Draft research question, closest prior work, contribution, controls and experimental validity.
- Own results table and **at least three traceable failure cases**, showing source context, candidate presence, raw LLM response and scored ranking.
- Independently verify one calculation of nDCG@10, one fixed-candidate matched comparison, input timestamp safety and a reranker fallback.
- Write short paper and acknowledge each member's exact contributions with commit hashes and run commands.
- Submit one paper to PaperReview.ai, Target Venue **Other – Recommender Systems Workshop**, and embed *the resulting official review link/token* in final PDF. Don't invent the token, submit before final deadline.
- Build 10-minute defence slot (including Q&A), make each member able to answer their area.

## Integration gates

| Due (MSK) | Must exist | Owner |
|---|---|---|
| Dec 12 | Working source dataset, dev cohort, official scorer, shared Git branch | 1 |
| Dec 13 | Model smoke, full dev BUY and BUY/SELL, reproducible logs | 2 |
| Dec 14 | Matched comparison + SELL ablation, case analysis, frozen final 433 | 1+2+3 |
| Dec 15 (20:00) | Paper/PaperReview link, reproducible commit, evaluator result, slides | All |
| Dec 16 (09:00) | Submitted final package | 1 |

## Critical risk decisions

- A LLM result worse than recency is **not** grounds to rewrite the research question or secretly change candidates. Report the negative result and the limits honestly.
- If GPU access fails, preserve a meaningful classical benchmark and truthful partial paper; don't pretend inference occurred.
- Provided Encoder baseline is NOT a matched counterfactual for a recency-candidate Ranker: keep it in reference table but don't claim causal prompt benefit from it.
- Source data and passwords never go into the public GitHub repository; source dataset is available separately under its own licence.
