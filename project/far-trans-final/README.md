# FAR-Trans GSB final — recency-anchored Qwen reranking

**Status (2026-12-12):** source, time-safe development protocol, and baseline evaluation implemented. **No Qwen GPU inference has been completed** in this repository yet; reported LLM improvements should not be assumed.

## Research question

*Does adding a pre-cutoff chronological SELL history to an otherwise identical Qwen3-1.7B ranker improve nDCG@10, while candidates, initial recency order, model and decoding remain fixed?*

We compare 30 fixed candidates per user, with (A) original most-recent-BUY ranking; (B) Qwen3-1.7B with past BUY transactions; (C) matched Qwen3-1.7B with BUY and SELL transactions. SELL is a transaction event, not an automatically negative preference. Four classical methods plus the original Encoder and Ranker serve as external baselines. Candidate-selection effects must not be interpreted as prompt effects.

## Reproducible protocol

- Development cutoff: **2021-06-01**, next 60 days as development truth; cohort size 458 in the verified run.
- Official cutoff: **2021-09-01**, next 60 days; 433 users in instructor GSB v2 package.
- Metric: mean nDCG@10, with zero for clients with no relevant future purchases, as defined by evaluator.
- Input features and LLM prompts include only events **before** their respective cutoff.
- Inference code validates exactly 10 distinct eligible ISINs; on malformed responses, it returns the original recency top 10 and logs the fallback.

## What is and is not committed

Tracked: our source under `scripts/`, tests under `tests/`, research methodology and team roles under `docs/`.

**Not tracked:** official GSB ZIP contents (including 433 user IDs and reference predictions), raw FAR-Trans data, generated per-user contexts/prompts, inference logs, checkpoints, SSH/Tailscale instructions, secrets, outputs. These stay local and must not be uploaded to a public fork. For reproducibility, obtain the approved official package and public FAR-Trans dataset separately.

## Local setup (Mac, Linux)

1. Download the course-provided `FAR_Trans_GSB_Final_433_v2.zip` locally. Install it **only on your computer** by running:

   ```bash
   python3 scripts/install_official.py ~/Downloads/FAR_Trans_GSB_Final_433_v2.zip
   ```

2. Download `FAR-Trans.zip` from <https://researchdata.gla.ac.uk/1658/> and extract to a local folder (not inside this tracked project). Set `FAR_DATA` to the folder containing `transactions.csv`, `asset_information.csv`, `customer_information.csv`, and `close_prices.csv`.

3. Run code/tests from the `project/far-trans-final` directory:

   ```bash
   python3 -m unittest discover -s tests -v
   python3 official/fkn_final_evaluate.py --data-dir "$FAR_DATA" \
       --predictions official/reference_metrics/predictions.csv --method latest_buy
   python3 scripts/build_contexts.py --mode dev --data-dir "$FAR_DATA" \
       --cutoff 2021-06-01 --horizon-days 60 --candidate-count 30 \
       --output-dir outputs/dev/contexts
   ```

4. Prepare matched development prompts using `scripts/build_contexts.py` and test `scripts/run_llm.py --prepare-only`; then perform a **real** Qwen GPU pilot and a full paired comparison. See `docs/PAPER_OUTLINE.md` and `docs/TEAM_DIVISION.md`. Complete commands are documented in the project working ZIP shared with the team (not uploaded publicly).

Official evaluation of a candidate submission requires **exactly 4330 rows** (433 users × 10 unique ISINs) with columns `method,user_id,rank,ISIN`:

```bash
python3 scripts/check_submission.py --predictions outputs/official/chosen/predictions.csv --users-file official/users.txt
python3 official/fkn_final_evaluate.py --data-dir "$FAR_DATA" --predictions outputs/official/chosen/predictions.csv
```

## Verified baseline scores (2026-12-12; no LLM inference)

| Method | Dev nDCG@10 (458 users) | Official reference nDCG@10 (433 users) |
|---|---:|---:|
| Popularity | 0.2851925684 | 0.216381 |
| CBF | 0.2315079990 | 0.191892 |
| Latest Buy | 0.5098451534 | 0.5017324973 |
| Latest Buy or Sell | 0.4909498629 | 0.487530 |

**Caution:** official reference metrics are reporting/validation references, not a held-out tuning set. Freeze the final method on the earlier development period. Do not claim LLM improvements before actual inference.

## Team collaboration

Use a feature branch inside a fork, e.g. `final-gsb-recency-qwen`, and have each of three members contribute commits/PRs. The instructor's upstream repo `dryjins/RecSys-LLMs` is not the destination for your push. See `docs/GITHUB_SETUP_RU.md` for copy-paste Mac instructions.
