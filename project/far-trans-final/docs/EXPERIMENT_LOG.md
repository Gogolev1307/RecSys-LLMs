# Verified local experiment log — 12 December 2026

All reported numbers below are **real observed classical runs**, using the user's public FAR-Trans source dataset with the official course package. This workspace has not run Qwen inference.

## Official validation

- Protocol: GSB v2, 433 users, cutoff 2021-09-01 and horizon 60 days.
- Source checksums: validated by official `fkn_final_evaluate.py`.
- 4,330-row exact Latest Buy recency predictions generated independently with `scripts/build_contexts.py --mode official`; valid unique eligible ISINs, 10 ranks per user.
- Official evaluator result: `ndcg_at_10=0.5017324973355878` (exact match to course reference).
- JSON evidence: `outputs/official/recency_official_report.json`.
- **This is a non-LLM baseline, not an experiment claiming model improvement.**

## Independent development window

- cutoff 2021-06-01; 60-day labels to 2021-07-30 inclusive.
- 458 dev users, chosen analogously to official buyer-conditioned rule **within development period only**, never with September/October labels. 30 candidates/user.
- Cohort labels used ONLY to define the development evaluation cohort, not in generated Qwen prompts.
- Full official student starter generated four classical methods on exactly the same 458 users, with these development nDCG@10:

| Method | Dev nDCG@10 |
|---|---:|
| Popularity | 0.2851925684 |
| CBF | 0.2315079990 |
| Latest Buy | 0.5098451534 |
| Latest Buy or Sell | 0.4909498629 |
| Fixed recency (our 30-candidate pool Top10) | 0.5098451534 |

- Dev candidate set has at least one future bought asset for 453/458 users (98.91%). Mean number of future bought items in candidate 30 is 4.03. A *label-informed oracle* ranks candidate-relevant items first and has nDCG ceiling 0.83497; this is **a diagnostic only**, never model input or benchmark submission.

### Still open

- No CUDA inference run; BUY and BUY/SELL treatment scores **unknown**.
- No valid PaperReview.ai token/link yet.
- No GitHub push or external submission has been performed here.

## Recency + Purchase Frequency
- Development cutoff: 2021-06-01
- Evaluation horizon: 60 days
- Users: 458
- Candidate count: 30
- Frequency weight: 2
- Latest Buy nDCG@10: 0.509845
- Recency + Frequency nDCG@10: 0.517660
- Relative improvement: +1.53%
- Status: development result, not independent final-test evidence.
