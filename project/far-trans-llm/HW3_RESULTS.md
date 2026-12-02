# HW3: BUY-only vs. BUY+SELL reranking

**BUY-only GPU smoke and full evaluation are pending.** This is the original
BUY-only *prompt* used in the matched Qwen3-0.6B setup, not the older
Qwen3-1.7B ranker result in `HW2_RESULTS.md`.

| Method | All users | Nonempty truth | nDCG@10 all | nDCG@10 nonempty | Fallbacks | Wall time |
|---|---:|---:|---:|---:|---:|---|
| Popularity | 100 | 11 | 0.0286 | 0.2599 | N/A | Shared baseline run |
| CBF | 100 | 11 | 0.0201 | 0.1827 | N/A | Shared baseline run |
| Latest Buy | 100 | 11 | 0.0277 | 0.2520 | N/A | Shared baseline run |
| Latest Buy or Sell | 100 | 11 | 0.0271 | 0.2464 | N/A | Shared baseline run |
| Initial CBF candidate order | 100 | 11 | 0.0201 | 0.1827 | N/A | Same saved CBF ranking |
| BUY-only LLM | — | — | Pending | Pending | — | Pending GPU run |
| BUY+SELL LLM | 100 | 11 | 0.0201 | 0.1827 | 28 | 624.06 s |

Empty truth (89 users) is scored zero in the all-user mean. The LLM mean
includes fallbacks. HW2 recorded **3.80 s** for the four baselines combined
(local); no individual baseline/control runtime was measured. BUY+SELL
used a Colab Tesla T4 with FP16, 95 fresh generations (598.50 s summed) and
five cache hits. The 624.06 s is observed wall time, not a cold-run benchmark.
Parser extraction repaired 60 responses; 72 users received a non-fallback
ranking. Archived BUY+SELL smoke: one valid generation, 11.59 s generation
time, 60.33 s wall time including setup/download.

## What changed in the prompt

- `buy_sell_ranker.py --history-mode buy-only` uses `ranker.build_prompt`.
  The starter builds history counts from pre-cutoff **Buy** rows only;
  `ranker.py` also filters recent events to eligible pre-cutoff **Buy** rows.
  The loader still reads both operations for baselines and selects the smoke
  user using a past BUY and SELL. Neither that selection rule nor the
  Buy-or-Sell baseline predictions are part of the BUY-only prompt.
- BUY+SELL adds one JSON field (up to 15 separate recent SELL events, date
  then ISIN, before cutoff) and an explanatory paragraph. The paragraph
  labels the BUY/SELL fields and cautions that SELL is not an automatic
  dislike. BUY-only omits both. That also changes prompt length; the study
  tests the saved SELL **prompt extension**, not transactions alone with
  framing and length held fixed.
- Compared all 100 prepared BUY-only prompts with archived BUY+SELL:
  deleting the extra field and paragraph leaves the same instructions and
  JSON values, including BUY counts, up to 15 recent buys, the most recent
  buy, as-of profile, and the same 50 original CBF candidates in order.

## Archive and split audit

`~/Downloads/hw2_buy_sell_results.zip` passed ZIP integrity checks. Its
full run has `predictions.csv` (6,000 ranked-item rows), `run_manifest.json`,
`experiment.json`, `metrics.json`, `per_user.json`, and prompt, generation,
final response and append-only response JSONL logs. The run manifest
includes all 28 failed responses and reasons. The ZIP also has smoke logs
and an HW2 comparison report; the saved baseline protocol and input data
are separate. The audit matched source hashes and frozen contexts, all
100 users in order, 767 eligible assets, and the 50 candidates in order for
every prompt. It independently recomputed all saved per-user and aggregate
scores. The archived smoke prompt matched full-run user index 1 (zero-based).

Past means strictly before **2021-06-01**. Truth is eligible BUYs in
**[2021-06-01, 2021-07-01)**, for offline grading and analysis only.
Duplicates and reconstructed initial positions are excluded as in HW2.
Full runs use `Qwen/Qwen3-0.6B` at
`c1899de289a04d12100db370d81485cdf75e47ca`, T4 FP16, greedy decoding,
thinking off, 512 new tokens and an 8192-token budget. Invalid output is
not regenerated; it falls back to the original CBF top ten.

## Measured failure analysis (BUY+SELL vs. initial CBF)

- 56 top tens changed (all had membership changes); 44 stayed identical,
  including all 28 fallbacks. Three of the 11 nonempty-truth users had
  different top tens, but **all 11 tied** CBF in per-user nDCG@10. No
  labelled user improved or worsened.
- Fallbacks: 14 wrong lengths or types, 10 ISINs outside the candidate set,
  four duplicate-ISIN outputs; six fallbacks had nonempty truth.
- The candidate retriever contained 6 of 18 eligible user–purchase pairs
  (6 of 11 labelled users had a candidate hit). The LLM top ten included
  5 of those 18 pairs (5 users), recommending 129 distinct assets out of
  767. One labelled user had a relevant candidate but no top-ten hit.
- `analyze_hw3.py` emits offline examples of hits, candidate misses,
  reranking misses, fallbacks and score changes when present. Its
  user-level JSON should stay private. The small labelled cohort and
  limited candidate recall constrain interpretation.

## Local checks and next step

From `project/far-trans-llm`:

```bash
python3 -m unittest -v
python3 -m unittest discover -s ../far-trans -p 'test_starter.py'
unzip -t "$HOME/Downloads/hw2_buy_sell_results.zip"
python3 compare_hw3.py --buy-sell-zip "$HOME/Downloads/hw2_buy_sell_results.zip"
python3 analyze_hw3.py --buy-sell-zip "$HOME/Downloads/hw2_buy_sell_results.zip" --examples 0
python3 run_hw3.py prepare-only --output-dir outputs/hw3_buy_only_prepared
python3 bundle_hw3.py --buy-sell-zip "$HOME/Downloads/hw2_buy_sell_results.zip"
unzip -tq outputs/hw3_colab_bundle.zip
```

33 LLM tests and 58 starter tests passed, including synthetic
artifact-contract checks for a wrong revision and reordered candidates.
The prepare-only command was run in a fresh temporary directory and
exported 100 prompts (`prepared_no_inference`, ~4 s); it did not score or
load a model. The archive comparison and failure analysis reproduced the
numbers above. The ZIP builder byte-checked 30 allowlisted files; no
credentials, model weights, caches, virtual environments, Git history or
unrelated archives are included. The builder requires a fresh ZIP path.
After extracting to a fresh directory, `compare_hw3.py --buy-sell-dir
outputs/hw2_buy_sell_full`, `run_hw3.py prepare-only`, and `analyze_hw3.py`
with that same `--buy-sell-dir` also passed using only bundled inputs.

Upload `outputs/hw3_colab_bundle.zip` and follow [COLAB_HW3.md](COLAB_HW3.md).
The T4 smoke, full inference and final paired comparison need Colab; no
Qwen inference was run locally for HW3. The audit reports observed
dependency drift from HW2 rather than assuming identical Colab software.
