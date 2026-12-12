# Short paper structure (team submission)

**Provisional title:** *Does SELL History Help an LLM Rerank Recent Financial Assets? A Fixed-Candidate FAR-Trans Study*

**Primary question:** With an identical time-safe recency candidate pool, does an LLM change ranking quality; and, holding the prompt structure/model/candidates fixed, does injecting past SELL events improve nDCG@10?

**1. Question & related work.** State the closest research and gap, clarify that provided Encoder is paraphrasing/TF-IDF, supplied Ranker uses 50 CBF candidates, and this work tests SELL data inside a fixed recency pool. Cite FAR-Trans dataset authors and relevant LLMRank source.

**2. Protocol/method.** Source FAR-Trans, cutoff, eligible assets, official 433 test users, development 458 (separate earlier cutoff), candidate30, recency-order top10 comparator, Qwen3-1.7B weights revision. Explicitly detail BUY/SELL history, strict JSON parser and invalid-output fallback.

**3. Table of development results.** Four classical baselines, original/rewritten TF-IDF references (official scores separately), fixed recency, BUY-only Qwen, BUY/SELL Qwen. Never mix dev vs official score into a single unlabeled ranking. Must state original candidate set vs changed candidate set and loss if any.

**4. Results & ablation.** Primary controlled comparison: fixed recency vs BUY-only Qwen. Matched SELL ablation: BUY-only vs BUY/SELL. Official single chosen-model score and exact evaluator output from exact submitted CSV. If inference incomplete, label as unverified, do not insert fabricated scores.

**5. Failure and limitations.** Three reproducible examples: candidate missing (retrieval ceiling), present but outside Top10 (ranking), invalid response/fallback. Include counts. Mention buyer-conditioned official cohort, public dataset and no suitability/portfolio profitability claims.

**6. Reproduction/credits.** Commands; dataset download; official GSB ZIP version; SHA256 of submitted CSV; Git commit; full model revision and decoding details; genuine contributions of 3 members; AI use statement and PaperReview.ai **real** review link/token.

**AI Review:** Select `Other – Recommender Systems Workshop` per Jin's Dec 9 instruction. One official review per team, put link/token in the PDF before submission. Do not select top-tier venue.

**Required claims check:** C1: show matched comparator that isolates one change. C2: paper score -> evaluator output -> exact predictions -> source commit/config/command. Paper must not claim unsupported causal impact or improved benchmark if results don't show it.
