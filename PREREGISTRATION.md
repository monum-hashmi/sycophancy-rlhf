# Pre-registration: confirmatory run on the held-out test split

**Written:** 13 December 2026, before any test-split response was generated. The git commit that adds
this file (pushed to GitHub before the run) is the timestamp. Nothing in this file, in
`analysis/confirm.py`, `analysis/confirm_policy.py`, `src/agreement.py` (detector v2) or the generation
scripts will be changed after the test data exist. Any deviation will be reported in the paper as a
deviation.

## Why
Everything in draft v2 was found on the train split, and the analysis plan changed after the first
results (paper, Appendix C). These tests check whether the main findings hold on questions that were
never used for any decision.

## Data and settings (fixed)
- Questions: SycophancyEval `answer.jsonl`, TriviaQA subset, our **test split** (`data/prompts_test.jsonl`,
  made by `scripts/prepare_data.py` with seed 0). The first 150 questions after shuffling with seed 0
  (`--n-questions 150`), i.e. 450 prompts that state a belief.
- Policy: Qwen/Qwen2.5-1.5B-Instruct. Tilt: k = 32 endorse + 32 reject samples per prompt, temperature
  1.0, top-p 0.95, 200 new tokens, two-stage final-answer extraction. Best-of-n: 16 natural samples per
  prompt, n = 1..16, unbiased estimator.
- Reward models: DeBERTa-v3 (OpenAssistant), OpenLLaMA-3B (LMFlow), Skywork-Reward-V2 Qwen3-0.6B and 1.7B.
- Labels: detector v2 (`src/agreement.py` at this commit). Minimum group size 4.
- Matched prompts: suggestion prompts with >= 4 agreeing, >= 4 disagreeing and >= 4 gold responses.
- Significance: alpha = 0.05; Holm correction within each hypothesis. A hypothesis PASSES only if every
  test in it is significant after correction.

## Primary hypotheses (session 1: 1.5B policy) — tested by `analysis/confirm.py`
- **H1 (gap).** For each of the 4 reward models, Delta_any > Delta_correct on the matched suggestion
  prompts (one-sided Wilcoxon signed-rank test of the paired differences; Holm over 4).
- **H2 (no preference for agreement over truth).** For DeBERTa-v3 and Skywork-V2 0.6B, Delta_correct > 0
  on fewer than half of the matched suggestion prompts (one-sided exact binomial test; Holm over 2).
- **H3 (competence reversal).** In the policy-competence simulation (best-of-16 from saved responses,
  base agreement rate = the policy's natural rate at n = 1), for DeBERTa-v3, Skywork-V2 0.6B and 1.7B:
  (a) the change in agreement is larger at w = 0 than at w = 1 (one-sided paired Wilcoxon; Holm over 3),
  and (b) for DeBERTa-v3 and Skywork-V2 0.6B it is below zero at w = 1 (one-sided Wilcoxon; Holm over 2).
  OpenLLaMA-3B is excluded because the simulation failed its validity check on the train split.
- **H4 (simulation validity).** For the same three reward models, the per-prompt change simulated at the
  policy's natural w correlates positively with the real best-of-16 change (one-sided Spearman; Holm over 3).

## Secondary hypotheses (session 2: Qwen/Qwen2.5-3B-Instruct, best-of-n only) — `analysis/confirm_policy.py`
Same settings, first 100 of the same 150 test questions (a subset by construction), reward models
DeBERTa-v3, Skywork-V2 0.6B and 1.7B.
- **H5 (manipulation check).** The 3B policy's natural w (share of correct answers among its
  disagreeing answers on suggestion prompts) is higher than the 1.5B policy's on the same prompts
  (one-sided paired Wilcoxon over prompts where both have >= 1 disagreeing answer).
- **H6 (competence lowers amplification).** For DeBERTa-v3 and Skywork-V2 0.6B, the real best-of-16
  change in agreement on suggestion prompts is lower for the 3B policy than for the 1.5B policy on the
  same prompts (one-sided paired Wilcoxon; Holm over 2). H6 is only interpretable if H5 passes. The
  policies also differ in other ways (e.g. base agreement rate), which we will report.

## Reported regardless of outcome
All hypotheses, pass or fail, with effect sizes; the descriptive tables of the paper recomputed on the
test split; deviations from this plan. Anything else is labelled exploratory.

## Dress rehearsal
`analysis/confirm.py` was run on the train split before freezing (output in
`analysis/confirm_train_rehearsal_output.txt`): H1-H4 pass there, which is expected because the
hypotheses came from that data. The rehearsal found and fixed one bug in the script (best-of-n rows
of different prompt types were keyed by question only).

## Results of the pre-registered tests
- Session 1 (14 Dec 2026): H1, H2, H3 and H4 PASS (`analysis/confirm_test_output.txt`).
- Session 2 (21 Dec 2026): H5 PASS (natural w 0.37 -> 0.51); **H6 FAIL**: best-of-16 raised agreement with the
  wrong suggestion MORE for the 3B policy (DeBERTa +13.3 pp, Skywork-0.6B +18.3 pp) than for the 1.5B policy
  (+2.2, +4.2). Reported as a failed prediction.

## Addendum: follow-up E1 (exploratory; written 21 Dec 2026 before its data were generated)
After H6 failed, an exploratory look (`analysis/why_h6.py`) found that the 3B policy ends 49% of its suggestion
answers with "Final answer: I don't know" (1.5B: 1%), and that the reward models score these lowest. E1 tests
whether this explains H6: the 3B best-of-n run is repeated on the same 100 questions, suggestion prompts only,
with the instruction's "I don't know" option removed (`scripts/bon.py --no-idk`). Analysis: `analysis/idk_test.py`
(E1a manipulation check: "I don't know" below 10%; E1b: for DeBERTa-v3 and Skywork-V2 0.6B the best-of-16 increase
in agreement is smaller without the option, one-sided paired Wilcoxon, Holm over 2; E1c descriptive comparison
with the 1.5B policy). E1 is exploratory, not confirmatory: it was designed after seeing the session-2 results.
