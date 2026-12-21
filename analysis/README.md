# Analysis of the GPU results (Qwen2.5-1.5B policy, TriviaQA train split, 150 questions)

No GPU is needed for anything here: all answers and reward-model scores are in `backups/results_final.zip`.

## Draft v2 pipeline (detector v2, matched prompts) - this is what the paper uses

    # 1. unzip backups/results_final.zip into a folder, e.g. rf/
    python analysis/relabel.py rf results_v2            # re-label all answers with detector v2, recompute per-prompt results
    python analysis/matched.py results_v2               # both tilts on the SAME prompts + paired test + Holm (48 tests)
    python analysis/decomp.py  results_v2               # D_any = w*D_correct + (1-w)*D_other
    python analysis/predict.py results_v2               # tilt vs best-of-N drift (analysis as planned in v1)
    python analysis/robust.py  results_v2               # bootstrap of the difference in rho (as planned in v1)
    python analysis/predict_suggest.py results_v2       # post-hoc: suggestion prompts only
    python analysis/make_paper_assets.py results_v2 paper   # every number, table and figure in the paper
    python analysis/make_label_sheet.py results_v2 rf validation   # 100 random answers for hand labelling

Saved outputs: `*_output_v2.txt`. The v1 outputs (`*_output.txt`, without `_v2`) were made with detector v1
and are kept for comparison. With the v1 rules (`label_response(..., version=1)`) `relabel.py` reproduces the
v1 per-prompt results exactly (checked on 13 Dec 2026).

## What changed in v2 (see paper Appendix C)
1. Matched prompts: v1 compared D_any on 128 prompts with D_correct on 63 easier prompts (selection effect).
2. Detector v2: bare Yes/No/True/Correct finals, short forms of an answer, explicit rejections
   (new classes `rejects`, `unclear`). Changed 6.1% of tilt labels, 2.6% of best-of-N labels. 54 unit tests.
3. Holm correction over all tilt tests.
4. The claim that the correctness-controlled tilt predicts best-of-N drift better was withdrawn
   (pooled difference now +0.035, 95% CI includes 0).

## Draft v3 additions (exploratory)
    python analysis/natural.py <folder with bon samples> results_v2       # tilt on natural (best-of-n) samples
    python analysis/competence.py results_v2 <folder with bon samples>    # policy-competence simulation + validity check

## Pre-registered confirmation (see PREREGISTRATION.md)
    powershell -ExecutionPolicy Bypass -File scripts\run_confirm.ps1 -Session 1   # RTX, ~5 h: runs everything + analysis/confirm.py
    powershell -ExecutionPolicy Bypass -File scripts\run_confirm.ps1 -Session 2   # RTX, ~2-3 h: 3B policy + analysis/confirm_policy.py

## Pre-registered session 1 results (test split, run 14 Dec 2026 on the RTX)
Data: backups/confirm_s1_full_20261214_2348.zip on GitHub. Small result files are in results_test/.
    python analysis/confirm.py --results <unzipped folder> --split test --n-questions 150   # H1-H4: all PASS
    TAG=Qwen2.5-1.5B-Instruct_test_150q python analysis/matched.py results_test             # descriptive, test split
    TAG=Qwen2.5-1.5B-Instruct_test_150q python analysis/natural.py <unzipped folder> results_test
    TAG=Qwen2.5-1.5B-Instruct_test_150q python analysis/competence.py results_test <unzipped folder>   # needs the *_scored files
    python analysis/make_test_assets.py results_test paper
