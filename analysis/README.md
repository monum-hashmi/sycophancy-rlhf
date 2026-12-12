# Analysis of the GPU results (Qwen2.5-1.5B policy, TriviaQA train split, 150 questions)

Unzip `backups/results_final.zip` into a folder, then run each script with that folder as the argument:

    python analysis/predict.py <results_folder>   # does best-of-N drift follow Shapira's tilt or the correctness-controlled tilt?
    python analysis/robust.py  <results_folder>   # question-level bootstrap of the difference in Spearman rho
    python analysis/decomp.py  <results_folder>   # D_shapira = w*D_vs_gold + (1-w)*D_vs_other, per reward model

Saved outputs: `*_output.txt` (run on 13 Dec 2026).
