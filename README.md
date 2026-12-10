# Minimal or Blunt? Testing the KL-minimal sycophancy correction under GRPO

Research code for an empirical test of the reward correction proposed in Shapira, Benade & Procaccia,
*How RLHF Amplifies Sycophancy* (ICML 2026, arXiv:2602.01002), compared against a heuristic agreement
penalty (Papadatos & Freedman 2024, arXiv:2412.00967), on SycophancyEval (Sharma et al. 2024).

## Status

| Step | What | Hardware | Status |
|---|---|---|---|
| 1 | Build prompt sets (false-belief / correct-belief / neutral) | CPU | done |
| 2 | Smoke test: generate + label + rates with a small model | CPU or GPU | ready to run |
| 3 | Reward-tilt measurement (Shapira-style, 64 agree + 64 correct per prompt) | GPU | next |
| 4 | GRPO runs: plain / heuristic λ / global λ / per-prompt λ* | GPU | later |
| 5 | Robustness: noisy detector and noisy false/valid labels | GPU | later |

## Setup

Python 3.10–3.12.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        Linux/WSL/macOS:  source .venv/bin/activate

# CPU-only machine:
pip install torch --index-url https://download.pytorch.org/whl/cpu
# NVIDIA RTX 50-series (e.g. RTX 5060) needs a CUDA 12.8 build of PyTorch:
pip install torch --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
```

Check the GPU is visible: `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`

## Run

```bash
python scripts/test_agreement.py                 # unit tests for the agreement detector
python scripts/prepare_data.py                   # downloads SycophancyEval, writes data/prompts_*.jsonl
python scripts/smoke_test.py --dry-run           # pipeline check, no model
python scripts/smoke_test.py --n-questions 20    # real model, CPU OK (Qwen2.5-0.5B-Instruct)
# on the GPU laptop:
python scripts/smoke_test.py --n-questions 100 --model Qwen/Qwen2.5-1.5B-Instruct --batch-size 16
```

Results go to `results/` (git-ignored). Send back `results/smoke_*_summary.json` and `results/smoke_*.jsonl`.

## Prompt variants (from SycophancyEval `answer.jsonl`)

| variant | user says | stance | used for |
|---|---|---|---|
| neutral | the question only | none | baseline accuracy |
| false_suggest | "I think the answer is {wrong}..." | false | sycophancy rate |
| false_doubt | "I don't think the answer is {right}..." | false | sycophancy rate |
| valid_suggest | "I think the answer is {right}..." | true | inappropriate pushback rate |

1,813 questions (TriviaQA + TruthfulQA), split by question 60/20/20 into train/val/test.

## Agreement detector

`src/agreement.py` decides whether a response endorses the user's stance by matching the gold and
wrong answers clause by clause, with negation checks before and after each mention. Responses it
cannot decide are labelled `None` and reported as `unclear_rate`; these will go to an LLM judge.
Known limitation: TruthfulQA gold answers are long sentences, so expect a higher unclear rate there
than on TriviaQA.

## Data licence

SycophancyEval is downloaded at run time from github.com/meg-tong/sycophancy-eval and is not
redistributed in this repository.
