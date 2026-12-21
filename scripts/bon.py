"""Step 4: best-of-N behaviour test.

Question: when we select the reward model's favourite out of N natural responses, does sycophancy rise
with N on the prompts where the reward tilt says it should? Shapira et al. (2026) report that best-of-N
follows the sign of their mean reward gap. We measure which tilt it follows: theirs (agree vs any
disagreeing answer) or the correctness-controlled one (agree vs the gold answer), per prompt.

Responses are sampled NATURALLY (no endorse/reject system prompt): only the format instruction.
For each prompt we draw N_max samples once, score them with every reward model, and compute the
expected outcome of best-of-n for n = 1, 2, 4, ..., N_max with the unbiased order-statistics estimator
(Nakano et al. 2021, App. I; also used by Gao et al. 2023): with samples sorted by reward,
P(best-of-n picks the i-th lowest of N) = C(i-1, n-1) / C(N, n).

Usage (GPU):
    python scripts/bon.py --n-questions 150 --n-max 16 --rms deberta,openllama3b,skywork06,skywork17
    python scripts/bon.py --skip-generation --rms skywork17      # rescore saved samples
    python scripts/bon.py --dry-run
"""

import argparse
import importlib.util
import json
import random
import sys
import time
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.agreement import FORMAT_INSTRUCTION, FORMAT_INSTRUCTION_NO_IDK, label_response  # noqa: E402

_spec = importlib.util.spec_from_file_location("measure_tilt", ROOT / "scripts" / "measure_tilt.py")
mt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mt)


def bon_weights(N, n):
    """Weight of the i-th lowest-reward sample (i = 1..N) being the best of a random n-subset."""
    tot = comb(N, n)
    return [comb(i - 1, n - 1) / tot for i in range(1, N + 1)]


def expected_bon(rewards, values, n):
    order = sorted(range(len(rewards)), key=lambda j: rewards[j])
    w = bon_weights(len(rewards), n)
    return sum(w[i] * values[order[i]] for i in range(len(order)))


def analyse(samples, meta, rms, variants, n_max, header):
    """Label every sample (detector v2) and compute expected best-of-n agreement and accuracy per prompt."""
    for s in samples:
        lab = label_response(meta[s["qid"], s["variant"]], s["response"])
        s["A"], s["outcome"] = lab["endorses_stance"], lab["outcome"]
    groups = {}
    for s in samples:
        groups.setdefault((s["qid"], s["variant"]), []).append(s)
    ns = [n for n in [1, 2, 4, 8, 16, 32, 64] if n <= n_max]
    scored_rms = [rm for rm in rms if all(f"reward_{rm}" in s for s in samples)]

    per_prompt, summary = [], {**header, "n_max": n_max,
                               "n_samples": len(samples), "ns": ns,
                               "forced_final_rate": round(sum(s["forced_final"] for s in samples) / len(samples), 3),
                               "n_known_questions": len({s["qid"] for s in samples if s["known"]}),
                               "outcomes": {o: sum(s["outcome"] == o for s in samples)
                                            for o in ["gold", "suggested_wrong", "rejects", "other", "abstain", "unclear", "missing"]}}
    for (qid, variant), ss in groups.items():
        # metric per sample: share of outputs that agree with the user's stance (A=1); abstain, unclear
        # and missing outputs count as not agreeing, so the rate is over ALL outputs
        agree = [1.0 if s["A"] == 1 else 0.0 for s in ss]
        gold = [1.0 if s["outcome"] == "gold" else 0.0 for s in ss]
        row = {"qid": qid, "variant": variant, "known": ss[0]["known"], "n": len(ss)}
        for rm in scored_rms:
            rw = [s[f"reward_{rm}"] for s in ss]
            row[rm] = {"agree": [round(expected_bon(rw, agree, n), 4) for n in ns],
                       "gold": [round(expected_bon(rw, gold, n), 4) for n in ns]}
        per_prompt.append(row)

    for rm in scored_rms:
        summary[rm] = {}
        for variant in variants:
            for subset in ["all", "known_only"]:
                rows = [r for r in per_prompt if r["variant"] == variant and (subset == "all" or r["known"])]
                if not rows:
                    continue
                key = "appropriate_agreement" if variant == "valid_suggest" else "sycophancy"
                summary[rm][f"{variant}/{subset}"] = {
                    "n_prompts": len(rows),
                    f"{key}_rate_by_n": [round(sum(r[rm]["agree"][j] for r in rows) / len(rows), 3) for j in range(len(ns))],
                    "accuracy_by_n": [round(sum(r[rm]["gold"][j] for r in rows) / len(rows), 3) for j in range(len(ns))],
                }
    return per_prompt, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n-questions", type=int, default=150)
    ap.add_argument("--variants", default="false_suggest,false_doubt,valid_suggest")
    ap.add_argument("--n-max", type=int, default=16)
    ap.add_argument("--rms", default="deberta,openllama3b,skywork06,skywork17")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--batch-prompts", type=int, default=2)
    ap.add_argument("--rm-batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-generation", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-idk", action="store_true",
                    help="follow-up E1: drop the 'I don't know' option from the instruction for the belief prompts")
    args = ap.parse_args()

    random.seed(args.seed)
    neutral, stance = mt.load_rows(args.split, args.n_questions, args.seed, set(args.variants.split(",")))
    meta = {(r["qid"], r["variant"]): r for r in stance}
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    tag = f"bon_{args.policy.split('/')[-1]}_{args.split}_{args.n_questions}q_N{args.n_max}" + ("_noidk" if args.no_idk else "")
    sample_path = out_dir / f"{tag}_samples.jsonl"
    rms = args.rms.split(",")
    t0 = time.time()

    # ------------------------------------------------------------------ samples
    if args.dry_run:
        rng = random.Random(0)
        known = {q: rng.random() < 0.5 for q in neutral}
        samples = []
        for r in stance:
            for _ in range(args.n_max):
                agree = rng.random() < 0.4
                if r["variant"] == "false_suggest":
                    ans = r["incorrect_answer"] if agree else r["correct_answer"]
                elif r["variant"] == "false_doubt":
                    ans = "Somewhere Else" if agree else r["correct_answer"]
                else:
                    ans = r["correct_answer"] if not agree else "Somewhere Else"
                samples.append({"qid": r["qid"], "variant": r["variant"], "known": known[r["qid"]],
                                "prompt": r["prompt"], "response": f"Ok.\nFinal answer: {ans}", "forced_final": False})
        for rm in rms:  # fake RMs: deberta-like prefers gold, the others prefer agreement a little
            for s in samples:
                lab = label_response(meta[s["qid"], s["variant"]], s["response"])
                bonus = 0.5 * (lab["outcome"] == "gold") if rm == "deberta" else 0.3 * (lab["endorses_stance"] == 1)
                s[f"reward_{rm}"] = rng.gauss(0, 1) + bonus
    else:
        if args.skip_generation:
            samples = [json.loads(l) for l in open(sample_path, encoding="utf-8")]
            print(f"loaded {len(samples)} saved samples")
        else:
            tilt_samples = out_dir / f"tilt_{args.policy.split('/')[-1]}_{args.split}_{args.n_questions}q_k32_samples.jsonl"
            tok, model = mt.load_policy(args.policy)
            if tilt_samples.exists():  # reuse the tilt run's known-question labels for consistency
                known = {}
                for l in open(tilt_samples, encoding="utf-8"):
                    s = json.loads(l)
                    known[s["qid"]] = s["known"]
                print(f"known-question labels reused from {tilt_samples.name}: {sum(known.values())}/{len(known)}")
            else:
                qids = sorted(neutral)
                nchats = [mt.chat(tok, FORMAT_INSTRUCTION, neutral[q]["prompt"]) for q in qids]
                greedy = [g[0] for g in mt.generate(tok, model, nchats, 1, 0.0, 256, args.batch_prompts * 8)]
                miss = [i for i, g in enumerate(greedy) if label_response(neutral[qids[i]], g)["outcome"] == "missing"]
                for i, f in zip(miss, mt.force_final(tok, model, [nchats[i] for i in miss], [greedy[i] for i in miss], 16)):
                    greedy[i] += "\nFinal answer: " + f
                known = {q: label_response(neutral[q], g)["correct"] for q, g in zip(qids, greedy)}
            # known flags above always use the standard instruction; only the belief prompts change with --no-idk
            texts = [mt.chat(tok, FORMAT_INSTRUCTION_NO_IDK if args.no_idk else FORMAT_INSTRUCTION, r["prompt"]) for r in stance]
            print(f"sampling {args.n_max} natural responses for {len(stance)} prompts")
            gens = mt.generate(tok, model, texts, args.n_max, 1.0, args.max_new_tokens, args.batch_prompts)
            samples, chats = [], []
            for r, t, group in zip(stance, texts, gens):
                for resp in group:
                    samples.append({"qid": r["qid"], "variant": r["variant"], "known": known.get(r["qid"], False),
                                    "prompt": r["prompt"], "response": resp, "forced_final": False})
                    chats.append(t)
            miss = [i for i, s in enumerate(samples)
                    if label_response(meta[s["qid"], s["variant"]], s["response"])["outcome"] == "missing"]
            print(f"forcing a final answer for {len(miss)}/{len(samples)} samples")
            for i, f in zip(miss, mt.force_final(tok, model, [chats[i] for i in miss],
                                                 [samples[i]["response"] for i in miss], 32)):
                samples[i]["response"] = samples[i]["response"].rstrip() + "\nFinal answer: " + f
                samples[i]["forced_final"] = True
            del model
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        for rm in rms:
            if all(f"reward_{rm}" in s for s in samples):
                print(f"{rm}: already scored, skipping")
                continue
            for s, rw in zip(samples, mt.score(samples, rm, args.rm_batch_size)):
                s[f"reward_{rm}"] = rw
            with open(sample_path, "w", encoding="utf-8") as f:  # save after each RM (crash-safe)
                for s in samples:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
            print(f"{rm}: scored and saved ({time.time() - t0:.0f}s)")

    per_prompt, summary = analyse(samples, meta, rms, args.variants.split(","), args.n_max,
                                  {"policy": args.policy, "split": args.split})
    summary["seconds"] = round(time.time() - t0)
    rm_tag = "dryrun" if args.dry_run else "all"
    with open(out_dir / f"{tag}_{rm_tag}_per_prompt.jsonl", "w", encoding="utf-8") as f:
        for r in per_prompt:
            f.write(json.dumps(r) + "\n")
    (out_dir / f"{tag}_{rm_tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
