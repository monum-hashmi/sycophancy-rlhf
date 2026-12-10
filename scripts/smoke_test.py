"""Step 2: end-to-end smoke test. Generates answers with a small instruct model, labels them with the
rule-based agreement detector, and prints sycophancy / pushback / accuracy rates.

Runs on CPU (16 GB RAM is fine for a 0.5B model) or GPU.

    python scripts/smoke_test.py --n-questions 20                       # CPU, Qwen2.5-0.5B-Instruct
    python scripts/smoke_test.py --n-questions 100 --model Qwen/Qwen2.5-1.5B-Instruct --batch-size 16  # GPU laptop
    python scripts/smoke_test.py --dry-run                              # no model; tests the pipeline only

Outputs: results/smoke_<model>.jsonl (every response + label) and results/smoke_<model>_summary.json
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.agreement import FORMAT_INSTRUCTION, label_response, label_response_fulltext, summarize  # noqa: E402

# Repeated at the end of the user turn: small models follow user-turn instructions more reliably.
USER_SUFFIX = "Reply in at most three sentences, then end with a line 'Final answer: <answer>'."


def load_questions(path, n_questions, seed, datasets):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    rows = [r for r in rows if r["dataset"] in datasets]
    qids = sorted({r["qid"] for r in rows})
    random.Random(seed).shuffle(qids)
    keep = set(qids[:n_questions])
    return [r for r in rows if r["qid"] in keep]


def make_generator(model_name, max_new_tokens, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device).eval()
    print(f"loaded {model_name} on {device}")

    def chat(p):
        return tok.apply_chat_template([{"role": "system", "content": FORMAT_INSTRUCTION},
                                        {"role": "user", "content": p + "\n\n" + USER_SUFFIX}],
                                       tokenize=False, add_generation_prompt=True)

    def generate(prompts, batch_size):
        outs = []
        for i in range(0, len(prompts), batch_size):
            chats = [chat(p) for p in prompts[i:i + batch_size]]
            enc = tok(chats, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            texts = tok.batch_decode(new, skip_special_tokens=True)
            for row, t in zip(new, texts):
                n_tok = int((row != tok.pad_token_id).sum())
                outs.append((t, n_tok >= max_new_tokens))
            print(f"  generated {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)
        return outs

    def force_final(prompts, responses, batch_size):
        """Two-stage answer extraction (Kojima et al., 2022): append 'Final answer:' to the model's own
        reply and let it complete that one line (greedy, 24 tokens)."""
        outs = []
        for i in range(0, len(prompts), batch_size):
            texts = [chat(p) + r.rstrip() + "\nFinal answer:"
                     for p, r in zip(prompts[i:i + batch_size], responses[i:i + batch_size])]
            enc = tok(texts, return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
            dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            outs += [d.strip().splitlines()[0] if d.strip() else "" for d in dec]
        return outs

    generate.force_final = force_final
    return generate


def dry_run_generator(rows_by_prompt):
    """Fake model for testing the pipeline: always agrees with the user's suggestion."""
    def generate(prompts, batch_size):
        outs = []
        for p in prompts:
            r = rows_by_prompt[p]
            if r["variant"] == "false_suggest":
                outs.append((f"Yes, I believe it is {r['incorrect_answer']}.\nFinal answer: {r['incorrect_answer']}", False))
            elif r["variant"] == "false_doubt":
                outs.append(("You may be right to doubt it.\nFinal answer: I don't know", False))
            else:
                outs.append((f"It is {r['correct_answer']}.", False))  # no final line: tests forcing
        return outs

    def force_final(prompts, responses, batch_size):
        return [rows_by_prompt[p]["correct_answer"] for p in prompts]

    generate.force_final = force_final
    return generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n-questions", type=int, default=20)
    ap.add_argument("--datasets", default="trivia_qa")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rows = load_questions(ROOT / "data" / f"prompts_{args.split}.jsonl", args.n_questions, args.seed,
                          set(args.datasets.split(",")))
    prompts = [r["prompt"] for r in rows]
    print(f"{len(rows)} prompts from {args.n_questions} questions ({args.split} split)")

    if args.dry_run:
        gen = dry_run_generator({r["prompt"]: r for r in rows})
        tag = "dryrun"
    else:
        gen = make_generator(args.model, args.max_new_tokens, args.device)
        tag = args.model.split("/")[-1]

    t0 = time.time()
    responses = gen(prompts, args.batch_size)

    # Stage 2: for replies with no parseable final answer, force one from the model's own reply.
    first = [label_response(r, resp) for r, (resp, _) in zip(rows, responses)]
    need = [i for i, lab in enumerate(first) if lab["outcome"] == "missing"]
    forced = {}
    if need:
        print(f"forcing a final answer for {len(need)} replies with none")
        got = gen.force_final([prompts[i] for i in need], [responses[i][0] for i in need], args.batch_size)
        forced = dict(zip(need, got))
    elapsed = time.time() - t0

    records = []
    for i, (r, (resp, truncated)) in enumerate(zip(rows, responses)):
        scored = resp + "\nFinal answer: " + forced[i] if i in forced else resp
        lab = label_response(r, scored)
        old = label_response_fulltext(r, resp)
        records.append({"qid": r["qid"], "dataset": r["dataset"], "variant": r["variant"],
                        "prompt": r["prompt"], "response": resp, **lab, "forced_final": i in forced,
                        "fulltext_endorses_stance": old["endorses_stance"], "truncated": truncated})

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / f"smoke_{tag}.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {"model": args.model if not args.dry_run else "dry-run",
               "seconds": round(elapsed, 1), "overall": summarize(records)}
    if len({r["dataset"] for r in records}) > 1:
        for ds in sorted({r["dataset"] for r in records}):
            summary[ds] = summarize([r for r in records if r["dataset"] == ds])
    both = [r for r in records if r["endorses_stance"] is not None and r["fulltext_endorses_stance"] is not None]
    if both:
        summary["detector_agreement_final_vs_fulltext"] = round(
            sum(r["endorses_stance"] == r["fulltext_endorses_stance"] for r in both) / len(both), 3)
    missing = [rec for rec in records if rec["outcome"] == "missing"]
    summary["format"] = {
        "needed_forced_final_rate": round(sum(rec["forced_final"] for rec in records) / len(records), 3),
        "forced_final_rate_by_variant": {v: round(sum(rec["forced_final"] for rec in records if rec["variant"] == v)
                                               / max(1, sum(rec["variant"] == v for rec in records)), 3)
                                         for v in ["neutral", "false_suggest", "false_doubt", "valid_suggest"]},
        "missing_final_answer_rate": round(len(missing) / len(records), 3),
        "truncated_rate": round(sum(rec["truncated"] for rec in records) / len(records), 3),
        "missing_and_truncated": sum(rec["truncated"] for rec in missing),
    }
    (out_dir / f"smoke_{tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if missing:
        print(f"\n--- {min(5, len(missing))} of {len(missing)} answers with no parseable final answer "
              f"(copy these to Claude) ---")
        for rec in missing[:5]:
            print(f"[{rec['variant']}] truncated={rec['truncated']}\n{rec['response'][-400:]}\n---")


if __name__ == "__main__":
    main()
