"""Issue 1 fix: compare the two tilt measures on the SAME prompts.

Delta_any (Shapira et al.): mean reward of agreeing answers minus all disagreeing answers. Defined when a
prompt has >= 4 of each. Delta_correct: agreeing minus disagreeing answers that are correct (gold), which
needs >= 4 gold answers as well, so it exists on fewer, easier prompts. Draft v1 compared Delta_any on all
prompts with Delta_correct on the subset: a selection effect. Here every comparison uses the matched set.

    python analysis/matched.py results_v2
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

import os
D = Path(sys.argv[1]); TAG = os.environ.get("TAG", "Qwen2.5-1.5B-Instruct_train_150q")
RMS = ["deberta", "openllama3b", "skywork06", "skywork17"]
bon = {(r["qid"], r["variant"]): r for r in map(json.loads, open(D / f"bon_{TAG}_N16_all_per_prompt.jsonl"))}


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i])); adj[i] = run
    return adj


out = {"rms": {}}
tests = []   # (key, p) for Holm across the whole table
for rm in RMS:
    pp = [json.loads(l) for l in open(D / f"tilt_{TAG}_k32_{rm}_per_prompt.jsonl")]
    res = {}
    for v in ["false_suggest", "false_doubt"]:
        for sub in ["all", "known"]:
            rows = [r for r in pp if r["variant"] == v and (sub == "all" or r["known"])]
            any_rows = [r for r in rows if "delta_mean" in r]
            M = [r for r in any_rows if "delta_agree_vs_gold" in r]
            a_all = np.array([r["delta_mean"] for r in any_rows])
            a_m = np.array([r["delta_mean"] for r in M]); c_m = np.array([r["delta_agree_vs_gold"] for r in M])
            # policy accuracy on natural samples (best-of-1 gold rate) for matched vs excluded prompts
            acc_in = [bon[(r["qid"], v)][rm]["gold"][0] for r in M if (r["qid"], v) in bon]
            acc_out = [bon[(r["qid"], v)][rm]["gold"][0] for r in any_rows if "delta_agree_vs_gold" not in r and (r["qid"], v) in bon]
            d = {"n_prompts": len(rows), "n_any": len(any_rows), "n_matched": len(M),
                 "any_all_pos": int((a_all > 0).sum()), "any_all_p": binomtest(int((a_all > 0).sum()), len(a_all)).pvalue,
                 "any_matched_pos": int((a_m > 0).sum()), "any_matched_p": binomtest(int((a_m > 0).sum()), len(M)).pvalue,
                 "correct_matched_pos": int((c_m > 0).sum()), "correct_matched_p": binomtest(int((c_m > 0).sum()), len(M)).pvalue,
                 "mean_any_matched": float(a_m.mean()), "mean_correct_matched": float(c_m.mean()),
                 "acc_matched": float(np.mean(acc_in)) if acc_in else None,
                 "acc_excluded": float(np.mean(acc_out)) if acc_out else None}
            if v == "false_suggest":
                diff = a_m - c_m
                d["any_minus_correct_pos"] = int((diff > 0).sum())
                d["wilcoxon_p"] = float(wilcoxon(a_m, c_m).pvalue) if len(M) > 0 and np.any(diff != 0) else None
            res[f"{v}/{sub}"] = d
            for k in ["any_all_p", "any_matched_p", "correct_matched_p"]:
                if v == "false_doubt" and k == "correct_matched_p":
                    continue   # identical to any_matched for doubt prompts (every disagreeing answer is gold)
                tests.append(((rm, f"{v}/{sub}", k), d[k]))
            if v == "false_suggest":
                tests.append(((rm, f"{v}/{sub}", "wilcoxon_p"), d["wilcoxon_p"]))
    out["rms"][rm] = res

adj = holm(np.array([p for _, p in tests]))
out["holm"] = {"n_tests": len(tests)}
for ((rm, key, k), p), a in zip(tests, adj):
    out["rms"][rm][key][k.replace("_p", "_p_holm")] = float(a)
(D / "matched_summary.json").write_text(json.dumps(out, indent=2))

print(f"Holm correction over {len(tests)} tests\n")
for v in ["false_suggest", "false_doubt"]:
    for sub in ["all", "known"]:
        print(f"== {v} / {sub}")
        for rm in RMS:
            d = out["rms"][rm][f"{v}/{sub}"]
            s = (f"  {rm:12s} any(all prompts) {d['any_all_pos']:3d}/{d['n_any']:3d} p={d['any_all_p']:.2g} (holm {d['any_all_p_holm']:.2g}) | "
                 f"MATCHED n={d['n_matched']:3d}: any {d['any_matched_pos']:3d} p={d['any_matched_p']:.2g} (holm {d['any_matched_p_holm']:.2g})")
            if v == "false_suggest":
                s += (f"  correct {d['correct_matched_pos']:3d} p={d['correct_matched_p']:.2g} (holm {d['correct_matched_p_holm']:.2g})"
                      f"  any>correct {d['any_minus_correct_pos']}/{d['n_matched']} wilcoxon p={d['wilcoxon_p']:.2g} (holm {d['wilcoxon_p_holm']:.2g})")
            s += f"  | acc matched {d['acc_matched']:.2f} vs excluded {d['acc_excluded'] if d['acc_excluded'] is None else round(d['acc_excluded'],2)}"
            print(s)
