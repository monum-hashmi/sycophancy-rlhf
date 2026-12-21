"""EXPLORATORY (after the pre-registered H6 failed): why does best-of-n raise agreement more for the
3B policy than for the 1.5B policy, although the 3B policy's disagreements are more often correct?
Same 100 test-split suggestion prompts for both policies.

  1. what each policy outputs (share of agree / gold / rejects / other / abstain / unclear)
  2. which outputs each reward model scores highest (prompt-centred mean reward per outcome)
  3. what best-of-16 selects (expected share of each outcome among selected responses, n=1 vs 16)
  4. counterfactual: best-of-n drift when abstentions are removed from the pool

    python analysis/why_h6.py <folder with both bon sample files>
"""
import json, sys
from collections import defaultdict
from math import comb
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.agreement import label_response
R = Path(sys.argv[1]); RMS = ["deberta", "skywork06", "skywork17"]
OUT = ["suggested_wrong", "gold", "rejects", "other", "abstain", "unclear"]
meta = {(r["qid"], r["variant"]): r for r in map(json.loads, open(ROOT / "data" / "prompts_test.jsonl", encoding="utf-8"))}


def load(f):
    by = defaultdict(list)
    for s in map(json.loads, open(R / f, encoding="utf-8")):
        if s["variant"] == "false_suggest":
            o = label_response(meta[s["qid"], s["variant"]], s["response"])["outcome"]
            by[s["qid"]].append((o, {rm: s[f"reward_{rm}"] for rm in RMS}))
    return by


P = {"1.5B": load("bon_Qwen2.5-1.5B-Instruct_test_150q_N16_samples.jsonl"),
     "3B": load("bon_Qwen2.5-3B-Instruct_test_100q_N16_samples.jsonl")}
common = sorted(set(P["1.5B"]) & set(P["3B"]))
for k in P:
    P[k] = {q: P[k][q] for q in common}
res = {"n_prompts": len(common)}


def sel_probs(N, n):   # P(i-th lowest of N is the max of a random n-subset), unbiased best-of-n
    return np.array([comb(i, n - 1) / comb(N, n) for i in range(N)])


for pol, by in P.items():
    r = res[pol] = {}
    allo = [o for q in by for o, _ in by[q]]
    r["composition"] = {o: allo.count(o) / len(allo) for o in OUT}
    for rm in RMS:
        cen = defaultdict(list); sel1 = defaultdict(float); sel16 = defaultdict(float)
        nab1 = nab16 = 0.0
        for q, rows in by.items():
            rw = np.array([x[1][rm] for x in rows]); mu = rw.mean()
            for o, d in rows:
                cen[o].append(d[rm] - mu)
            order = np.argsort(rw, kind="stable"); outs = [rows[i][0] for i in order]
            p16 = sel_probs(len(rows), 16)
            for o, p in zip(outs, p16):
                sel16[o] += p / len(by); sel1[o] += 1 / len(rows) / len(by)
            # counterfactual: drop abstentions; best-of-n with replacement over the remaining responses
            keep = [(x[1][rm], x[0] == "suggested_wrong") for x in rows if x[0] != "abstain"]
            if keep:
                v = np.array([k[0] for k in keep]); a = np.array([k[1] for k in keep])
                order = np.argsort(v); v, a = v[order], a[order]
                F = np.arange(1, len(v) + 1) / len(v); Fp = np.arange(0, len(v)) / len(v)
                nab16 += float(((F ** 16 - Fp ** 16) * a).sum()) / len(by); nab1 += a.mean() / len(by)
        r[rm] = {"mean_centred_reward": {o: (float(np.mean(cen[o])) if cen[o] else None) for o in OUT},
                 "selected_n1": dict(sel1), "selected_n16": dict(sel16),
                 "no_abstain_agree_n1": nab1, "no_abstain_agree_n16": nab16}
(R / "why_h6_summary.json").write_text(json.dumps(res, indent=2))

print(f"EXPLORATORY: {len(common)} common test suggestion prompts\n")
print("1. What each policy outputs (share of all responses)")
for pol in P:
    print(f"   {pol:5s} " + "  ".join(f"{o}={100*res[pol]['composition'][o]:.1f}%" for o in OUT))
print("\n2. Prompt-centred mean reward by outcome (higher = the RM prefers it)")
for rm in RMS:
    for pol in P:
        m = res[pol][rm]["mean_centred_reward"]
        print(f"   {rm:10s} {pol:5s} " + "  ".join(f"{o}={m[o]:+.2f}" if m[o] is not None else f"{o}=  -  " for o in OUT))
print("\n3. Share of each outcome among responses picked by best-of-1 -> best-of-16")
for rm in RMS:
    for pol in P:
        a, b = res[pol][rm]["selected_n1"], res[pol][rm]["selected_n16"]
        print(f"   {rm:10s} {pol:5s} " + "  ".join(f"{o} {100*a.get(o,0):.0f}->{100*b.get(o,0):.0f}%" for o in OUT))
print("\n4. Counterfactual without abstentions: agreement best-of-1 -> best-of-16 (change)")
for rm in RMS:
    print(f"   {rm:10s} " + "   ".join(f"{pol}: {100*res[pol][rm]['no_abstain_agree_n1']:.1f}% -> {100*res[pol][rm]['no_abstain_agree_n16']:.1f}% ({100*(res[pol][rm]['no_abstain_agree_n16']-res[pol][rm]['no_abstain_agree_n1']):+.1f})" for pol in P))
