"""Post-hoc check (added in v2, labelled as such in the paper): the prediction comparison restricted to
suggestion prompts. On doubt prompts the two tilts are identical by construction (every disagreeing
answer is the gold answer), so including them dilutes the comparison. Same bootstrap as robust.py."""
import json, random, sys
import numpy as np
from scipy.stats import spearmanr
D = sys.argv[1]; TAG = "Qwen2.5-1.5B-Instruct_train_150q"; RMS = ["deberta", "openllama3b", "skywork06", "skywork17"]
bon = {(r["qid"], r["variant"]): r for r in map(json.loads, open(f"{D}/bon_{TAG}_N16_all_per_prompt.jsonl"))}
rows = []
for rm in RMS:
    for t in map(json.loads, open(f"{D}/tilt_{TAG}_k32_{rm}_per_prompt.jsonl")):
        k = (t["qid"], t["variant"])
        if t["variant"] != "false_suggest" or k not in bon or "delta_mean" not in t or "delta_agree_vs_gold" not in t: continue
        a = bon[k][rm]["agree"]
        rows.append((t["qid"], rm, t["delta_mean"], t["delta_agree_vs_gold"], a[-1] - a[0]))
qids = sorted({r[0] for r in rows}); byq = {}
for r in rows: byq.setdefault(r[0], []).append(r)
def rhos(rs):
    return spearmanr([r[2] for r in rs], [r[4] for r in rs])[0], spearmanr([r[3] for r in rs], [r[4] for r in rs])[0]
rng = random.Random(0)
for label, f in [("pooled 4 RMs", lambda r: True)] + [(rm, (lambda rm: lambda r: r[1] == rm)(rm)) for rm in RMS]:
    rs = [r for r in rows if f(r)]; s, c = rhos(rs); bs = []
    for _ in range(2000):
        samp = [r for q in (rng.choice(qids) for _ in qids) for r in byq[q] if f(r)]
        a, b = rhos(samp); bs.append(b - a)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"suggestion prompts, {label:13s} n={len(rs):3d}  rho any={s:+.3f}  rho correct={c:+.3f}  diff={c-s:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
