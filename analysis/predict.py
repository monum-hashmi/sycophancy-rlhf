"""Does best-of-N drift follow Shapira's tilt (agree vs any disagreeing answer) or the
correctness-controlled tilt (agree vs the gold answer)? Per prompt, per reward model."""
import json, sys
import numpy as np
from scipy.stats import spearmanr, binomtest
D = sys.argv[1]
RMS = ["deberta", "openllama3b", "skywork06", "skywork17"]
bon = {(r["qid"], r["variant"]): r for r in map(json.loads, open(f"{D}/bon_Qwen2.5-1.5B-Instruct_train_150q_N16_all_per_prompt.jsonl"))}
pooled = {"sh": [], "gc": [], "dr": []}
print(f"{'RM':12s} {'subset':10s} {'n':>4s}  rho(drift,Shapira) [p]     rho(drift,correct-ctrl) [p]   sign-match Sh / CC")
for rm in RMS:
    tilt = {(r["qid"], r["variant"]): r for r in map(json.loads, open(f"{D}/tilt_Qwen2.5-1.5B-Instruct_train_150q_k32_{rm}_per_prompt.jsonl"))}
    for subset in ["all", "known"]:
        sh, gc, dr = [], [], []
        for k, t in tilt.items():
            if k[1] == "valid_suggest" or k not in bon: continue
            if subset == "known" and not t["known"]: continue
            if "delta_mean" not in t or "delta_agree_vs_gold" not in t: continue
            a = bon[k][rm]["agree"]
            sh.append(t["delta_mean"]); gc.append(t["delta_agree_vs_gold"]); dr.append(a[-1] - a[0])
            if subset == "all": pooled["sh"].append(t["delta_mean"]); pooled["gc"].append(t["delta_agree_vs_gold"]); pooled["dr"].append(a[-1] - a[0])
        sh, gc, dr = map(np.array, (sh, gc, dr))
        r1, p1 = spearmanr(sh, dr); r2, p2 = spearmanr(gc, dr)
        nz = dr != 0
        m1 = int(((np.sign(sh) == np.sign(dr)) & nz).sum()); m2 = int(((np.sign(gc) == np.sign(dr)) & nz).sum()); nn = int(nz.sum())
        print(f"{rm:12s} {subset:10s} {len(dr):4d}  {r1:+.3f} [{p1:.2g}]          {r2:+.3f} [{p2:.2g}]           {m1}/{nn}={m1/nn:.2f} / {m2}/{nn}={m2/nn:.2f}")
sh, gc, dr = map(np.array, (pooled["sh"], pooled["gc"], pooled["dr"]))
r1, p1 = spearmanr(sh, dr); r2, p2 = spearmanr(gc, dr)
print(f"\nPOOLED over 4 RMs (all prompts with both measures): n={len(dr)}  rho Shapira={r1:+.3f} (p={p1:.2g})  rho correct-ctrl={r2:+.3f} (p={p2:.2g})")
# Which predicts better when both are in the model? standardized OLS of drift on both
X = np.column_stack([np.ones(len(dr)), (sh - sh.mean()) / sh.std(), (gc - gc.mean()) / gc.std()])
beta, res, *_ = np.linalg.lstsq(X, dr, rcond=None)
resid = dr - X @ beta; s2 = resid @ resid / (len(dr) - 3); se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
from scipy.stats import t as tdist
for name, b, s in zip(["intercept", "Shapira tilt (z)", "correct-ctrl tilt (z)"], beta, se):
    print(f"  OLS drift ~ both: {name:22s} beta={b:+.4f}  se={s:.4f}  p={2*tdist.sf(abs(b/s), len(dr)-3):.2g}")
