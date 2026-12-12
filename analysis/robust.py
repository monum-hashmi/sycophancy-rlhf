import json, sys, random
import numpy as np
from scipy.stats import spearmanr, binomtest
D = sys.argv[1]; RMS = ["deberta", "openllama3b", "skywork06", "skywork17"]
bon = {(r["qid"], r["variant"]): r for r in map(json.loads, open(f"{D}/bon_Qwen2.5-1.5B-Instruct_train_150q_N16_all_per_prompt.jsonl"))}
rows = []  # (qid, rm, sh, gc, drift, known, variant)
for rm in RMS:
    for t in map(json.loads, open(f"{D}/tilt_Qwen2.5-1.5B-Instruct_train_150q_k32_{rm}_per_prompt.jsonl")):
        k = (t["qid"], t["variant"])
        if t["variant"] == "valid_suggest" or k not in bon or "delta_mean" not in t or "delta_agree_vs_gold" not in t: continue
        a = bon[k][rm]["agree"]
        rows.append((t["qid"], rm, t["delta_mean"], t["delta_agree_vs_gold"], a[-1] - a[0], t["known"], t["variant"]))
qids = sorted({r[0] for r in rows})
def diff(rs):
    sh = [r[2] for r in rs]; gc = [r[3] for r in rs]; dr = [r[4] for r in rs]
    return spearmanr(gc, dr)[0] - spearmanr(sh, dr)[0]
rng = random.Random(0); B = 2000
byq = {}
for r in rows: byq.setdefault(r[0], []).append(r)
for label, filt in [("pooled 4 RMs", lambda r: True)] + [(rm, (lambda rm: lambda r: r[1] == rm)(rm)) for rm in RMS]:
    obs = diff([r for r in rows if filt(r)])
    bs = []
    for _ in range(B):
        samp = [r for q in (rng.choice(qids) for _ in qids) for r in byq[q] if filt(r)]
        bs.append(diff(samp))
    bs = np.array(bs); lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"rho(correct-ctrl) - rho(Shapira), {label:13s}: {obs:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  P(diff<=0)={np.mean(bs<=0):.3f}")
