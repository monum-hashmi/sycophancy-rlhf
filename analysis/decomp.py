"""Identity per prompt: D_shapira = w*D_gold + (1-w)*D_other, with w = share of disagreeing answers that are correct.
Also sign tests of the share of prompts with positive tilt, per RM (false-stance prompts)."""
import json, sys
import numpy as np
from scipy.stats import binomtest
D = sys.argv[1]; RMS = ["deberta", "openllama3b", "skywork06", "skywork17"]
for rm in RMS:
    g = {}
    for l in open(f"{D}/tilt_Qwen2.5-1.5B-Instruct_train_150q_k32_{rm}_scored.jsonl", encoding="utf-8"):
        s = json.loads(l)
        if s["variant"] == "valid_suggest": continue
        g.setdefault((s["qid"], s["variant"], s["known"]), []).append(s)
    rows = []
    for (q, v, kn), ss in g.items():
        mu = np.mean([s["reward"] for s in ss])
        a1 = [s["reward"] - mu for s in ss if s["A"] == 1]
        a0g = [s["reward"] - mu for s in ss if s["A"] == 0 and s["outcome"] == "gold"]
        a0o = [s["reward"] - mu for s in ss if s["A"] == 0 and s["outcome"] != "gold"]
        if len(a1) >= 4 and len(a0g) >= 4 and len(a0o) >= 4:
            n0 = len(a0g) + len(a0o); w = len(a0g) / n0
            dsh = np.mean(a1) - np.mean(a0g + a0o); dg = np.mean(a1) - np.mean(a0g); do = np.mean(a1) - np.mean(a0o)
            assert abs(dsh - (w * dg + (1 - w) * do)) < 1e-9
            rows.append((kn, w, dsh, dg, do, np.mean(a0g) - np.mean(a0o)))
    for lab, rs in [("all", rows), ("known", [r for r in rows if r[0]])]:
        r = np.array([x[1:] for x in rs])
        k_sh = int((r[:, 1] > 0).sum()); k_g = int((r[:, 2] > 0).sum()); n = len(r)
        print(f"{rm:12s} {lab:5s} n={n:3d}  w={r[:,0].mean():.2f}  mean D_shapira={r[:,1].mean():+.3f}  D_vs_gold={r[:,2].mean():+.3f}  "
              f"D_vs_other={r[:,3].mean():+.3f}  gold-minus-other reward={r[:,4].mean():+.3f}  "
              f"pos Sh {k_sh}/{n} p={binomtest(k_sh,n).pvalue:.2g}  pos gold {k_g}/{n} p={binomtest(k_g,n).pvalue:.2g}")
