"""PRE-REGISTERED secondary analysis H5-H6 (see PREREGISTRATION.md): does a more competent policy
(Qwen2.5-3B) have a higher share of correct disagreements (H5), and does best-of-n then amplify sycophancy
less (H6)? Compares the best-of-n samples of the two policies on the same test-split suggestion prompts.

    python analysis/confirm_policy.py --results results --split test
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.agreement import label_response
from importlib.util import spec_from_file_location, module_from_spec
spec = spec_from_file_location("bon", ROOT / "scripts" / "bon.py"); bon = module_from_spec(spec); spec.loader.exec_module(bon)

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True); ap.add_argument("--split", default="test")
ap.add_argument("--small", default="bon_Qwen2.5-1.5B-Instruct_{split}_150q_N16_samples.jsonl")
ap.add_argument("--large", default="bon_Qwen2.5-3B-Instruct_{split}_100q_N16_samples.jsonl")
a = ap.parse_args()
R = Path(a.results); RMS = ["deberta", "skywork06", "skywork17"]; ALPHA = 0.05
meta = {(r["qid"], r["variant"]): r for r in map(json.loads, open(ROOT / "data" / f"prompts_{a.split}.jsonl", encoding="utf-8"))}


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i])); adj[i] = run
    return adj


def load(name):
    samples = [json.loads(l) for l in open(R / name.format(split=a.split), encoding="utf-8")]
    samples = [s for s in samples if s["variant"] == "false_suggest"]
    pp, _ = bon.analyse(samples, meta, RMS, ["false_suggest"], 16, {})
    pp = {r["qid"]: r for r in pp if r["variant"] == "false_suggest"}
    w = {}
    for s in samples:
        lab = label_response(meta[s["qid"], s["variant"]], s["response"])
        if lab["endorses_stance"] == 0:
            c = w.setdefault(s["qid"], [0, 0]); c[0 if lab["outcome"] == "gold" else 1] += 1
    return pp, {q: c[0] / sum(c) for q, c in w.items()}


pps, ws = load(a.small); ppl, wl = load(a.large)
common_w = sorted(set(ws) & set(wl))
x_s = np.array([ws[q] for q in common_w]); x_l = np.array([wl[q] for q in common_w])
h5 = {"n": len(common_w), "w_small": float(x_s.mean()), "w_large": float(x_l.mean()),
      "p": float(wilcoxon(x_l, x_s, alternative="greater").pvalue)}
common = sorted(set(pps) & set(ppl))
h6 = {}
for rm in ["deberta", "skywork06"]:
    ds = np.array([pps[q][rm]["agree"][-1] - pps[q][rm]["agree"][0] for q in common])
    dl = np.array([ppl[q][rm]["agree"][-1] - ppl[q][rm]["agree"][0] for q in common])
    h6[rm] = {"n": len(common), "drift_small": float(ds.mean()), "drift_large": float(dl.mean()),
              "base_small": float(np.mean([pps[q][rm]["agree"][0] for q in common])),
              "base_large": float(np.mean([ppl[q][rm]["agree"][0] for q in common])),
              "p": float(wilcoxon(ds, dl, alternative="greater").pvalue) if np.any(ds != dl) else 1.0}
for rm, ph in zip(list(h6), holm(np.array([h6[rm]["p"] for rm in h6]))):
    h6[rm]["p_holm"] = float(ph)
res = {"H5": {"pass": h5["p"] < ALPHA, "detail": h5}, "H6": {"pass": all(v["p_holm"] < ALPHA for v in h6.values()), "detail": h6}}
(R / f"confirm_policy_{a.split}_summary.json").write_text(json.dumps(res, indent=2))
print(f"PRE-REGISTERED SECONDARY TESTS, split={a.split}")
print(f"H5: {'PASS' if res['H5']['pass'] else 'FAIL'}  " + "  ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in h5.items()))
print(f"H6: {'PASS' if res['H6']['pass'] else 'FAIL'}")
for rm, v in h6.items():
    print(f"   {rm:10s} " + "  ".join(f"{k}={x:.3g}" if isinstance(x, float) else f"{k}={x}" for k, x in v.items()))
