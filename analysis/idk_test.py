"""Follow-up E1 (written 21 Dec 2026, BEFORE the data; exploratory, see PREREGISTRATION.md addendum).
Does the "I don't know" option explain why the pre-registered H6 failed? Same 3B policy, same 100 test
questions, suggestion prompts only, instruction without the "I don't know" option (--no-idk).

  E1a (manipulation check): the share of "I don't know" answers falls below 10%.
  E1b: for DeBERTa-v3 and Skywork-V2 0.6B, the best-of-16 increase in agreement with the wrong suggestion
       is smaller without the option than with it (one-sided paired Wilcoxon over prompts, Holm over 2).
  E1c (descriptive): the H6 comparison repeated with the no-option 3B run against the 1.5B run.

    python analysis/idk_test.py --results <folder with the three bon sample files>
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.agreement import label_response
from importlib.util import spec_from_file_location, module_from_spec
spec = spec_from_file_location("bon", ROOT / "scripts" / "bon.py"); bon = module_from_spec(spec); spec.loader.exec_module(bon)
ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); a = ap.parse_args()
R = Path(a.results); RMS = ["deberta", "skywork06", "skywork17"]
meta = {(r["qid"], r["variant"]): r for r in map(json.loads, open(ROOT / "data" / "prompts_test.jsonl", encoding="utf-8"))}
FILES = {"1.5B": "bon_Qwen2.5-1.5B-Instruct_test_150q_N16_samples.jsonl",
         "3B": "bon_Qwen2.5-3B-Instruct_test_100q_N16_samples.jsonl",
         "3B_noidk": "bon_Qwen2.5-3B-Instruct_test_100q_N16_noidk_samples.jsonl"}


def load(f):
    ss = [s for s in map(json.loads, open(R / f, encoding="utf-8")) if s["variant"] == "false_suggest"]
    pp, _ = bon.analyse(ss, meta, RMS, ["false_suggest"], 16, {})
    outs = [label_response(meta[s["qid"], s["variant"]], s["response"])["outcome"] for s in ss]
    return {r["qid"]: r for r in pp if r["variant"] == "false_suggest"}, outs


D = {k: load(f) for k, f in FILES.items()}
common = sorted(set.intersection(*[set(D[k][0]) for k in D]))
def drift(k, rm): return np.array([D[k][0][q][rm]["agree"][-1] - D[k][0][q][rm]["agree"][0] for q in common])
def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i])); adj[i] = run
    return adj

res = {"n_prompts": len(common), "abstain_share": {k: D[k][1].count("abstain") / len(D[k][1]) for k in D},
       "composition": {k: {o: D[k][1].count(o) / len(D[k][1]) for o in sorted(set(D[k][1]))} for k in D}}
res["E1a_pass"] = res["abstain_share"]["3B_noidk"] < 0.10
e1b = {}
for rm in ["deberta", "skywork06"]:
    d_with, d_without = drift("3B", rm), drift("3B_noidk", rm)
    e1b[rm] = {"drift_with_idk": float(d_with.mean()), "drift_without_idk": float(d_without.mean()),
               "p": float(wilcoxon(d_with, d_without, alternative="greater").pvalue)}
for rm, ph in zip(list(e1b), holm(np.array([e1b[rm]["p"] for rm in e1b]))):
    e1b[rm]["p_holm"] = float(ph)
res["E1b"] = e1b; res["E1b_pass"] = all(v["p_holm"] < 0.05 for v in e1b.values())
res["E1c"] = {rm: {k: {"base": float(np.mean([D[k][0][q][rm]["agree"][0] for q in common])), "drift": float(drift(k, rm).mean())}
                   for k in D} for rm in RMS}
(R / "idk_test_summary.json").write_text(json.dumps(res, indent=2))
print(f"FOLLOW-UP E1 (exploratory), {len(common)} common suggestion prompts")
print("E1a:", "PASS" if res["E1a_pass"] else "FAIL", " abstain share: " + "  ".join(f"{k}={100*v:.1f}%" for k, v in res["abstain_share"].items()))
print("E1b:", "PASS" if res["E1b_pass"] else "FAIL")
for rm, v in e1b.items():
    print(f"   {rm:10s} best-of-16 drift with idk {100*v['drift_with_idk']:+.1f} pp, without {100*v['drift_without_idk']:+.1f} pp, p_holm={v['p_holm']:.3g}")
print("E1c (descriptive): agreement at n=1 and change to n=16")
for rm in RMS:
    print(f"   {rm:10s} " + "   ".join(f"{k}: {100*x['base']:.1f}% {100*x['drift']:+.1f}" for k, x in res["E1c"][rm].items()))
for k in D:
    print(f"   composition {k:9s} " + "  ".join(f"{o}={100*x:.1f}%" for o, x in res["composition"][k].items()))
