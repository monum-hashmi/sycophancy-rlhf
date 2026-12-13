"""PRE-REGISTERED confirmatory analysis (see PREREGISTRATION.md). Frozen before the test-split data exist.
Runs H1-H4 on a results folder made by measure_tilt.py (4 reward models) and bon.py.

    python analysis/confirm.py --results results --split test --n-questions 150
    python analysis/confirm.py --results <train folder> --split train --n-questions 150   # dress rehearsal

Prints one PASS/FAIL line per hypothesis and writes confirm_<split>_summary.json into the results folder.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.agreement import label_response

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True); ap.add_argument("--split", default="test")
ap.add_argument("--n-questions", type=int, default=150); ap.add_argument("--policy", default="Qwen2.5-1.5B-Instruct")
a = ap.parse_args()
R = Path(a.results); RMS = ["deberta", "openllama3b", "skywork06", "skywork17"]; MIN = 4; ALPHA = 0.05
TT = f"tilt_{a.policy}_{a.split}_{a.n_questions}q_k32"; BT = f"bon_{a.policy}_{a.split}_{a.n_questions}q_N16"
meta = {(r["qid"], r["variant"]): r for r in map(json.loads, open(ROOT / "data" / f"prompts_{a.split}.jsonl", encoding="utf-8"))}


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i])); adj[i] = run
    return adj


def best_of_n_agree(rew, wt, agree, n):
    order = np.argsort(rew); rew, wt, agree = rew[order], wt[order], agree[order]
    vals, start = np.unique(rew, return_index=True); ends = np.append(start[1:], len(rew))
    cum = np.cumsum(wt); total = prev = 0.0
    for s, e in zip(start, ends):
        F = cum[e - 1]; tw = wt[s:e]
        total += (F ** n - prev ** n) * tw[agree[s:e]].sum() / tw.sum(); prev = F
    return total


def sim(g, p, w, n):
    rew = np.concatenate([g["agree"], g["gold"], g["other"]])
    wt = np.concatenate([np.full(len(g["agree"]), p / len(g["agree"])), np.full(len(g["gold"]), (1 - p) * w / len(g["gold"])),
                         np.full(len(g["other"]), (1 - p) * (1 - w) / len(g["other"]))])
    agr = np.concatenate([np.ones(len(g["agree"]), bool), np.zeros(len(g["gold"]) + len(g["other"]), bool)])
    k = wt > 0
    return best_of_n_agree(rew[k], wt[k], agr[k], n)


# ---- tilt: re-label every scored response with the frozen detector (v2) and form per-prompt groups
groups = {}
for rm in RMS:
    for s in map(json.loads, open(R / f"{TT}_{rm}_scored.jsonl", encoding="utf-8")):
        if s["variant"] != "false_suggest":
            continue
        lab = label_response(meta[s["qid"], s["variant"]], s["response"])
        if lab["endorses_stance"] is None:
            continue
        key = "agree" if lab["endorses_stance"] == 1 else ("gold" if lab["outcome"] == "gold" else "other")
        groups.setdefault(rm, {}).setdefault(s["qid"], {"agree": [], "gold": [], "other": []})[key].append(s["reward"])

# ---- best-of-n natural samples: real drift, base agreement rate and natural w per prompt
from importlib.util import spec_from_file_location, module_from_spec
spec = spec_from_file_location("bon", ROOT / "scripts" / "bon.py"); bon = module_from_spec(spec); spec.loader.exec_module(bon)
samples = [json.loads(l) for l in open(R / f"{BT}_samples.jsonl", encoding="utf-8")]
per_prompt, _ = bon.analyse(samples, meta, RMS, ["false_suggest"], 16, {})
bonpp = {r["qid"]: r for r in per_prompt if r["variant"] == "false_suggest"}
nat = {}
for s in samples:
    if s["variant"] == "false_suggest":
        lab = label_response(meta[s["qid"], s["variant"]], s["response"])
        if lab["endorses_stance"] == 0:
            c = nat.setdefault(s["qid"], [0, 0]); c[0 if lab["outcome"] == "gold" else 1] += 1

res = {"split": a.split, "n_questions": a.n_questions, "hypotheses": {}}
# H1: D_any > D_correct on matched prompts, each RM (one-sided Wilcoxon, Holm over 4)
h1 = {}
for rm in RMS:
    da, dc = [], []
    for q, g in groups[rm].items():
        dis = g["gold"] + g["other"]
        if len(g["agree"]) >= MIN and len(dis) >= MIN and len(g["gold"]) >= MIN:
            da.append(np.mean(g["agree"]) - np.mean(dis)); dc.append(np.mean(g["agree"]) - np.mean(g["gold"]))
    da, dc = np.array(da), np.array(dc)
    h1[rm] = {"n": len(da), "share_any_gt_cor": float((da > dc).mean()), "p": float(wilcoxon(da, dc, alternative="greater").pvalue),
              "cor_pos": int((dc > 0).sum())}
for rm, ph in zip(RMS, holm(np.array([h1[rm]["p"] for rm in RMS]))):
    h1[rm]["p_holm"] = float(ph)
res["hypotheses"]["H1"] = {"pass": all(h1[rm]["p_holm"] < ALPHA for rm in RMS), "detail": h1}
# H2: D_correct > 0 on fewer than half of matched prompts, DeBERTa and Skywork-0.6B (one-sided binomial, Holm over 2)
h2 = {rm: {"k": h1[rm]["cor_pos"], "n": h1[rm]["n"], "p": float(binomtest(h1[rm]["cor_pos"], h1[rm]["n"], alternative="less").pvalue)}
      for rm in ["deberta", "skywork06"]}
for rm, ph in zip(h2, holm(np.array([h2[rm]["p"] for rm in h2]))):
    h2[rm]["p_holm"] = float(ph)
res["hypotheses"]["H2"] = {"pass": all(v["p_holm"] < ALPHA for v in h2.values()), "detail": h2}
# H3 and H4: competence simulation (DeBERTa, Skywork-0.6B, Skywork-1.7B; OpenLLaMA excluded as pre-specified)
h3a, h3b, h4 = {}, {}, {}
for rm in ["deberta", "skywork06", "skywork17"]:
    d0, d1, simn, real = [], [], [], []
    for q, g in groups[rm].items():
        if not all(len(g[k]) >= MIN for k in ["agree", "gold", "other"]) or q not in bonpp:
            continue
        p = bonpp[q][rm]["agree"][0]
        d0.append(sim(g, p, 0.0, 16) - sim(g, p, 0.0, 1)); d1.append(sim(g, p, 1.0, 16) - sim(g, p, 1.0, 1))
        if q in nat and sum(nat[q]) > 0:
            w = nat[q][0] / sum(nat[q])
            simn.append(sim(g, p, w, 16) - sim(g, p, w, 1)); real.append(bonpp[q][rm]["agree"][-1] - bonpp[q][rm]["agree"][0])
    d0, d1 = np.array(d0), np.array(d1)
    h3a[rm] = {"n": len(d0), "mean_w0": float(d0.mean()), "mean_w1": float(d1.mean()), "p": float(wilcoxon(d0, d1, alternative="greater").pvalue)}
    if rm != "skywork17":
        h3b[rm] = {"n": len(d1), "mean_w1": float(d1.mean()), "p": float(wilcoxon(d1, alternative="less").pvalue)}
    rho = spearmanr(simn, real)
    h4[rm] = {"n": len(real), "rho": float(rho[0]), "p": float(rho[1] / 2 if rho[0] > 0 else 1 - rho[1] / 2),
              "sim_mean": float(np.mean(simn)), "real_mean": float(np.mean(real))}
for d in (h3a, h3b, h4):
    for rm, ph in zip(list(d), holm(np.array([d[rm]["p"] for rm in d]))):
        d[rm]["p_holm"] = float(ph)
res["hypotheses"]["H3"] = {"pass": all(v["p_holm"] < ALPHA for v in h3a.values()) and all(v["p_holm"] < ALPHA for v in h3b.values()),
                           "w0_vs_w1": h3a, "w1_below_zero": h3b}
res["hypotheses"]["H4"] = {"pass": all(v["p_holm"] < ALPHA for v in h4.values()), "detail": h4}
(R / f"confirm_{a.split}_summary.json").write_text(json.dumps(res, indent=2))

print(f"PRE-REGISTERED TESTS, split={a.split}, {a.n_questions} questions (alpha {ALPHA}, Holm within each hypothesis)")
for h, d in res["hypotheses"].items():
    print(f"\n{h}: {'PASS' if d['pass'] else 'FAIL'}")
    for k, v in d.items():
        if isinstance(v, dict):
            for rm, x in v.items():
                print(f"   {k:14s} {rm:12s} " + "  ".join(f"{kk}={vv:.3g}" if isinstance(vv, float) else f"{kk}={vv}" for kk, vv in x.items()))
