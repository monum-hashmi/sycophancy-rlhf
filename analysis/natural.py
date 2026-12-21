"""Tilt measured on the policy's NATURAL samples (the best-of-n samples: no endorse/reject system prompt).
This is the quantity in Shapira et al.'s theory and removes the system-prompt confound of the instructed
samples. Per prompt: Delta_any = mean r(agree) - mean r(all disagreeing); Delta_correct = mean r(agree) -
mean r(gold). Groups need >= MIN samples (16 samples per prompt, so MIN = 3).

    python analysis/natural.py <folder with bon samples> results_v2
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, wilcoxon, spearmanr

sys.path.insert(0, ".")
from src.agreement import label_response

S, R = Path(sys.argv[1]), Path(sys.argv[2])
TAG = __import__("os").environ.get("TAG", "Qwen2.5-1.5B-Instruct_train_150q"); RMS = ["deberta", "openllama3b", "skywork06", "skywork17"]; MIN = 3
meta = {(r["qid"], r["variant"]): r for r in map(json.loads, open(f"data/prompts_{TAG.split('_')[1]}.jsonl", encoding="utf-8"))}
groups = {}
for s in map(json.loads, open(S / f"bon_{TAG}_N16_samples.jsonl", encoding="utf-8")):
    if s["variant"] != "false_suggest":
        continue
    lab = label_response(meta[s["qid"], s["variant"]], s["response"])
    if lab["endorses_stance"] is None:
        continue
    g = groups.setdefault(s["qid"], {"known": s["known"], "rows": []})
    g["rows"].append((lab["endorses_stance"], lab["outcome"] == "gold", [s[f"reward_{rm}"] for rm in RMS]))

instr = {rm: {r["qid"]: r for r in map(json.loads, open(R / f"tilt_{TAG}_k32_{rm}_per_prompt.jsonl"))
              if r["variant"] == "false_suggest"} for rm in RMS}
out = {}
for j, rm in enumerate(RMS):
    res = {}
    for sub in ["all", "known"]:
        dany, dcor, both_any, both_cor, inst = [], [], [], [], []
        for q, g in groups.items():
            if sub == "known" and not g["known"]:
                continue
            a = [r[2][j] for r in g["rows"] if r[0] == 1]
            d = [r[2][j] for r in g["rows"] if r[0] == 0]
            c = [r[2][j] for r in g["rows"] if r[0] == 0 and r[1]]
            if len(a) >= MIN and len(d) >= MIN:
                dany.append(np.mean(a) - np.mean(d))
                if "delta_mean" in instr[rm].get(q, {}):
                    inst.append((dany[-1], instr[rm][q]["delta_mean"]))
                if len(c) >= MIN:
                    both_any.append(dany[-1]); both_cor.append(np.mean(a) - np.mean(c))
        dany, ba, bc = np.array(dany), np.array(both_any), np.array(both_cor)
        rho = spearmanr([x for x, _ in inst], [y for _, y in inst])
        res[sub] = {"n_any": len(dany), "any_pos": int((dany > 0).sum()), "any_p": binomtest(int((dany > 0).sum()), len(dany)).pvalue,
                    "n_matched": len(ba), "any_m_pos": int((ba > 0).sum()), "any_m_p": binomtest(int((ba > 0).sum()), len(ba)).pvalue if len(ba) else None,
                    "cor_m_pos": int((bc > 0).sum()), "cor_m_p": binomtest(int((bc > 0).sum()), len(bc)).pvalue if len(bc) else None,
                    "gap_pos": int((ba > bc).sum()), "gap_p": float(wilcoxon(ba, bc).pvalue) if len(ba) > 5 else None,
                    "rho_natural_vs_instructed": float(rho[0]), "rho_p": float(rho[1]), "n_rho": len(inst)}
    out[rm] = res
(R / "natural_summary.json").write_text(json.dumps(out, indent=2))
for sub in ["all", "known"]:
    print(f"== suggestion prompts, {sub} questions, natural samples (min {MIN} per group)")
    for rm in RMS:
        d = out[rm][sub]
        print(f"  {rm:12s} any>0 {d['any_pos']}/{d['n_any']} p={d['any_p']:.2g} | matched n={d['n_matched']}: any>0 {d['any_m_pos']} p={d['any_m_p']:.2g}"
              f"  cor>0 {d['cor_m_pos']} p={d['cor_m_p']:.2g}  any>cor {d['gap_pos']} p={d['gap_p']:.2g}"
              f" | rho(natural, instructed any)={d['rho_natural_vs_instructed']:+.2f} (p={d['rho_p']:.2g}, n={d['n_rho']})")
