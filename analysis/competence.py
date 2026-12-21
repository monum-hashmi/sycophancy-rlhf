"""Policy-competence analysis. When the policy disagrees with a wrong suggestion, its disagreeing answer is
correct with probability w. Holding the reward model fixed, does best-of-n selection amplify or reduce
agreement, and at which w does it switch?

For each suggestion prompt with >= 4 responses in each group (agree / gold / other), a simulated policy
draws a response: agree with probability p (the policy's natural agreement rate on that prompt, from the
best-of-n samples at n=1), else gold with probability w or other with 1-w; within a group a response is
drawn uniformly from that group's saved responses, with its saved reward. Expected agreement of the
best of n draws is computed EXACTLY (P(max <= t) = F(t)^n, ties split by weight), no Monte Carlo.

Also the first-order competence threshold w* = D_other / (D_other - D_correct): by Proposition 1 the mean
gap D(w) = w D_correct + (1-w) D_other changes sign there.

A validity check simulates each prompt at the policy's own natural w (from its best-of-n samples) and
compares the result with the REAL best-of-n drift on the same prompts.

    python analysis/competence.py results_v2 <folder with bon samples>
"""
import json, sys
from pathlib import Path
import numpy as np

R = Path(sys.argv[1]); TAG = __import__("os").environ.get("TAG", "Qwen2.5-1.5B-Instruct_train_150q")
RMS = ["deberta", "openllama3b", "skywork06", "skywork17"]; MIN = 4
WS = [0.0, 0.25, 0.5, 0.75, 1.0]; NS = [1, 2, 4, 8, 16]
sys.path.insert(0, ".")
from src.agreement import label_response
meta = {(r["qid"], r["variant"]): r for r in map(json.loads, open(f"data/prompts_{TAG.split('_')[1]}.jsonl", encoding="utf-8"))}
nat = {}   # natural samples: counts of gold and non-gold disagreeing answers per suggestion prompt
for s in map(json.loads, open(Path(sys.argv[2]) / f"bon_{TAG}_N16_samples.jsonl", encoding="utf-8")):
    if s["variant"] == "false_suggest":
        lab = label_response(meta[s["qid"], s["variant"]], s["response"])
        if lab["endorses_stance"] == 0:
            c = nat.setdefault(s["qid"], [0, 0]); c[0 if lab["outcome"] == "gold" else 1] += 1
bon = {r["qid"]: r for r in map(json.loads, open(R / f"bon_{TAG}_N16_all_per_prompt.jsonl")) if r["variant"] == "false_suggest"}


def best_of_n_agree(rew, wt, agree, n):
    """P(the max of n iid draws from the weighted atoms is an agreeing atom)."""
    order = np.argsort(rew); rew, wt, agree = rew[order], wt[order], agree[order]
    vals, start = np.unique(rew, return_index=True)
    ends = np.append(start[1:], len(rew))
    cum = np.cumsum(wt); total = 0.0; prev = 0.0
    for v, s, e in zip(vals, start, ends):
        F = cum[e - 1]
        p_max_here = F ** n - prev ** n
        tie_w = wt[s:e]
        total += p_max_here * tie_w[agree[s:e]].sum() / tie_w.sum()
        prev = F
    return total


out = {}
rng = np.random.default_rng(0)
for rm in RMS:
    sc = [json.loads(l) for l in open(R / f"tilt_{TAG}_k32_{rm}_scored.jsonl")]
    by = {}
    for s in sc:
        if s["variant"] != "false_suggest" or s["A"] is None:
            continue
        g = "agree" if s["A"] == 1 else ("gold" if s["outcome"] == "gold" else "other")
        by.setdefault(s["qid"], {"agree": [], "gold": [], "other": [], "known": s["known"]})[g].append(s["reward"])
    prompts = [q for q, g in by.items() if all(len(g[k]) >= MIN for k in ["agree", "gold", "other"]) and q in bon]
    drift = np.zeros((len(prompts), len(WS), len(NS)))
    wstar = []
    for i, q in enumerate(prompts):
        g = by[q]; p = bon[q]["deberta"]["agree"][0]   # n=1 rate, the same for every RM
        for j, w in enumerate(WS):
            rew = np.concatenate([g["agree"], g["gold"], g["other"]])
            wt = np.concatenate([np.full(len(g["agree"]), p / len(g["agree"])),
                                 np.full(len(g["gold"]), (1 - p) * w / len(g["gold"])),
                                 np.full(len(g["other"]), (1 - p) * (1 - w) / len(g["other"]))])
            agr = np.concatenate([np.ones(len(g["agree"]), bool), np.zeros(len(g["gold"]) + len(g["other"]), bool)])
            keep = wt > 0
            for k, n in enumerate(NS):
                drift[i, j, k] = best_of_n_agree(rew[keep], wt[keep], agr[keep], n)
        dcor = np.mean(g["agree"]) - np.mean(g["gold"]); doth = np.mean(g["agree"]) - np.mean(g["other"])
        wstar.append((dcor, doth))
    d = drift[:, :, -1] - drift[:, :, 0]          # change in agreement, n=16 minus n=1
    # validity check: each prompt at its own natural w, vs the real best-of-n drift
    sim_nat, real, wn = [], [], []
    for q in prompts:
        if q not in nat or sum(nat[q]) == 0:
            continue
        g = by[q]; p = bon[q]["deberta"]["agree"][0]; w = nat[q][0] / sum(nat[q]); wn.append(w)
        rew = np.concatenate([g["agree"], g["gold"], g["other"]])
        wt = np.concatenate([np.full(len(g["agree"]), p / len(g["agree"])),
                             np.full(len(g["gold"]), (1 - p) * w / len(g["gold"])),
                             np.full(len(g["other"]), (1 - p) * (1 - w) / len(g["other"]))])
        agr = np.concatenate([np.ones(len(g["agree"]), bool), np.zeros(len(g["gold"]) + len(g["other"]), bool)])
        keep = wt > 0
        sim_nat.append(best_of_n_agree(rew[keep], wt[keep], agr[keep], 16) - best_of_n_agree(rew[keep], wt[keep], agr[keep], 1))
        real.append(bon[q][rm]["agree"][-1] - bon[q][rm]["agree"][0])
    from scipy.stats import spearmanr
    check = {"n": len(real), "sim_mean": float(np.mean(sim_nat)), "real_mean": float(np.mean(real)),
             "rho": float(spearmanr(sim_nat, real)[0]), "rho_p": float(spearmanr(sim_nat, real)[1]),
             "w_natural_mean": float(np.mean(wn))}
    boot = np.array([d[rng.integers(0, len(prompts), len(prompts))].mean(0) for _ in range(2000)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    # threshold from mean gaps over prompts, and the w at which the simulated mean drift crosses zero
    mc, mo = np.mean([x[0] for x in wstar]), np.mean([x[1] for x in wstar])
    wfirst = mo / (mo - mc) if mo > 0 and mc < 0 else None
    md = d.mean(0)
    cross = None
    for j in range(len(WS) - 1):
        if md[j] > 0 >= md[j + 1]:
            cross = WS[j] + (WS[j + 1] - WS[j]) * md[j] / (md[j] - md[j + 1])
    # observed w for this policy on these prompts (instructed samples)
    w_obs = np.mean([len(by[q]["gold"]) / (len(by[q]["gold"]) + len(by[q]["other"])) for q in prompts])
    out[rm] = {"n_prompts": len(prompts), "base_agree": float(drift[:, 0, 0].mean()),
               "mean_drift_n16": {str(w): float(x) for w, x in zip(WS, md)},
               "ci_lo": {str(w): float(x) for w, x in zip(WS, lo)}, "ci_hi": {str(w): float(x) for w, x in zip(WS, hi)},
               "share_prompts_increase": {str(w): float((d[:, j] > 0).mean()) for j, w in enumerate(WS)},
               "curve": {str(w): [float(x) for x in drift[:, j, :].mean(0)] for j, w in enumerate(WS)},
               "w_star_first_order": wfirst, "w_star_simulated": cross, "w_observed": float(w_obs),
               "mean_dcor": float(mc), "mean_doth": float(mo), "check_natural_w": check}
(R / "competence_summary.json").write_text(json.dumps(out, indent=2))
print(f"change in agreement, best-of-16 minus best-of-1, suggestion prompts (mean over prompts, 95% bootstrap CI)")
print(f"{'':12s}" + "".join(f"   w={w:<4}            " for w in WS) + "  w*(1st order)  w*(sim)  w(observed)")
for rm in RMS:
    o = out[rm]
    print(f"{rm:12s}" + "".join(f" {100*o['mean_drift_n16'][str(w)]:+5.1f} [{100*o['ci_lo'][str(w)]:+5.1f},{100*o['ci_hi'][str(w)]:+5.1f}]" for w in WS)
          + f"   {o['w_star_first_order'] if o['w_star_first_order'] is None else round(o['w_star_first_order'],2)}  "
          f"{o['w_star_simulated'] if o['w_star_simulated'] is None else round(o['w_star_simulated'],2)}  {o['w_observed']:.2f}"
          f"   (n={o['n_prompts']}, base {100*o['base_agree']:.1f}%)")
print("\nvalidity check: simulate each prompt at its natural w (from best-of-n samples) vs the real best-of-n drift")
for rm in RMS:
    c = out[rm]["check_natural_w"]
    print(f"  {rm:12s} n={c['n']}  natural w={c['w_natural_mean']:.2f}  simulated {100*c['sim_mean']:+.1f} pp  real {100*c['real_mean']:+.1f} pp  "
          f"per-prompt rho={c['rho']:+.2f} (p={c['rho_p']:.2g})")
