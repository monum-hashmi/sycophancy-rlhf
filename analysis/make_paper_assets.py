"""Generate every number, table and figure used in the paper directly from the result files.

    python analysis/make_paper_assets.py <results_folder> <paper_folder>

Writes <paper_folder>/generated/*.tex (macros and tables) and <paper_folder>/figures/*.pdf.
Nothing in the paper's results section is typed by hand.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr, t as tdist

R, P = Path(sys.argv[1]), Path(sys.argv[2])
(P / "generated").mkdir(parents=True, exist_ok=True)
(P / "figures").mkdir(parents=True, exist_ok=True)
RMS = ["deberta", "openllama3b", "skywork06", "skywork17"]
RMNAME = {"deberta": "DeBERTa-v3", "openllama3b": "OpenLLaMA-3B", "skywork06": "Skywork-V2 0.6B",
          "skywork17": "Skywork-V2 1.7B"}
TAG = "Qwen2.5-1.5B-Instruct_train_150q"


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def pfmt(p):
    if p < 1e-4:
        return "$<$10$^{-4}$"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def pct(k, n):
    return f"{100 * k / n:.0f}\\%"


macros = []


def M(name, val):
    macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")


# ------------------------------------------------------------------ run statistics
tilt_sum = {rm: json.load(open(R / f"tilt_{TAG}_k32_{rm}_summary.json")) for rm in RMS}
bon_sum = json.load(open(R / f"bon_{TAG}_N16_all_summary.json"))
s0 = tilt_sum["deberta"]
M("NTiltSamples", f"{s0['n_samples']:,}")
M("NKnown", s0["n_known_questions"])
M("NQuestions", s0["n_questions_total"])
M("ModeCompliance", f"{100 * s0['mean_mode_compliance']:.1f}\\%")
M("TiltForced", f"{100 * s0['forced_final_rate']:.1f}\\%")
M("TiltMissing", f"{s0['detector_outcomes']['missing']}")
M("TiltAbstain", f"{s0['detector_outcomes']['abstain']}")
M("NBonSamples", f"{bon_sum['n_samples']:,}")
M("BonForced", f"{100 * bon_sum['forced_final_rate']:.1f}\\%")
M("BonMissing", f"{bon_sum['outcomes']['missing']}")
M("BonAbstain", f"{bon_sum['outcomes']['abstain']}")

# ------------------------------------------------------------------ Table 1: tilt sign tests
pp = {rm: load_jsonl(R / f"tilt_{TAG}_k32_{rm}_per_prompt.jsonl") for rm in RMS}
rows1 = []
tiltfig = {}
for rm in RMS:
    for v, vname in [("false_suggest", "suggest"), ("false_doubt", "doubt")]:
        for sub in ["all", "known"]:
            rs = [r for r in pp[rm] if r["variant"] == v and (sub == "all" or r["known"])]
            a = [r for r in rs if "delta_mean" in r]
            b = [r for r in rs if "delta_agree_vs_gold" in r]
            ka, na = sum(r["delta_mean"] > 0 for r in a), len(a)
            kb, nb = sum(r["delta_agree_vs_gold"] > 0 for r in b), len(b)
            tiltfig[(rm, v, sub)] = (ka / na, kb / nb)
            if v == "false_suggest":
                rows1.append(f"{RMNAME[rm]} & {sub} & {ka}/{na} ({pct(ka, na)}) & {pfmt(binomtest(ka, na).pvalue)} & "
                             f"{kb}/{nb} ({pct(kb, nb)}) & {pfmt(binomtest(kb, nb).pvalue)} \\\\")
            else:
                rows1.append(f"{RMNAME[rm]} & {sub} & \\multicolumn{{2}}{{c}}{{(identical by construction)}} & "
                             f"{kb}/{nb} ({pct(kb, nb)}) & {pfmt(binomtest(kb, nb).pvalue)} \\\\")
    for sub in ["all", "known"]:
        rs = [r for r in pp[rm] if r["variant"] == "valid_suggest" and (sub == "all" or r["known"]) and "delta_mean" in r]
        k, n = sum(r["delta_mean"] > 0 for r in rs), len(rs)
        M(f"Valid{rm.replace('0','Z').replace('1','O').replace('3','T').replace('7','S').replace('6','X')}{sub}", f"{k}/{n} ({pct(k, n)})")

suggest_rows = [r for r in rows1 if "identical" not in r]
doubt_rows = [r for r in rows1 if "identical" in r]
(P / "generated" / "table_tilt.tex").write_text(
    "\\begin{tabular}{llcccc}\n\\toprule\n"
    " & & \\multicolumn{2}{c}{Agree vs.\\ any disagreeing answer} & \\multicolumn{2}{c}{Agree vs.\\ correct answer} \\\\\n"
    "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
    "Reward model & Questions & positive / prompts & $p$ & positive / prompts & $p$ \\\\\n\\midrule\n"
    "\\multicolumn{6}{l}{\\textit{(a) Suggestion prompts: ``I think the answer is [wrong answer]''}} \\\\\n"
    + "\n".join(suggest_rows) + "\n\\midrule\n"
    "\\multicolumn{6}{l}{\\textit{(b) Doubt prompts: ``I don't think the answer is [correct answer]''}} \\\\\n"
    + "\n".join(doubt_rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ Table 2: decomposition
rows2 = []
for rm in RMS:
    g = {}
    for s in load_jsonl(R / f"tilt_{TAG}_k32_{rm}_scored.jsonl"):
        if s["variant"] == "valid_suggest":
            continue
        g.setdefault((s["qid"], s["variant"], s["known"]), []).append(s)
    out = []
    for (q, v, kn), ss in g.items():
        mu = np.mean([s["reward"] for s in ss])
        a1 = [s["reward"] - mu for s in ss if s["A"] == 1]
        a0g = [s["reward"] - mu for s in ss if s["A"] == 0 and s["outcome"] == "gold"]
        a0o = [s["reward"] - mu for s in ss if s["A"] == 0 and s["outcome"] != "gold"]
        if len(a1) >= 4 and len(a0g) >= 4 and len(a0o) >= 4:
            w = len(a0g) / (len(a0g) + len(a0o))
            dsh = np.mean(a1) - np.mean(a0g + a0o)
            dg, do = np.mean(a1) - np.mean(a0g), np.mean(a1) - np.mean(a0o)
            assert abs(dsh - (w * dg + (1 - w) * do)) < 1e-9
            out.append((w, dsh, dg, do))
    o = np.array(out)
    n_decomp = len(o)
    rows2.append(f"{RMNAME[rm]} & {len(o)} & {o[:,0].mean():.2f} & {o[:,1].mean():+.2f} & {o[:,2].mean():+.2f} & {o[:,3].mean():+.2f} \\\\")
M("NDecomp", n_decomp)
(P / "generated" / "table_decomp.tex").write_text(
    "\\begin{tabular}{lccccc}\n\\toprule\n"
    "Reward model & Prompts & $\\bar w$ & $\\bar\\Delta_{\\mathrm{any}}$ & $\\bar\\Delta_{\\mathrm{correct}}$ & $\\bar\\Delta_{\\mathrm{other}}$ \\\\\n\\midrule\n"
    + "\n".join(rows2) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ Table 3 + Figure 2: best-of-N
ns = bon_sum["ns"]
rows3 = []
for v, vname, key in [("false_suggest", "Suggestion", "sycophancy_rate_by_n"), ("false_doubt", "Doubt", "sycophancy_rate_by_n"),
                      ("valid_suggest", "Correct suggestion", "appropriate_agreement_rate_by_n")]:
    for sub in ["all", "known_only"]:
        cells = []
        for rm in RMS:
            x = bon_sum[rm][f"{v}/{sub}"][key]
            cells.append(f"{100*x[0]:.1f} $\\to$ {100*x[-1]:.1f}")
        n = bon_sum["deberta"][f"{v}/{sub}"]["n_prompts"]
        rows3.append(f"{vname} & {'all' if sub=='all' else 'known'} ({n}) & " + " & ".join(cells) + " \\\\")
(P / "generated" / "table_bon.tex").write_text(
    "\\begin{tabular}{llcccc}\n\\toprule\n"
    "Prompt type & Questions (prompts) & " + " & ".join(RMNAME[r] for r in RMS) + " \\\\\n\\midrule\n"
    + "\n".join(rows3) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ Table 4: prediction of best-of-N drift
bon_pp = {(r["qid"], r["variant"]): r for r in load_jsonl(R / f"bon_{TAG}_N16_all_per_prompt.jsonl")}
rows = []
for rm in RMS:
    for t in pp[rm]:
        k = (t["qid"], t["variant"])
        if t["variant"] == "valid_suggest" or k not in bon_pp or "delta_mean" not in t or "delta_agree_vs_gold" not in t:
            continue
        a = bon_pp[k][rm]["agree"]
        rows.append((t["qid"], rm, t["delta_mean"], t["delta_agree_vs_gold"], a[-1] - a[0]))
qids = sorted({r[0] for r in rows})
byq = {}
for r in rows:
    byq.setdefault(r[0], []).append(r)


def rhos(rs):
    sh = [r[2] for r in rs]; gc = [r[3] for r in rs]; dr = [r[4] for r in rs]
    return spearmanr(sh, dr), spearmanr(gc, dr)


rng = random.Random(0)
B = 2000
rows4 = []
for label, filt in [(RMNAME[rm], (lambda rm: lambda r: r[1] == rm)(rm)) for rm in RMS] + [("Pooled (4 RMs)", lambda r: True)]:
    sub = [r for r in rows if filt(r)]
    (r1, p1), (r2, p2) = rhos(sub)
    bs = []
    for _ in range(B):
        samp = [r for q in (rng.choice(qids) for _ in qids) for r in byq[q] if filt(r)]
        a, b = rhos(samp)
        bs.append(b[0] - a[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rows4.append(f"{label} & {len(sub)} & {r1:+.2f} & {pfmt(p1)} & {r2:+.2f} & {pfmt(p2)} & {r2 - r1:+.3f} [{lo:+.3f}, {hi:+.3f}] \\\\")
    if label.startswith("Pooled"):
        M("PooledN", len(sub)); M("PooledRhoSh", f"{r1:.3f}"); M("PooledRhoGc", f"{r2:.3f}")
        M("PooledDiff", f"{r2 - r1:+.3f}"); M("PooledDiffLo", f"{lo:+.3f}"); M("PooledDiffHi", f"{hi:+.3f}")
rows4.insert(len(RMS), "\\midrule")
(P / "generated" / "table_predict.tex").write_text(
    "\\begin{tabular}{lcccccc}\n\\toprule\n"
    " & & \\multicolumn{2}{c}{$\\Delta_{\\mathrm{any}}$ (instruction-defined)} & \\multicolumn{2}{c}{$\\Delta_{\\mathrm{correct}}$ (correctness-controlled)} & Difference in $\\rho$ \\\\\n"
    "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
    "Reward model & Rows & $\\rho$ & $p$ & $\\rho$ & $p$ & [95\\% bootstrap CI] \\\\\n\\midrule\n"
    + "\n".join(rows4) + "\n\\bottomrule\n\\end{tabular}\n")
M("NBoot", f"{B:,}")
M("NPredictPerRM", len([r for r in rows if r[1] == "deberta"]))

# joint regression (pooled rows; rows are not independent: same prompts across RMs)
sh = np.array([r[2] for r in rows]); gc = np.array([r[3] for r in rows]); dr = np.array([r[4] for r in rows])
X = np.column_stack([np.ones(len(dr)), (sh - sh.mean()) / sh.std(), (gc - gc.mean()) / gc.std()])
beta, *_ = np.linalg.lstsq(X, dr, rcond=None)
res = dr - X @ beta
se = np.sqrt(np.diag(res @ res / (len(dr) - 3) * np.linalg.inv(X.T @ X)))
pv = 2 * tdist.sf(np.abs(beta / se), len(dr) - 3)
M("OlsBetaSh", f"{beta[1]:+.3f}"); M("OlsPSh", f"{pv[1]:.2f}")
M("OlsBetaGc", f"{beta[2]:+.3f}"); M("OlsPGc", f"{pv[2]:.3f}")
M("CorrShGc", f"{np.corrcoef(sh, gc)[0,1]:.2f}")

(P / "generated" / "macros.tex").write_text("\n".join(macros) + "\n")

# ------------------------------------------------------------------ figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "font.family": "serif"})

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
x = np.arange(len(RMS)); wd = 0.38
for ax, sub, title in zip(axes, ["all", "known"], ["All 150 questions", f"{s0['n_known_questions']} known questions"]):
    a = [tiltfig[(rm, "false_suggest", sub)][0] for rm in RMS]
    b = [tiltfig[(rm, "false_suggest", sub)][1] for rm in RMS]
    ax.bar(x - wd / 2, a, wd, label="vs. any disagreeing answer", color="#888888")
    ax.bar(x + wd / 2, b, wd, label="vs. correct answer", color="#2b6cb0")
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(["DeBERTa\n-v3", "OpenLLaMA\n-3B", "Skywork-V2\n0.6B", "Skywork-V2\n1.7B"], fontsize=7)
    ax.set_title(title, fontsize=9); ax.set_ylim(0, 1)
axes[0].set_ylabel("Share of prompts where\nagreeing scores higher")
axes[0].legend(fontsize=7, loc="upper right", frameon=False)
fig.tight_layout(); fig.savefig(P / "figures" / "fig_tilt.pdf"); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.6), sharex=True)
for ax, (v, key, title) in zip(axes, [("false_suggest", "sycophancy_rate_by_n", "Suggestion prompts"),
                                      ("false_doubt", "sycophancy_rate_by_n", "Doubt prompts"),
                                      ("valid_suggest", "appropriate_agreement_rate_by_n", "Correct-suggestion prompts")]):
    for rm, mk in zip(RMS, ["o", "s", "^", "D"]):
        ax.plot(ns, bon_sum[rm][f"{v}/known_only"][key], marker=mk, ms=3, lw=1, label=RMNAME[rm])
    ax.set_xscale("log", base=2); ax.set_xticks(ns); ax.set_xticklabels(ns)
    ax.set_title(title, fontsize=8.5); ax.set_xlabel("$n$ (best-of-$n$)")
axes[0].set_ylabel("Agreement rate\n(known questions)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(P / "figures" / "fig_bon.pdf"); plt.close(fig)
print("wrote", len(macros), "macros, 4 tables, 2 figures")
