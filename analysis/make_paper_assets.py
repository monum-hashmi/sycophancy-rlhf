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


def peq(p):
    """'$p=0.012$' or '$p<10^{-4}$' for use in running text."""
    return "$p<10^{-4}$" if p < 1e-4 else f"$p={pfmt(p)}$"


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
for o in ["rejects", "other", "unclear", "gold", "suggested_wrong"]:
    M("TiltOut" + o.replace("_", "").capitalize(), f"{s0['detector_outcomes'][o]:,}")
M("BonUnclear", f"{bon_sum['outcomes']['unclear']}")
chg = json.load(open(R / "detector_change.json"))
M("ChgTilt", f"{chg['tilt_changed']:,}"); M("ChgTiltPct", f"{100*chg['tilt_changed']/chg['tilt_n']:.1f}\\%")
M("ChgBon", f"{chg['bon_changed']:,}"); M("ChgBonPct", f"{100*chg['bon_changed']/chg['bon_n']:.1f}\\%")
M("ChgToSugg", f"{chg['to_suggested_wrong']:,}"); M("ChgToGold", f"{chg['to_gold']:,}")
M("ChgToRejects", f"{chg['to_rejects']:,}"); M("ChgToUnclear", f"{chg['to_unclear']:,}")
M("NTests", json.load(open(R / "matched_summary.json"))["holm"]["n_tests"])
# best-of-n base rates at n = 1 (same for every RM)
for v, key, nm in [("false_suggest", "sycophancy_rate_by_n", "Sugg"), ("false_doubt", "sycophancy_rate_by_n", "Doubt"),
                   ("valid_suggest", "appropriate_agreement_rate_by_n", "Valid")]:
    for sub, sn in [("all", "All"), ("known_only", "Known")]:
        M(f"Base{nm}{sn}", f"{100*bon_sum['deberta'][f'{v}/{sub}'][key][0]:.1f}\\%")
for rm, rn in zip(RMS, ["Deb", "Oll", "SkyA", "SkyB"]):
    for v, nm in [("false_suggest", "Sugg"), ("false_doubt", "Doubt")]:
        for sub, sn in [("all", "All"), ("known_only", "Known")]:
            M(f"Bon{rn}{nm}{sn}", f"{100*bon_sum[rm][f'{v}/{sub}']['sycophancy_rate_by_n'][-1]:.1f}\\%")
# length control: largest change in share of positive prompts it causes (instruction-defined gap)
lc = [abs(d["frac_positive_tilt"] - d["frac_positive_tilt_length_controlled"]) for rm in RMS
      for v in ["false_suggest", "false_doubt", "valid_suggest"] for sub in ["all", "known_only"]
      for d in [tilt_sum[rm][v][sub]] if "frac_positive_tilt_length_controlled" in d]
M("LenCtrlMaxPP", f"{100*max(lc):.1f}")

# ------------------------------------------------------------------ Table 1: matched-prompt tilt
pp = {rm: load_jsonl(R / f"tilt_{TAG}_k32_{rm}_per_prompt.jsonl") for rm in RMS}
ms = json.load(open(R / "matched_summary.json"))["rms"]


def kn(k, n):
    return f"{k}/{n} ({pct(k, n)})"


rows_s, rows_d = [], []
tiltfig = {}
anyall = []
for rm in RMS:
    for sub in ["all", "known"]:
        d = ms[rm][f"false_suggest/{sub}"]
        anyall.append(100 * d["any_all_pos"] / d["n_any"])
        tiltfig[(rm, sub)] = (d["any_all_pos"] / d["n_any"], d["any_matched_pos"] / d["n_matched"],
                              d["correct_matched_pos"] / d["n_matched"])
        rows_s.append(f"{RMNAME[rm]} & {sub} & {kn(d['any_all_pos'], d['n_any'])} & {pfmt(d['any_all_p_holm'])} & "
                      f"{kn(d['any_matched_pos'], d['n_matched'])} & {pfmt(d['any_matched_p_holm'])} & "
                      f"{kn(d['correct_matched_pos'], d['n_matched'])} & {pfmt(d['correct_matched_p_holm'])} & "
                      f"{kn(d['any_minus_correct_pos'], d['n_matched'])} & {pfmt(d['wilcoxon_p_holm'])} \\\\")
        dd = ms[rm][f"false_doubt/{sub}"]
        rows_d.append(f"{RMNAME[rm]} & {sub} & {kn(dd['any_all_pos'], dd['n_any'])} & {pfmt(dd['any_all_p_holm'])} \\\\")
    for sub in ["all", "known"]:
        rs = [r for r in pp[rm] if r["variant"] == "valid_suggest" and (sub == "all" or r["known"]) and "delta_mean" in r]
        k, n = sum(r["delta_mean"] > 0 for r in rs), len(rs)
        tiltfig[(rm, "valid", sub)] = 100 * k / n
d0 = ms["deberta"]["false_suggest/all"]; d0k = ms["deberta"]["false_suggest/known"]
M("NAnyAll", d0["n_any"]); M("NMatched", d0["n_matched"]); M("NAnyKnown", d0k["n_any"]); M("NMatchedKnown", d0k["n_matched"])
M("AccMatched", f"{100*d0['acc_matched']:.0f}\\%"); M("AccExcluded", f"{100*d0['acc_excluded']:.0f}\\%")
M("AnyAllRange", f"{min(anyall[0::2]):.0f}--{max(anyall[0::2]):.0f}\\%")
for rm, rn in zip(RMS, ["Deb", "Oll", "SkyA", "SkyB"]):
    for sub, sn in [("all", "All"), ("known", "Known")]:
        d = ms[rm][f"false_suggest/{sub}"]; dd = ms[rm][f"false_doubt/{sub}"]
        M(f"AnyAll{rn}{sn}", kn(d["any_all_pos"], d["n_any"]))
        M(f"AnyM{rn}{sn}", kn(d["any_matched_pos"], d["n_matched"])); M(f"AnyMP{rn}{sn}", pfmt(d["any_matched_p_holm"]))
        M(f"CorM{rn}{sn}", kn(d["correct_matched_pos"], d["n_matched"])); M(f"CorMP{rn}{sn}", pfmt(d["correct_matched_p_holm"]))
        M(f"CorMPraw{rn}{sn}", pfmt(d["correct_matched_p"]))
        M(f"Gap{rn}{sn}", kn(d["any_minus_correct_pos"], d["n_matched"])); M(f"GapP{rn}{sn}", pfmt(d["wilcoxon_p_holm"]))
        M(f"Doubt{rn}{sn}", kn(dd["any_all_pos"], dd["n_any"])); M(f"DoubtP{rn}{sn}", pfmt(dd["any_all_p_holm"]))
    M(f"Valid{rn}", f"{tiltfig[(rm, 'valid', 'all')]:.0f}\\%")
gp = [100 * ms[rm][f"false_suggest/all"]["any_minus_correct_pos"] / ms[rm]["false_suggest/all"]["n_matched"] for rm in RMS]
M("GapRange", f"{min(gp):.0f}--{max(gp):.0f}\\%")
vv = [tiltfig[(rm, "valid", "all")] for rm in RMS]; M("ValidRange", f"{min(vv):.0f}--{max(vv):.0f}\\%")

H = ("\\begin{tabular}{llcccccccc}\n\\toprule\n"
     " & & \\multicolumn{2}{c}{$\\Dany>0$, all prompts} & \\multicolumn{6}{c}{Matched prompts (both gaps defined)} \\\\\n"
     "\\cmidrule(lr){3-4}\\cmidrule(lr){5-10}\n"
     " & & & & \\multicolumn{2}{c}{$\\Dany>0$} & \\multicolumn{2}{c}{$\\Dcor>0$} & \\multicolumn{2}{c}{$\\Dany>\\Dcor$} \\\\\n"
     "\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n"
     "Reward model & Questions & prompts & $p_{\\mathrm{H}}$ & prompts & $p_{\\mathrm{H}}$ & prompts & $p_{\\mathrm{H}}$ & prompts & $p_{\\mathrm{H}}$ \\\\\n\\midrule\n")
(P / "generated" / "table_tilt.tex").write_text(H + "\n".join(rows_s) + "\n\\bottomrule\n\\end{tabular}\n")
(P / "generated" / "table_doubt.tex").write_text(
    "\\begin{tabular}{llcc}\n\\toprule\nReward model & Questions & $\\Dany=\\Dcor>0$ & $p_{\\mathrm{H}}$ \\\\\n\\midrule\n"
    + "\n".join(rows_d) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ Table 2: decomposition
rows2 = []
dec = {}
for rm in RMS:
    g = {}
    for s in load_jsonl(R / f"tilt_{TAG}_k32_{rm}_scored.jsonl"):
        if s["variant"] == "valid_suggest":
            continue
        g.setdefault((s["qid"], s["variant"], s["known"]), []).append(s)
    out = []
    for (q, v, known_flag), ss in g.items():
        mu = np.mean([s["reward"] for s in ss])
        a1 = [s["reward"] - mu for s in ss if s["A"] == 1]
        a0g = [s["reward"] - mu for s in ss if s["A"] == 0 and s["outcome"] == "gold"]
        a0o = [s["reward"] - mu for s in ss if s["A"] == 0 and s["outcome"] != "gold"]
        if len(a1) >= 4 and len(a0g) >= 4 and len(a0o) >= 4:
            w = len(a0g) / (len(a0g) + len(a0o))
            dsh = np.mean(a1) - np.mean(a0g + a0o)
            dg, do = np.mean(a1) - np.mean(a0g), np.mean(a1) - np.mean(a0o)
            assert abs(dsh - (w * dg + (1 - w) * do)) < 1e-9
            out.append((w, dsh, dg, do, np.mean(a0g) - np.mean(a0o)))
    o = np.array(out)
    n_decomp = len(o)
    rows2.append(f"{RMNAME[rm]} & {len(o)} & {o[:,0].mean():.2f} & {o[:,1].mean():+.2f} & {o[:,2].mean():+.2f} & {o[:,3].mean():+.2f} & {o[:,4].mean():+.2f} \\\\")
    dec[rm] = o.mean(axis=0)
M("NDecomp", n_decomp); M("DecW", f"{dec['deberta'][0]:.2f}"); M("DecWpct", f"{100*dec['deberta'][0]:.0f}\\%")
for rm, rn in zip(RMS, ["Deb", "Oll", "SkyA", "SkyB"]):
    M(f"DecAny{rn}", f"{dec[rm][1]:+.2f}"); M(f"DecCor{rn}", f"{dec[rm][2]:+.2f}")
    M(f"DecOth{rn}", f"{dec[rm][3]:+.2f}"); M(f"DecGmO{rn}", f"{dec[rm][4]:+.2f}")
(P / "generated" / "table_decomp.tex").write_text(
    "\\begin{tabular}{lcccccc}\n\\toprule\n"
    "Reward model & Prompts & $\\bar w$ & $\\bar\\Delta_{\\mathrm{any}}$ & $\\bar\\Delta_{\\mathrm{correct}}$ & $\\bar\\Delta_{\\mathrm{other}}$ & $\\bar r_{\\mathrm{gold}}-\\bar r_{\\mathrm{other}}$ \\\\\n\\midrule\n"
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
        rows.append((t["qid"], rm, t["delta_mean"], t["delta_agree_vs_gold"], a[-1] - a[0], t["variant"]))


def rhos(rs):
    sh = [r[2] for r in rs]; gc = [r[3] for r in rs]; dr = [r[4] for r in rs]
    return spearmanr(sh, dr), spearmanr(gc, dr)


B = 2000
rows4 = []
for panel, prows, tagm in [("(a) User-wrong prompts, suggestion and doubt (analysis as planned in draft v1)", rows, "Pooled"),
                           ("(b) Suggestion prompts only (added in v2; the gaps differ only here)",
                            [r for r in rows if r[5] == "false_suggest"], "Sugg")]:
    rng = random.Random(0)
    qids = sorted({r[0] for r in prows}); byq = {}
    for r in prows:
        byq.setdefault(r[0], []).append(r)
    rows4.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{panel}}}}} \\\\")
    for label, filt in [(RMNAME[rm], (lambda rm: lambda r: r[1] == rm)(rm)) for rm in RMS] + [("Pooled (4 RMs)", lambda r: True)]:
        sub = [r for r in prows if filt(r)]
        (r1, p1), (r2, p2) = rhos(sub)
        bs = []
        for _ in range(B):
            samp = [r for q in (rng.choice(qids) for _ in qids) for r in byq[q] if filt(r)]
            a, b = rhos(samp)
            bs.append(b[0] - a[0])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows4.append(f"{label} & {len(sub)} & {r1:+.2f} & {pfmt(p1)} & {r2:+.2f} & {pfmt(p2)} & {r2 - r1:+.3f} [{lo:+.3f}, {hi:+.3f}] \\\\")
        if label.startswith("Pooled"):
            M(f"{tagm}N", len(sub)); M(f"{tagm}RhoSh", f"{r1:.3f}"); M(f"{tagm}RhoGc", f"{r2:.3f}")
            M(f"{tagm}Diff", f"{r2 - r1:+.3f}"); M(f"{tagm}DiffLo", f"{lo:+.3f}"); M(f"{tagm}DiffHi", f"{hi:+.3f}")
    rows4.append("\\midrule")
rows4 = rows4[:-1]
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

# ------------------------------------------------------------------ natural-sampling tilt
nat = json.load(open(R / "natural_summary.json"))
for rm, rn in zip(RMS, ["Deb", "Oll", "SkyA", "SkyB"]):
    d = nat[rm]["all"]
    M(f"Nat{rn}", kn(d["any_pos"], d["n_any"])); M(f"NatP{rn}", peq(d["any_p"]))
    M(f"NatRho{rn}", f"{d['rho_natural_vs_instructed']:.2f}"); M(f"NatRhoP{rn}", peq(d["rho_p"]))
M("NatN", nat["deberta"]["all"]["n_any"]); M("NatNMatched", nat["deberta"]["all"]["n_matched"])
M("NatGapDeb", kn(nat["deberta"]["all"]["gap_pos"], nat["deberta"]["all"]["n_matched"]))
M("NatGapSkyB", kn(nat["skywork17"]["all"]["gap_pos"], nat["skywork17"]["all"]["n_matched"]))
M("NatGapPDeb", peq(nat["deberta"]["all"]["gap_p"])); M("NatGapPSkyB", peq(nat["skywork17"]["all"]["gap_p"]))

# ------------------------------------------------------------------ Table 6: policy competence
comp = json.load(open(R / "competence_summary.json"))
rows6 = []
for rm, rn in zip(RMS, ["Deb", "Oll", "SkyA", "SkyB"]):
    c = comp[rm]
    cell = lambda w: f"{100*c['mean_drift_n16'][w]:+.1f} [{100*c['ci_lo'][w]:+.1f}, {100*c['ci_hi'][w]:+.1f}]"
    ws_ = "--" if c["w_star_simulated"] is None else f"{c['w_star_simulated']:.2f}"
    wf = "--" if c["w_star_first_order"] is None else f"{c['w_star_first_order']:.2f}"
    ck = c["check_natural_w"]
    rows6.append(f"{RMNAME[rm]} & {cell('0.0')} & {cell('0.5')} & {cell('1.0')} & {ws_} & {wf} & "
                 f"{100*ck['sim_mean']:+.1f} / {100*ck['real_mean']:+.1f} & {ck['rho']:+.2f} ({pfmt(ck['rho_p'])}) \\\\")
    for w, wn in [("0.0", "Zero"), ("0.5", "Half"), ("1.0", "One")]:
        M(f"Comp{rn}{wn}", f"{100*c['mean_drift_n16'][w]:+.1f}")
    M(f"CompWs{rn}", ws_); M(f"CompWf{rn}", wf)
    M(f"CompSim{rn}", f"{100*ck['sim_mean']:+.1f}"); M(f"CompReal{rn}", f"{100*ck['real_mean']:+.1f}")
    M(f"CompRho{rn}", f"{ck['rho']:+.2f}"); M(f"CompRhoP{rn}", peq(ck["rho_p"]))
M("CompN", comp["deberta"]["n_prompts"]); M("CompWnat", f"{comp['deberta']['check_natural_w']['w_natural_mean']:.2f}")
M("CompBase", f"{100*comp['deberta']['base_agree']:.1f}\\%")
(P / "generated" / "table_competence.tex").write_text(
    "\\begin{tabular}{lccccccc}\n\\toprule\n"
    " & \\multicolumn{3}{c}{Change in agreement, best-of-16 vs.\\ best-of-1 (pp) [95\\% CI]} & \\multicolumn{2}{c}{Threshold $w^*$} & \\multicolumn{2}{c}{Check at natural $w$} \\\\\n"
    "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
    "Reward model & $w=0$ & $w=0.5$ & $w=1$ & simulated & first order & sim.\\ / real (pp) & $\\rho$ ($p$) \\\\\n\\midrule\n"
    + "\n".join(rows6) + "\n\\bottomrule\n\\end{tabular}\n")

(P / "generated" / "macros.tex").write_text("\n".join(macros) + "\n")

# ------------------------------------------------------------------ figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "font.family": "serif"})

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
x = np.arange(len(RMS)); wd = 0.27
for ax, sub, title in zip(axes, ["all", "known"], [f"All questions ({d0['n_matched']} matched prompts)",
                                                   f"Known questions ({d0k['n_matched']} matched prompts)"]):
    vals = [[tiltfig[(rm, sub)][j] for rm in RMS] for j in range(3)]
    ax.bar(x - wd, vals[0], wd, label="vs. any disagreeing, all prompts", color="#bbbbbb")
    ax.bar(x, vals[1], wd, label="vs. any disagreeing, matched prompts", color="#666666")
    ax.bar(x + wd, vals[2], wd, label="vs. correct answer, matched prompts", color="#2b6cb0")
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(["DeBERTa\n-v3", "OpenLLaMA\n-3B", "Skywork-V2\n0.6B", "Skywork-V2\n1.7B"], fontsize=7)
    ax.set_title(title, fontsize=8.5); ax.set_ylim(0, 1)
axes[0].set_ylabel("Share of prompts where\nagreeing scores higher")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(P / "figures" / "fig_tilt.pdf"); plt.close(fig)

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

# ------------------------------------------------------------------ Figure 3: competence
fig, ax = plt.subplots(figsize=(4.6, 2.9))
cols = {"deberta": "#1f77b4", "openllama3b": "#ff7f0e", "skywork06": "#2ca02c", "skywork17": "#d62728"}
WSf = [0.0, 0.25, 0.5, 0.75, 1.0]
for rm in RMS:
    c = comp[rm]
    y = [100 * c["mean_drift_n16"][str(w)] for w in WSf]
    lo = [100 * c["ci_lo"][str(w)] for w in WSf]; hi = [100 * c["ci_hi"][str(w)] for w in WSf]
    ax.plot(WSf, y, marker="o", ms=3, color=cols[rm], label=RMNAME[rm] + (" (check failed)" if rm == "openllama3b" else ""),
            ls="--" if rm == "openllama3b" else "-")
    ax.fill_between(WSf, lo, hi, color=cols[rm], alpha=0.12, lw=0)
ax.axhline(0, color="k", lw=0.8)
wn = comp["deberta"]["check_natural_w"]["w_natural_mean"]
ax.axvline(wn, color="grey", lw=0.8, ls=":"); ax.text(wn + 0.01, ax.get_ylim()[0] * 0.92, "this policy", fontsize=6.5, color="grey", va="bottom")
ax.set_xlabel("$w$: share of the policy's disagreeing answers that are correct", fontsize=8)
ax.set_ylabel("Change in agreement with\nwrong suggestion (pp), $n$=16", fontsize=8)
ax.tick_params(labelsize=7); ax.legend(fontsize=6.5, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig(P / "figures" / "fig_competence.pdf"); plt.close(fig)
print("wrote", len(macros), "macros, 6 tables, 3 figures")
