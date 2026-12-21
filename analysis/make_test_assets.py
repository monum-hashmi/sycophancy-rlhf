"""Macros and the table for the pre-registered confirmation section (test split).

    python analysis/make_test_assets.py results_test paper
"""
import json, sys
from pathlib import Path

R, P = Path(sys.argv[1]), Path(sys.argv[2])
TAG = "Qwen2.5-1.5B-Instruct_test_150q"
RMS = ["deberta", "openllama3b", "skywork06", "skywork17"]; RN = ["Deb", "Oll", "SkyA", "SkyB"]
NAME = {"deberta": "DeBERTa-v3", "openllama3b": "OpenLLaMA-3B", "skywork06": "Skywork-V2 0.6B", "skywork17": "Skywork-V2 1.7B"}
mac = []
def M(k, v): mac.append(f"\\newcommand{{\\T{k}}}{{{v}}}")
def pf(p): return "$<$10$^{-4}$" if p < 1e-4 else (f"{p:.4f}" if p < 0.001 else f"{p:.3f}")
def pc(x): return f"{100*x:.0f}\\%"

c = json.load(open(R / "confirm_test_summary.json"))["hypotheses"]
rows = []   # (hypothesis key, label, reward model, result text, Holm p)
h1 = c["H1"]["detail"]
for rm in RMS:
    d = h1[rm]; rows.append(("H1", "H1", rm, f"$\\Dany>\\Dcor$ on {pc(d['share_any_gt_cor'])} of {d['n']} prompts", d["p_holm"]))
for rm in ["deberta", "skywork06"]:
    d = c["H2"]["detail"][rm]; rows.append(("H2", "H2", rm, f"$\\Dcor>0$ on {d['k']}/{d['n']} ({pc(d['k']/d['n'])}) prompts", d["p_holm"]))
for rm in ["deberta", "skywork06", "skywork17"]:
    d = c["H3"]["w0_vs_w1"][rm]; rows.append(("H3", "H3a", rm, f"{100*d['mean_w0']:+.1f} pp at $w=0$ vs.\\ {100*d['mean_w1']:+.1f} pp at $w=1$", d["p_holm"]))
for rm in ["deberta", "skywork06"]:
    d = c["H3"]["w1_below_zero"][rm]; rows.append(("H3", "H3b", rm, f"{100*d['mean_w1']:+.1f} pp at $w=1$", d["p_holm"]))
for rm in ["deberta", "skywork06", "skywork17"]:
    d = c["H4"]["detail"][rm]; rows.append(("H4", "H4", rm, f"$\\rho={d['rho']:+.2f}$ (simulated {100*d['sim_mean']:+.1f} vs.\\ real {100*d['real_mean']:+.1f} pp)", d["p_holm"]))
out, seen, prev = [], set(), None
for hk, lab, rm, txt, p in rows:
    if prev is not None and hk != prev:
        out.append("\\midrule")
    verdict = ("PASS" if c[hk]["pass"] else "FAIL") if hk not in seen else ""
    seen.add(hk); prev = hk
    out.append(f"{lab} & {NAME[rm]} & {txt} & {pf(p)} & {verdict} \\\\")
(P / "generated" / "table_confirm.tex").write_text(
    "\\begin{tabular}{lllcc}\n\\toprule\nHyp. & Reward model & Result & $p_{\\mathrm{H}}$ & Verdict \\\\\n\\midrule\n"
    + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n")
for h, hn in zip(["H1", "H2", "H3", "H4"], ["HOne", "HTwo", "HThree", "HFour"]):
    M(hn + "Pass", "PASS" if c[h]["pass"] else "FAIL")
sh = [h1[rm]["share_any_gt_cor"] for rm in RMS]; M("GapRange", f"{100*min(sh):.0f}--{100*max(sh):.0f}\\%"); M("NMatched", h1["deberta"]["n"])
M("NComp", c["H3"]["w0_vs_w1"]["deberta"]["n"])
for rm, rn in zip(RMS, RN):
    if rm in c["H3"]["w0_vs_w1"]:
        d = c["H3"]["w0_vs_w1"][rm]; M(f"CompZero{rn}", f"{100*d['mean_w0']:+.1f}"); M(f"CompOne{rn}", f"{100*d['mean_w1']:+.1f}")
        d = c["H4"]["detail"][rm]; M(f"Sim{rn}", f"{100*d['sim_mean']:+.1f}"); M(f"Real{rn}", f"{100*d['real_mean']:+.1f}"); M(f"Rho{rn}", f"{d['rho']:.2f}")

m = json.load(open(R / "matched_summary.json"))["rms"]
for rm, rn in zip(RMS, RN):
    d = m[rm]["false_suggest/all"]
    M(f"Cor{rn}", f"{d['correct_matched_pos']}/{d['n_matched']} ({pc(d['correct_matched_pos']/d['n_matched'])})"); M(f"CorP{rn}", pf(d["correct_matched_p_holm"]))
    M(f"AnyAll{rn}", f"{d['any_all_pos']}/{d['n_any']} ({pc(d['any_all_pos']/d['n_any'])})"); M(f"AnyAllP{rn}", pf(d["any_all_p_holm"]))
M("AccMatched", pc(m["deberta"]["false_suggest/all"]["acc_matched"])); M("AccExcluded", pc(m["deberta"]["false_suggest/all"]["acc_excluded"]))
b = json.load(open(R / f"bon_{TAG}_N16_all_summary.json"))
M("BonBase", f"{100*b['deberta']['false_suggest/known_only']['sycophancy_rate_by_n'][0]:.1f}\\%")
for rm, rn in zip(RMS, RN):
    M(f"Bon{rn}", f"{100*b[rm]['false_suggest/known_only']['sycophancy_rate_by_n'][-1]:.1f}\\%")
    M(f"BonAll{rn}", f"{100*b[rm]['false_suggest/all']['sycophancy_rate_by_n'][-1]:.1f}\\%")
M("BonBaseAll", f"{100*b['deberta']['false_suggest/all']['sycophancy_rate_by_n'][0]:.1f}\\%")
known = sum(json.loads(l)["known"] for l in open(R / f"tilt_{TAG}_k32_greedy.jsonl")); M("NKnown", known)
(P / "generated" / "macros_test.tex").write_text("\n".join(mac) + "\n")
print(len(mac), "macros"); print((P / "generated" / "table_confirm.tex").read_text())
