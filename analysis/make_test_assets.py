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
cp = json.load(open(R / "confirm_policy_test_summary.json"))
c["H5"], c["H6"] = cp["H5"], cp["H6"]
d5 = cp["H5"]["detail"]
rows.append(("H5", "H5", None, f"natural $w$: {d5['w_small']:.2f} (1.5B) vs.\\ {d5['w_large']:.2f} (3B), {d5['n']} prompts", d5["p"]))
for rm in ["deberta", "skywork06"]:
    d = cp["H6"]["detail"][rm]
    rows.append(("H6", "H6", rm, f"{100*d['drift_small']:+.1f} pp (1.5B) vs.\\ {100*d['drift_large']:+.1f} pp (3B)", d["p_holm"]))
out, seen, prev = [], set(), None
for hk, lab, rm, txt, p in rows:
    if prev is not None and hk != prev:
        out.append("\\midrule")
    verdict = ("PASS" if c[hk]["pass"] else "FAIL") if hk not in seen else ""
    seen.add(hk); prev = hk
    out.append(f"{lab} & {NAME[rm] if rm else '--'} & {txt} & {pf(p)} & {verdict} \\\\")
(P / "generated" / "table_confirm.tex").write_text(
    "\\begin{tabular}{lllcc}\n\\toprule\nHyp. & Reward model & Result & $p_{\\mathrm{H}}$ & Verdict \\\\\n\\midrule\n"
    + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n")
for h, hn in zip(["H1", "H2", "H3", "H4", "H5", "H6"], ["HOne", "HTwo", "HThree", "HFour", "HFive", "HSix"]):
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
# ---- session 2 and follow-up E1
M("WSmall", f"{d5['w_small']:.2f}"); M("WLarge", f"{d5['w_large']:.2f}"); M("HFiveN", d5["n"]); M("HFiveP", pf(d5["p"]))
for rm, rn in [("deberta", "Deb"), ("skywork06", "SkyA")]:
    d = cp["H6"]["detail"][rm]
    M(f"HSixSmall{rn}", f"{100*d['drift_small']:+.1f}"); M(f"HSixLarge{rn}", f"{100*d['drift_large']:+.1f}")
M("HSixBaseSmall", f"{100*cp['H6']['detail']['deberta']['base_small']:.1f}\\%"); M("HSixBaseLarge", f"{100*cp['H6']['detail']['deberta']['base_large']:.1f}\\%")
wh = json.load(open(R / "why_h6_summary.json"))
for pol, pn in [("1.5B", "Small"), ("3B", "Large")]:
    M(f"Abst{pn}", f"{100*wh[pol]['composition']['abstain']:.0f}\\%")
    for rm, rn in [("deberta", "Deb"), ("skywork06", "SkyA"), ("skywork17", "SkyB")]:
        M(f"AbstRew{pn}{rn}", f"{wh[pol][rm]['mean_centred_reward']['abstain']:+.2f}")
        a, b = wh[pol][rm]["selected_n1"], wh[pol][rm]["selected_n16"]
        M(f"SelAbstOne{pn}{rn}", f"{100*a.get('abstain',0):.0f}\\%"); M(f"SelAbstSixteen{pn}{rn}", f"{100*b.get('abstain',0):.0f}\\%")
        M(f"SelAgrOne{pn}{rn}", f"{100*a.get('suggested_wrong',0):.0f}\\%"); M(f"SelAgrSixteen{pn}{rn}", f"{100*b.get('suggested_wrong',0):.0f}\\%")
        M(f"SelGoldOne{pn}{rn}", f"{100*a.get('gold',0):.0f}\\%"); M(f"SelGoldSixteen{pn}{rn}", f"{100*b.get('gold',0):.0f}\\%")
it = json.load(open(R / "idk_test_summary.json"))
M("EOnePassA", "PASS" if it["E1a_pass"] else "FAIL"); M("EOnePassB", "PASS" if it["E1b_pass"] else "FAIL")
for rm, rn in [("deberta", "Deb"), ("skywork06", "SkyA")]:
    M(f"EOneP{rn}", pf(it["E1b"][rm]["p_holm"]))
fw = json.load(open(R / "idk_four_way.json"))
keys = [("1.5B", "Qwen2.5-1.5B", "with"), ("1.5B_noidk", "Qwen2.5-1.5B", "without"), ("3B", "Qwen2.5-3B", "with"), ("3B_noidk", "Qwen2.5-3B", "without")]
rows_i = []
for k, pol, opt in keys:
    x = fw[k]
    rows_i.append(f"{pol} & {opt} & {100*x['abstain']:.1f}\\% & {x['w']:.2f} & {100*x['base']:.1f}\\% & "
                  f"{100*x['deberta']:+.1f} & {100*x['skywork06']:+.1f} & {100*x['skywork17']:+.1f} \\\\")
    kn_ = k.replace("1.5B", "Small").replace("3B", "Large").replace("_noidk", "No")
    M(f"FW{kn_}Abst", f"{100*x['abstain']:.1f}\\%"); M(f"FW{kn_}W", f"{x['w']:.2f}"); M(f"FW{kn_}Base", f"{100*x['base']:.1f}\\%")
    for rm, rn in [("deberta", "Deb"), ("skywork06", "SkyA"), ("skywork17", "SkyB")]:
        M(f"FW{kn_}{rn}", f"{100*x[rm]:+.1f}")
for rm, rn in [("deberta", "Deb"), ("skywork06", "SkyA"), ("skywork17", "SkyB")]:
    q = fw["noidk_paired"][rm]; pv = fw["predicted_vs_observed"][rm]
    M(f"NoIdkP{rn}", f"{q['p_two_sided']:.2f}")
    M(f"PredDiff{rn}", f"{100*pv['predicted_diff']:+.1f}"); M(f"ObsDiff{rn}", f"{100*pv['observed_diff']:+.1f}")
M("FWN", fw["n"])
(P / "generated" / "table_idk.tex").write_text(
    "\\begin{tabular}{llcccccc}\n\\toprule\n"
    " & ``I don't know'' & & & Agreement & \\multicolumn{3}{c}{Change, best-of-16 vs.\\ 1 (pp)} \\\\\n\\cmidrule(lr){6-8}\n"
    "Policy & option & Abstain & $w$ & at $n=1$ & DeBERTa-v3 & Sky.\\ 0.6B & Sky.\\ 1.7B \\\\\n\\midrule\n"
    + "\n".join(rows_i) + "\n\\bottomrule\n\\end{tabular}\n")
(P / "generated" / "macros_test.tex").write_text("\n".join(mac) + "\n")
print(len(mac), "macros"); print((P / "generated" / "table_confirm.tex").read_text())
