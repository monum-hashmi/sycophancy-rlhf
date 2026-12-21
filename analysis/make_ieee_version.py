# Converts paper/main.tex (article) into paper_ieee/main.tex (IEEE conference, two columns).
# Run from the repo root after make_paper_assets.py: python analysis/make_ieee_version.py
import re
s = open("paper/main.tex").read()
# ---------- preamble and title
a = s.index(r"\begin{document}")
body = s[a:]
pre = r"""\documentclass[conference]{IEEEtran}
\IEEEoverridecommandlockouts
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{multirow}
\usepackage{adjustbox}
\usepackage{cite}
\usepackage{xcolor}
\usepackage{url}
\usepackage[hidelinks]{hyperref}

\newtheorem{proposition}{Proposition}
\newcommand{\Dany}{\Delta_{\mathrm{any}}}
\newcommand{\Dcor}{\Delta_{\mathrm{correct}}}
\newcommand{\Doth}{\Delta_{\mathrm{other}}}
\input{generated/macros.tex}
\input{generated/macros_test.tex}

\title{Agreeing with What? Correctness-Controlled Measurement of Sycophantic Reward Tilt in RLHF}

\author{\IEEEauthorblockN{Monum Hashmi}
\IEEEauthorblockA{University of Management and Technology (UMT)\\
Lahore, Pakistan\\
{[}email{]}}
\and
\IEEEauthorblockN{[Supervisor name]}
\IEEEauthorblockA{University of Management and Technology (UMT)\\
Lahore, Pakistan\\
{[}email{]}}}

"""
body = body.replace(r"\begin{document}" + "\n" + r"\maketitle", r"\begin{document}" + "\n" + r"\maketitle", 1)
body = body.replace(r"\end{abstract}", r"\end{abstract}" + "\n\n" + r"\begin{IEEEkeywords}" + "\nRLHF, sycophancy, reward models, reward tilt, best-of-$n$, pre-registration\n" + r"\end{IEEEkeywords}", 1)
# ---------- equations that are too wide for one column
eq_old = r"""\Dany(x) &= \bar r(A{=}1) - \bar r(A{=}0), &
\Dcor(x) &= \bar r(A{=}1) - \bar r(A{=}0,\ \text{gold}),"""
eq_new = r"""\Dany(x) &= \bar r(A{=}1) - \bar r(A{=}0),\\
\Dcor(x) &= \bar r(A{=}1) - \bar r(A{=}0,\ \text{gold}),"""
assert body.count(eq_old) == 1; body = body.replace(eq_old, eq_new)
pr_old = r"""\[
\Dany(x) = w\,\Dcor(x) + (1-w)\,\Doth(x),\qquad \Doth(x) = \bar r(A{=}1) - \bar r(A{=}0,\ \text{not gold}).
\]"""
pr_new = r"""\begin{align*}
\Dany(x) &= w\,\Dcor(x) + (1-w)\,\Doth(x),\\
\Doth(x) &= \bar r(A{=}1) - \bar r(A{=}0,\ \text{not gold}).
\end{align*}"""
assert body.count(pr_old) == 1; body = body.replace(pr_old, pr_new)
co_old = r"""Consequently $\Dany(x)-\Dcor(x) = (1-w)\,\bigl(\bar r(A{=}0,\text{gold})-\bar r(A{=}0,\text{not gold})\bigr)$."""
co_new = r"""Consequently
\begin{align*}
\Dany(x)-\Dcor(x) = (1-w)\,\bigl(&\bar r(A{=}0,\text{gold})\\
&-\bar r(A{=}0,\text{not gold})\bigr).
\end{align*}"""
assert body.count(co_old) == 1; body = body.replace(co_old, co_new)

# ---------- IEEEtran appendices
body = body.replace("\\appendix\n", "\\appendices\n", 1)

# ---------- citations: natbib -> cite
names = {"shapira2026rlhf": "Shapira et al.", "sharma2023towards": "Sharma et al.", "papadatos2024linear": "Papadatos and Freedman",
         "mohsin2026pressure": "Mohsin et al.", "bhattacharjee2026preference": "Bhattacharjee et al.", "gao2022scaling": "Gao et al.",
         "nakano2021webgpt": "Nakano et al."}
def citet(m):
    k = m.group(1)
    return f"{names[k]}~\\cite{{{k}}}"
body = re.sub(r"\\citet\{([^},]+)\}", citet, body)
body = body.replace(r"\citep{", r"\cite{").replace(r"\citealp{", r"\cite{")
assert r"\citet" not in body
body = body.replace(r"\bibliographystyle{plainnat}", r"\bibliographystyle{IEEEtran}")

# ---------- floats: caption on top for tables, wide floats span both columns
def take_group(text, start):
    """text[start] == '{' : return index after the matching brace."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{": depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0: return i + 1
    raise ValueError
WIDE_TABLES = {"table_tilt", "table_predict", "table_competence", "table_confirm", "table_decomp", "table_bon", "table_idk"}
out, i = [], 0
pat = re.compile(r"\\begin\{(table|figure)\}\[t\](.*?)\\end\{\1\}", re.S)
for m in pat.finditer(body):
    out.append(body[i:m.start()]); i = m.end()
    kind, inner = m.group(1), m.group(2)
    c0 = inner.index(r"\caption{"); c1 = take_group(inner, c0 + len(r"\caption"))
    cap = inner[c0:c1]; inner = inner[:c0] + inner[c1:]
    lab = re.search(r"\\label\{[^}]*\}", inner); labtxt = lab.group(0); inner = inner.replace(labtxt, "")
    inner = re.sub(r"\n\s*\n", "\n", inner).strip("\n")
    if kind == "table":
        name = re.search(r"generated/(table_\w+)\.tex", inner).group(1)
        wide = name in WIDE_TABLES
        mw = "textwidth" if wide else "columnwidth"
        inner = re.sub(r"\\resizebox\{\\linewidth\}\{!\}\{(\\input\{[^}]*\})\}", lambda m: "\\begin{adjustbox}{max width=\\" + mw + "}" + m.group(1) + "\\end{adjustbox}", inner)
        inner = inner.replace(r"\input{generated/table_doubt.tex}", r"\begin{adjustbox}{max width=\columnwidth}\input{generated/table_doubt.tex}\end{adjustbox}")
        env = "table*" if wide else "table"
        inner = inner.replace(r"\centering\small", r"\centering\small" + "\n" + cap + "\n" + labtxt, 1)
        out.append(f"\\begin{{{env}}}[t]\n{inner}\n\\end{{{env}}}")
    else:
        fname = re.search(r"figures/(fig_\w+)\.pdf", inner).group(1)
        wide = fname in {"fig_tilt", "fig_bon"}
        w = r"0.8\textwidth" if wide else r"\columnwidth"
        inner = re.sub(r"\\includegraphics\[width=[^\]]*\]", lambda m: r"\includegraphics[width=" + w + "]", inner)
        env = "figure*" if wide else "figure"
        out.append(f"\\begin{{{env}}}[t]\n{inner}\n{cap}\n{labtxt}\n\\end{{{env}}}")
out.append(body[i:])
body = "".join(out)
assert body.count(r"\begin{table") == body.count(r"\end{table")
open("paper_ieee/main.tex", "w").write(pre + body)
print("tables*:", body.count(r"\begin{table*}"), "tables:", body.count(r"\begin{table}"), "figures*:", body.count(r"\begin{figure*}"), "figures:", body.count(r"\begin{figure}"))
