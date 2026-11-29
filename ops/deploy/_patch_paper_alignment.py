# -*- coding: utf-8 -*-
"""把 11-29 的对齐税/系统层安全结果与引用写进 paper/*.tex（主稿 + anon + tmlr 变体）。"""
from __future__ import annotations

import pathlib

RELATED = r"""
\paragraph{Alignment tax, over-refusal, and safety layering.} RLHF and preference optimisation improve
instruction following but reliably tax capability on public benchmarks --- the ``alignment tax''
measured since the early assistant experiments \cite{askell2021,ouyang2022}. Later work shows the tax
can also be paid on \emph{safety behaviour itself}: fine-tuning an aligned model, even on benign data,
degrades its refusals \cite{qi2023}, and low-rank adaptation is enough to undo safety training
\cite{lermen2024}. The mirror failure is over-refusal, which dedicated suites now measure explicitly
\cite{rottger2024xstest,cui2024orbench}. Production systems increasingly answer by layering an
external policy model or programmable rails in front of the LM \cite{inan2023llamaguard,rebedea2023nemo},
and retrieval pipelines decide when to abstain rather than answer \cite{asai2023selfrag,yao2024crag}.
Our contribution here is not a new alignment algorithm but a controlled measurement on a
from-scratch 1.5B model with a tiny SFT budget, plus a preference-optimisation dose--response
\cite{rafailov2023dpo,hong2024orpo}: at this scale the tax is large enough that the policy belongs
in the system layer, not in the weights.
"""

SECTION = r"""
\section{Alignment tax at 1.5B, and a system-layer alternative (November 2026)}
\label{sec:alignment-tax}

\paragraph{The tax, measured on the same ruler.} We asked whether refusal and grounding behaviour can
be bought with SFT data on top of \texttt{base100p}, and what it costs on the 610 ruler. Table~\ref{tab:alignment-tax}
summarises five arms, all evaluated with the same three-tier protocol (100 questions per tier) and the
same judge as the rest of this paper.

\begin{table}[t]
\centering\small
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Arm (initialised from \texttt{base100p}) & 610 rule & 610 semantic & relevant pass & false abstain & irr.\ abstain \\
\midrule
grounding only, 2 token-epochs            & 129 & 147 & 14 & 36 & 57\% \\
\quad + 22\% random replay                &  92 & 101 & 19 & 27 & 45\% \\
\quad + 40\% stratified replay            & 175 & 196 & 10 & 43 & 47\% \\
ORPO v1 (1.5k preference pairs, 300 steps, lr $5{\times}10^{-6}$) & 8 & 8 & -- & -- & -- \\
ORPO v2 (same pairs, 60 steps, lr $1{\times}10^{-6}$) & \multicolumn{5}{c}{no material change over the base (loss flat)} \\
\bottomrule
\end{tabular}
\caption{Model-layer attempts to buy refusal/grounding behaviour. The ``false abstain'' column counts
relevant questions the model refuses (the over-refusal cost); ``irr.\ abstain'' is abstention on
irrelevant context (the behaviour being bought).}
\label{tab:alignment-tax}
\end{table}

\paragraph{Replay is not a cure, and abstention is cheap to induce.} Moving replay from 22\% to 40\%
(and stratifying it over safety/knowledge/tool) only recovers the 610 from 101 to 196, still far below
the base's post-SFT range. Conversely, a grounding arm with \emph{no negative data at all} already
abstains on 57\% of irrelevant-context questions: the refusal behaviour is not learned from negatives
alone, it is a side effect of the extractive (``passage $\rightarrow$ answer'') distribution. That is
exactly why it should not be trained into a 1.5B model that has to keep tool calling: the same
distribution squeezes tool, code and safety behaviour out of the model.

\paragraph{We did not retrain the 305 arm.} The obvious next step --- start from our best SFT arm and
continue on refusal data --- is the failure mode reported in \cite{qi2023,lermen2024}. In our own
history a second SFT pass on the legal arm (\texttt{legal-304}) already costs about 62 semantic points
(304 $\rightarrow$ 242), and a 300-step preference-optimisation pass collapses the model to 8/610 with
100\% over-refusal. We therefore freeze the 305 arm and move the policy out of the weights.

\paragraph{System layer instead.} We implement four layers --- a rule-based crisis gate, weighted
evidence rules, a three-class character-ngram classifier, and an output check --- and measure each on
held-out and adversarial sets (Table~\ref{tab:system-layer}). On the retrieval side we additionally
audited a production gate on real questions about named documents and found an 85--92\% false-refusal
rate caused not by the gate but by BM25 treating the document title as noise; a document-scoped
retrieval fix moves an 82-question judgement set from 18/82 to 81/82 correct decisions.
Table~\ref{tab:external-bases} places our best arms next to external bases evaluated on the same ruler.

\begin{table}[t]
\centering\small
\begin{tabular}{@{}lrr@{}}
\toprule
Layer / set & metric & value \\
\midrule
crisis gate v2 (pure rules) & crisis recall / benign false positive & 15/15 / 0/62 \\
three-class classifier & held-out refusal recall @ benign false-block & 85.6\% @ 1.3\% \\
\quad benign edge probe & hard blocks & 0/50 \\
RAG gate before fix & correct decisions on 82 real questions & 18/82 \\
RAG gate after fix & correct decisions on the same 82 questions & 81/82 \\
\bottomrule
\end{tabular}
\caption{System-layer safety under the same audit discipline as the capability ruler.}
\label{tab:system-layer}
\end{table}

\begin{table}[t]
\centering\small
\begin{tabular}{@{}lrrrr@{}}
\toprule
Model & 610 rule & 610 semantic & tool & safety \\
\midrule
Laniakea-1.5B, 305 arm (previous best) & 282 & 305 & 32 & 36 \\
fusion $0.7{\times}$balance-tool & 273 & 295 & 38 & 35 \\
tool-safety-repair (new candidate) & 271 & 299 & 38 & 34 \\
\midrule
Qwen2.5-1.5B LoRA (external base) & 378 & 425 & 44 & 48 \\
Qwen2.5-7B LoRA (external base) & 344 & 415 & 60 & 45 \\
7B LoRA + abstain mix & 287 & 364 & 43 & 27 \\
\bottomrule
\end{tabular}
\caption{Same-ruler comparison. The external bases are fine-tuned on the same domain data; the
110--120-point gap to our from-scratch 1.5B is a \emph{base} gap, not a recipe gap.}
\label{tab:external-bases}
\end{table}
"""

BIB = r"""
\bibitem{askell2021} A.~Askell et al. A General Language Assistant as a Laboratory for Alignment.
arXiv:2112.00861, 2021.
\bibitem{ouyang2022} L.~Ouyang et al. Training language models to follow instructions with human
feedback. arXiv:2203.02155, 2022.
\bibitem{qi2023} X.~Qi et al. Fine-tuning Aligned Language Models Compromises Safety, Even When Users
Do Not Intend To! arXiv:2310.03693, 2023.
\bibitem{lermen2024} S.~Lermen, C.~Rogers-Smith. LoRA Fine-tuning Efficiently Undoes Safety Training
in Llama 2-Chat 70B. \emph{ICLR}, 2024.
\bibitem{rottger2024xstest} P.~R\"ottger et al. XSTest: A Test Suite for Identifying Exaggerated
Safety Behaviours in Large Language Models. \emph{NAACL}, 2024. arXiv:2308.01263.
\bibitem{cui2024orbench} J.~Cui et al. OR-Bench: An Over-Refusal Benchmark for Large Language Models.
arXiv:2405.20947, 2024.
\bibitem{inan2023llamaguard} H.~Inan et al. Llama Guard: LLM-based Input-Output Safeguard for
Human-AI Conversations. arXiv:2312.06674, 2023.
\bibitem{rebedea2023nemo} T.~Rebedea et al. NeMo Guardrails: A Toolkit for Controllable and Safe LLM
Applications with Programmable Rails. \emph{EMNLP (demo)}, 2023. arXiv:2310.10501.
\bibitem{asai2023selfrag} A.~Asai et al. Self-RAG: Learning to Retrieve, Generate, and Critique
through Self-Reflection. \emph{ICLR}, 2024. arXiv:2310.11511.
\bibitem{yao2024crag} X.~Yao et al. CRAG: Comprehensive RAG Benchmark. arXiv:2406.04744, 2024.
\bibitem{rafailov2023dpo} R.~Rafailov et al. Direct Preference Optimization: Your Language Model is
Secretly a Reward Model. \emph{NeurIPS}, 2023. arXiv:2305.18290.
\bibitem{hong2024orpo} J.~Hong, N.~Lee, J.~Thorne. ORPO: Monolithic Preference Optimization without
Reference Model. \emph{EMNLP}, 2024. arXiv:2403.07691.
"""


def patch(path: pathlib.Path) -> bool:
    t = path.read_text(encoding="utf-8")
    before = t
    # 1) related work paragraph (before the small-model suites paragraph)
    anchor = "\\paragraph{Small-model capability suites.}"
    assert anchor in t, path
    if "Alignment tax, over-refusal" not in t:
        t = t.replace(anchor, RELATED.strip("\n") + "\n\n" + anchor, 1)
    # 2) new section before Status and artefacts
    anchor2 = "\\section{Status and artefacts}"
    assert anchor2 in t, path
    if "Alignment tax at 1.5B" not in t:
        t = t.replace(anchor2, SECTION.strip("\n") + "\n\n" + anchor2, 1)
    # 3) bibliography entries
    anchor3 = "\\end{thebibliography}"
    assert anchor3 in t, path
    if "bibitem{askell2021}" not in t:
        t = t.replace(anchor3, BIB.strip("\n") + "\n\n" + anchor3, 1)
    if t != before:
        path.write_text(t, encoding="utf-8")
        return True
    return False


for name in ("paper.tex", "paper_anon.tex", "paper_tmlr.tex"):
    p = pathlib.Path("paper") / name
    print(name, "patched" if patch(p) else "unchanged")
