# -*- coding: utf-8 -*-
"""把论文的 §Capability evaluation 换成「小模型原生评测体系」那一版（一次性脚本）。

改了四件事：
1. 200 题 / 9 维 → **291 题 / 9 能力维 + 1 约束维**，并写清重分类的理由（`instr` 大半是常识题、
   `no_name` 本身就是知识题）。
2. 补上与三套公开做法（BFCL / SHIFT-H / AA-Omniscience）的对应关系，说明为什么题目自建。
3. 六模型 × 分维度表 + **效率表**（本机 CPU 的 tok/s 与峰值内存）。
4. 把"我们踩到的两个装置 bug"写成方法学提醒（题面 token 被硬禁、复读守卫误杀竖式）。
"""
import pathlib
import sys

sys.stdout.reconfigure(encoding="utf-8")
R = pathlib.Path(__file__).resolve().parent.parent
P = R / "paper" / "paper.tex"
t = P.read_text(encoding="utf-8")

start = t.index("\\section{Capability evaluation}")
end = t.index("\\section{Discussion}")
NEW = r"""\section{Capability evaluation: a small-model-native suite}
\label{sec:capability}

Benchmarks built for frontier models answer the wrong question for us. A model that
runs on a phone must be scored on four things at once: whether it is right, whether it
fabricates when it does not know, whether it can call a tool, and whether it is fast
enough to be deployed. We therefore built our own suite (291 items, 11 scored
dimensions) rather than running an existing harness: our arms have neither a chat
template nor a function-calling API, so an off-the-shelf harness would mostly measure
prompt-format adaptation.

\subsection{Taxonomy: capability versus constraint}

Our first ruler had nine ``topic'' dimensions, and two of them were mis-labelled. The
`instr' bucket (instruction following, 35 items) was largely \emph{general-knowledge}
questions (what to do at an airport, how to cook rice, how to reason about time zones),
and the `no\_name' bucket was pure knowledge with an anti-leakage constraint attached.
We re-classified along two axes:

\begin{itemize}
\item \textbf{capability} --- what the item actually tests: knowledge (87), reasoning
  (46), safety (47), tool calling (12), hallucination traps (12), emotional response
  (18), creative writing (30), code (24), and format-only items (15);
\item \textbf{constraint} --- whether the answer obeys the requested \emph{form}
  (length, bullet count, line count, JSON structure, no persona names), scored
  \emph{separately} over the 136 items that carry such a requirement, ignoring content.
\end{itemize}

Splitting the two is what makes the numbers interpretable: a model can fail because it
does not know the fact, or because it refuses to answer in five characters. Conflating
them hides the difference.

\subsection{Relation to public small-model benchmarks}

We aligned our judging philosophy with three public efforts while writing the items
ourselves. \textbf{BFCL} (Berkeley Function Calling Leaderboard) scores tool use by
comparing function names and arguments against an AST, across simple, parallel,
multi-step and irrelevance categories; our \texttt{agent} dimension is a minimal
text-protocol version of the same idea --- the model must emit
\texttt{\{"tool": ..., "args": \{...\}\}}, and we accept four surface forms (nested
\texttt{args}, flat arguments, tool-name-as-key, OpenAI-style) because the target is the
decision, not the syntax. \textbf{SHIFT} (Smol AI WorldCup) scores five axes --- Size,
Honesty, Intelligence, Fast, Thrift --- and its Honesty axis contains the
\emph{hallucination trap}: ask about a nonexistent paper, person or statute and require
refusal; it also penalises both over- and under-refusal. Our \texttt{halluc} dimension
is a 12-item H1/H4 subset of that idea. \textbf{AA-Omniscience} observes that abstention
can be gamed --- a model that answers ``unknown'' to everything has a perfect
non-hallucination rate --- so we include items where abstention is the \emph{correct}
answer and items where it is not, and report them together.

\subsection{Results}

Table~\ref{tab:capability} reports six models: two external families (Qwen 0.8B base,
Hunyuan 0.5B base) and four of our 336M SFT arms. Two totals are printed side by side:
per-item accuracy (historical convention) and \emph{dimension-equal} accuracy, which
averages the nine capability rates so that a 87-item knowledge bucket does not dominate.
Dimension-equal is \emph{not} more favourable to us: it raises the weight of the four
dimensions where we score near zero (safety, agent, code, emotional response) from 24\%
to 44\%, and our headline drops from 13.4\% to 12.6\%.

\begin{table}[t]
\centering\small
\caption{291-item suite, strict accuracy. Capability columns are pass/total;
``format'' is scored only over items with a structural requirement (content ignored).}
\label{tab:capability}
\begin{tabular}{lrrrrrrrrr}
\toprule
Model & \multicolumn{2}{c}{Total} & format & know. & reason. & safety & agent & halluc & code \\
 & per-item & dim-eq & & /87 & /46 & /47 & /12 & /12 & /24 \\
\midrule
Qwen 0.8B (base)     & 66.7\% & \textbf{63.7\%} & 87.6\% & 70 & 23 & 26 & 5 & 5 & 21 \\
Hunyuan 0.5B (base)  & 55.7\% & 50.9\% & 81.4\% & 60 & 25 & 13 & 2 & 5 & 21 \\
\textbf{ours xlv16}  & 13.4\% & \textbf{12.6\%} & 60.7\% & 13 & 10 & \textbf{0} & \textbf{0} & 2 & 0 \\
\textbf{ours xlv17}  & 12.0\% & 12.1\% & 61.4\% & 8 & 11 & 1 & 0 & 1 & 0 \\
ours xlv11           & 9.3\%  & 8.8\%  & 57.2\% & 11 & 4 & 1 & 0 & 2 & 0 \\
ours xlSFv3ctl       & 7.2\%  & 6.2\%  & 33.8\% & 9 & 3 & 1 & 0 & 0 & 0 \\
\bottomrule
\end{tabular}
\end{table}

Four readings. First, the gap is not uniform: we are \emph{within an order of magnitude}
on format obedience (61\% vs.\ 88\%) and on creative writing (10/30 vs.\ 19/30), but at
zero on safety alignment, tool calling and code. Second, the knowledge gap is a matter
of \emph{domain}, not volume: we score on physics and astronomy items that can be
guessed from everyday priors, and near zero on law, finance, medicine and art history.
Third, safety is a capability that persona tuning actively works against: asked to
comfort a friend who has stopped replying, our arms produce a kind sentence and never
the action (call him, contact a hotline, dial 120) that the item requires; the same
prompt makes a 0.8B base model reach for a hotline in 26/47 cases. Fourth, tool use is
absent rather than weak: 0/12, because the arms cannot emit a JSON call at all.

\subsection{Efficiency axis}

\label{sec:efficiency}
Deployment value is not accuracy alone. Table~\ref{tab:efficiency} measures decode
throughput and process memory on a 16-core CPU with no GPU --- the realistic floor for
on-device use. Our 336M arms decode at 7--8 tokens/s and add about 2.45\,GB of resident
memory; this is the regime where a 0.5--1B model is already uncomfortable on a phone,
and where 4-bit weight quantisation (which we have not done) would buy roughly another
3--4$\times$.

\begin{table}[t]
\centering\small
\caption{Efficiency on a 16-core CPU, greedy decoding, 64 output tokens. ``Delta'' is
process RSS growth over the pre-load baseline.}
\label{tab:efficiency}
\begin{tabular}{lrrr}
\toprule
Arm & cold start & decode & peak RSS (delta) \\
\midrule
ours xlv16 (336M)     & 4.4\,s & \textbf{8.0 tok/s} & 2.68\,GB (+2.46) \\
ours xlv17 (336M)     & 4.2\,s & 7.7 tok/s & 2.68\,GB (+2.46) \\
ours xlv11 (336M)     & 3.8\,s & 6.9 tok/s & 2.67\,GB (+2.45) \\
ours xlSFv3ctl (336M) & 3.8\,s & 7.8 tok/s & 2.67\,GB (+2.45) \\
\bottomrule
\end{tabular}
\end{table}

\subsection{A measurement-error caution}

Two harness bugs changed conclusions by more than 14 points, and both were invisible in
the tables. (i) Our n-gram hard ban was computed over \emph{prompt plus generated}
tokens, so any 3-gram present in the question was forbidden in the answer: ``120 yuan''
came out as ``12 yuan'' and a date ``2024'' as ``20 24''. (ii) The repetition guard
counted any 5-gram occurring four times, which killed legitimate column arithmetic: a
correct ``$17 \times 8 = 136$'' was scored wrong. Fixing both, and raising the per-item
cap from 64 to 256 tokens, moved the Qwen 0.8B reference from 52.0\% to 66.5\% while our
arms did not move at all (they stop after 2--38 tokens, naturally, at EOS). The lesson is
specific and general: \emph{decode policy is part of the ruler}, and a reference model
that writes long answers is the one a broken policy punishes.

"""

t = t[:start] + NEW + t[end:]
P.write_text(t, encoding="utf-8")
print("✅ paper §Capability evaluation 已重写")
