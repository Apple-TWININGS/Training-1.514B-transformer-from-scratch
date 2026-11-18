# -*- coding: utf-8 -*-
"""把 paper.tex 的「510M 追平 1B」主张删掉，并按当前榜（judge v5.6）对齐（2026-11-18）"""
from __future__ import annotations

import json
import pathlib

R = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch")
TEX = R / "paper" / "paper.tex"
t = TEX.read_text(encoding="utf-8")
d = json.loads((R / "docs/bench/board610.json").read_text(encoding="utf-8"))

OUR_LABEL = {
    "1.5B SFT v4 (56.7% 基座 + 190k)": r"ours 1.5B SFT v4 (56.7\% base, 190k)",
    "1.5B SFT v3 (50% 基座 + 190k)": r"ours 1.5B SFT v3 (50\% base, 190k)",
    "1.5B SFT v2 (50% 基座 + 213k)": r"ours 1.5B SFT v2 (50\% base, 213k)",
    "1.5B SFT v1 (50% 基座 + 194k SFT)": r"ours 1.5B SFT v1 (50\% base, 194k)",
    "armB_S16_B200k_ms5": r"ours 500M ms5",
}


def label(r: dict) -> str:
    m = r["model"]
    if r.get("ours"):
        s = OUR_LABEL.get(m, m)
        return r"\textbf{" + s + "}"
    if r.get("api"):
        m = m.replace("（大模型 API · 锚点）", " (API anchor)").replace("（大模型 API）", " (API)")
    if r.get("partial"):
        m += " (partial)"
    return (m.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
             .replace("（instruct）", " (instruct)"))


def block(old: str, new: str) -> None:
    global t
    assert old in t, old[:80]
    t = t.replace(old, new, 1)


# ---------------------------------------------------------------- 1. 摘要 (ii)
block(r"""\textbf{(ii) A 510M model that matches a 1B model on our ruler, and the reason the gap to a 1.5B
model is data rather than architecture.} Pre-trained on \textbf{10B tokens} and then fine-tuned on 200k rows, our final 510M arm scores
\textbf{131/610} --- the same total as Llama-3.2-1B-Instruct on the same harness, on the 610 total the two are tied at 131, and on the
299-item zero-leak subset the bootstrap gives $p=0.121$ (not separable), even though that model saw
three orders of magnitude more pre-training tokens. For reference: \textbf{37.4\%}
(228/610) for an external 0.5B instruct model and \textbf{43.9\%} (268/610) for a 1.5B model
(Table~\ref{tab:ours610}). Getting there took 40\% of the candidate corpus removed --- whole-corpus
8-gram repetition falls from \textbf{21.5\%} to \textbf{9.2\%} --- while a modern-versus-legacy
architecture swap moves validation loss by $0.246/0.193/0.204$~nat at the 0.5/1.0/1.5B-token
checkpoints of a \emph{single} seed (the noise floor $\pm0.2$~nat is likewise single-seed),
i.e.\ the difference is the same order as the noise. The gap to the 1.5B model is not uniform: it is largest in knowledge (96 vs.\ 44 items)
and smallest in format.""",
r"""\textbf{(ii) A 610-item capability ruler, the audit the judge needed, and where our models actually
land on it.} On a 610-item ruler (v3 285 + tools 125 + knowledge/English/translation 200) our
\textbf{1.5B} SFT arm scores \textbf{209/610 (34.3\%)}, within three items of
Llama-3.2-1B-Instruct (\textbf{206}) on the same harness --- a tie inside judge noise. Our
\textbf{510M} arm, pre-trained on \textbf{10B tokens} and fine-tuned on 200k rows, scores
\textbf{168/610 (27.5\%, judge v5.2)}, 38 items below that model: \emph{we therefore no longer
claim that a 510M trunk matches a 1B model}, and we report the size that does (1.5B) instead of the
one that does not. The strongest downloadable 1--1.7B checkpoints on the same ruler score
\textbf{388} (Qwen2.5-1.5B) and \textbf{392} (Qwen3-1.7B), so the remaining gap is pre-training
data, not post-training. Building the ruler required eleven checker fixes, each triggered by a real
generation; together they move the same answers by \textbf{15--30 points} (one API model
403 $\rightarrow$ 532), which is larger than the gaps between most board entries, so judge versions
are reported per row (Table~\ref{tab:ours610}). Getting to 209/610 also took 40\% of the candidate
corpus removed --- whole-corpus 8-gram repetition falls from \textbf{21.5\%} to \textbf{9.2\%} ---
while a modern-versus-legacy architecture swap moves validation loss by
$0.246/0.193/0.204$~nat at the 0.5/1.0/1.5B-token checkpoints of a \emph{single} seed (the noise
floor $\pm0.2$~nat is likewise single-seed), i.e.\ the difference is the same order as the noise.
The gap to the 1.5B external model is not uniform: it is largest in knowledge (72/87 vs.\ 40/87) and
tool use (62/125 vs.\ 43/125).""")

# --------------------------------------------------- 2. 贡献第三条
block(r"""\item \textbf{A 510M model that matches a 1B model on our capability ruler.} The final arm scores \textbf{131/610}, the same total as Llama-3.2-1B-Instruct (131/610) on the
same harness; the 299-item bootstrap cannot separate the two ($p=0.121$). The comparison is
between a 510M trunk \textbf{pre-trained on 10B tokens} and then SFT'd on 200k rows, and a
1.2B model pre-trained on three orders of magnitude more tokens. It is the best of eleven 510M
arms we trained (Table~\ref{tab:ours-610-ablation}).""",
r"""\item \textbf{A capability ruler, its judge audit, and an honest reading of where we stand.}
Our 1.5B SFT arm reaches \textbf{209/610 (34.3\%)}, within three items of Llama-3.2-1B-Instruct
(\textbf{206}) on the same harness --- inside judge noise. Our 510M arm scores \textbf{168/610}
and sits 38 items below it, so we make no size-matching claim for the small trunk; the 1.5B arm is
the one that ties a 1B model. Eleven checker bugs, each found on a real generation, move the same
answers by \textbf{15--30 points} (deepseek-flash 403 $\rightarrow$ 532) --- larger than the gaps
between most board entries --- which is why judge versions are published per row
(Table~\ref{tab:ours610}).""")

# --------------------------------------------------- 3. tab:ours610
block(r"""\begin{table}[h]
\centering\small
\begin{tabular}{lrrr}
\toprule
Model & 610 (all) & knowledge /200 & tool /125 \\
\midrule
Qwen2.5-1.5B-Instruct (external) & 268 (\textbf{43.9\%}) & 96 & 41 \\
Qwen2.5-0.5B-Instruct (external) & 228 (\textbf{37.4\%}) & 78 & 38 \\
Hunyuan-0.5B-Instruct (external) & 184 (\textbf{30.2\%}) & 71 & 27 \\
MiniCPM-1B-sft (external)        & 183 (30.0\%) & 64 & 30 \\
Qwen3.5-0.8B-base (external)     & 180 (29.5\%) & 57 & 4 \\
Llama-3.2-1B-Instruct (external) & 131 (21.5\%) & 47 & 11 \\
\midrule
\textbf{ours ms5} (510M)         & \textbf{131 (21.5\%)} & 44 & 20 \\
\bottomrule
\end{tabular}
\caption{The 610-item ruler, external reference points. These are the numbers quoted in the
abstract; each is regenerated by the same harness, the same prompt template and the same
keyword judges as our arms, with training stopped. The 21.5\% row is the arm discussed throughout --- a 510M trunk pre-trained on 10B tokens
plus 200k SFT rows; the Llama-3.2-1B-Instruct row (131) is the one the abstract's \emph{matches} claim refers to, and the two are not separable under the 299-item bootstrap; the 1.5B reference (43.9\%) is 2.0$\times$ our score, and the gap is largest in
knowledge (96 vs.\ 44) rather than in format.}
\label{tab:ours610}
\end{table}""",
r"""\begin{table}[h]
\centering\small
\begin{tabular}{llrrrr}
\toprule
Model & judge & 610 (all) & v3 /285 & tool /125 & supp /200 \\
\midrule
Qwen3-1.7B (external)              & v5.6 & 392 (64.3\%) & 178 & 61 & 136 \\
Qwen2.5-1.5B-Instruct (external)   & v5.6 & 388 (63.6\%) & 185 & 62 & 141 \\
Qwen3.5-0.8B-instruct (external)   & v5.6 & 357 (58.5\%) & 173 & 55 & 129 \\
MiniCPM4-0.5B (external)           & v5.6 & 297 (48.7\%) & 160 & 43 &  94 \\
Llama-3.2-1B-Instruct (external)   & v5.6 & 206 (33.8\%) & 133 & 16 &  57 \\
Hunyuan-0.5B-Instruct (external)   & v5.6 & 224 (36.7\%) & 105 & 22 &  97 \\
Gemma-3-270M-it (external)         & v5.6 & 133 (21.8\%) &  97 &  4 &  32 \\
\midrule
\textbf{ours 1.5B SFT v4}          & v5.6 & \textbf{209 (34.3\%)} & 104 & 43 & 62 \\
\textbf{ours 500M ms5}             & v5.2 & \textbf{168 (27.5\%)} &  99 & 16 & 53 \\
\bottomrule
\end{tabular}
\caption{The 610-item ruler, current state (2026-11-18). Every row is regenerated by the same
harness (greedy decoding, 3-gram ban, per-item checker); the \emph{judge} column names the checker
build, because re-scoring the same generations across builds moves them by 15--30 points. Our 1.5B
SFT arm (209) and Llama-3.2-1B-Instruct (206) are 3 items apart, i.e.\ tied inside judge noise; the
510M arm (168) is 38 items below. The 1.5B external references are 2.3$\times$ our 1.5B arm, and the
gap is largest in knowledge (72/87 vs.\ 40/87) and tool use (62/125 vs.\ 43/125) rather than in
format (6/15 vs.\ 2/15). Board source and per-item answers: \texttt{docs/bench/board610.json} and
\texttt{docs/bench/answers/}.}
\label{tab:ours610}
\end{table}""")

# --------------------------------------------------- 4. sec:board-final + tab:finalboard
ours = sorted([r for r in d["rows"] if r.get("ours")], key=lambda r: -(r["total"] or 0))[:5]
ext = sorted([r for r in d["rows"] if not r.get("ours")], key=lambda r: -(r.get("total") or 0))[:20]
sel = sorted(ours + ext, key=lambda r: -(r["total"] or 0))
rows_tex = "\n".join(f"{label(r):58s} & {r['judge']:7s} & {r['total']:3d} & {r['rate']:4.1f}\\% \\\\"
                     for r in sel)

old_board_head = r"""Table~\ref{tab:finalboard} places our best fine-tune against thirteen public models
and five commercial APIs on the same 610-item ruler, all scored with the final judge.
We restrict our own entries to the five strongest checkpoints; the rest of the board
is external.

\begin{table}[t]
\centering
\caption{Final board (judge v5.5, November 2026). Ours in bold. ``partial'' rows had
incomplete answer archives and are not ranked.}
\label{tab:finalboard}
\small
\begin{tabular}{lrr}
\toprule
Model & 610 & Rate \\
\midrule
deepseek-flash (API anchor)      & 532 & 87.2\% \\
kimi-k3 (API)                    & 518 & 84.9\% \\
claude-opus-5-5 (API)            & 509 & 83.4\% \\
glm-5.3 (API)                    & 505 & 82.8\% \\
gemini-3.8-flash (API)           & 480 & 78.7\% \\
qwen3.6-35b-a3b (API)            & 439 & 72.0\% \\
Qwen2.5-1.5B-Instruct            & 340 & 55.7\% \\
Qwen2.5-0.5B-Instruct            & 301 & 49.3\% \\
MiniCPM-1B-sft (partial, 487/610)& 263 & 43.1\% \\
deepseek-v4-pro (partial)        & --- & --- \\
\textbf{1.5B SFT v3 (ours, 50\% base)} & \textbf{195} & \textbf{32.0\%} \\
Hunyuan-0.5B-Instruct            & 183 & 30.0\% \\
\textbf{1.5B SFT v2 (ours)}      & \textbf{177} & \textbf{29.0\%} \\
\textbf{1.5B SFT v1 (ours)}      & \textbf{169} & \textbf{27.7\%} \\
\textbf{ms5 (ours, 500M)}        & \textbf{168} & \textbf{27.5\%} \\
\textbf{ms14 (ours, 500M)}       & \textbf{157} & \textbf{25.7\%} \\
Llama-3.2-1B-Instruct            & 131 & 21.5\% \\
Gemma-3-270M-it                  & 115 & 18.9\% \\
BitNet-b1.58-2B-4T               & 88  & 14.4\% \\
MiniCPM4-0.5B                    & 78  & 12.8\% \\
\bottomrule
\end{tabular}
\end{table}"""

new_board_head = (r"""Table~\ref{tab:finalboard} places our five strongest checkpoints against twenty external models
on the same 610-item ruler. Nine of the externals are commercial APIs, kept as anchors rather than
as targets: their spread (72--87\%) is already close to judge noise. Every row names its judge build.
Ours are bold.

\begin{table}[t]
\centering
\caption{Current board (2026-11-18). The \emph{judge} column matters: builds are not
interchangeable, and re-scoring the same generations moves them by 15--30 points. Ours in bold.
Rows with an older judge build (v5 / v5.2 / v5-exec) are kept because the answer archives predate the
final checker; they are not strictly comparable to the v5.6 rows and are marked accordingly.}
\label{tab:finalboard}
\small
\begin{tabular}{llrr}
\toprule
Model & judge & 610 & Rate \\
\midrule
""" + rows_tex + r"""
\bottomrule
\end{tabular}
\end{table}""")
block(old_board_head, new_board_head)

# --------------------------------------------------- 5. 表后的三点观察
block(r"""Three observations. (i) Our three fine-tunes form a monotone line, 169 $\rightarrow$
177 $\rightarrow$ 195, i.e.\ the post-training recipe is improving, but the absolute
level sits below a released 0.5B instruct model on this ruler. (ii) The gap to
Qwen2.5-1.5B (340) is driven almost entirely by knowledge and domain items, which are
pre-training-token-bound; on the procedural dimensions the ordering inverts. (iii) A
commercial-API anchor at 532 is not a fair target for a 1.5B model trained on 36B
tokens; it is there to calibrate how much of the ruler's headroom a small model
leaves unused.""",
r"""Four observations. (i) Our fine-tunes form a monotone line, 169 $\rightarrow$ 177 $\rightarrow$
195 $\rightarrow$ 209; the post-training recipe is still improving, and 209 ties
Llama-3.2-1B-Instruct (206) inside judge noise. (ii) The 510M trunk is 41 items below our own 1.5B
arm (168 vs.\ 209) and 38 below Llama-3.2-1B, so at 10B pre-training tokens the small model does
\emph{not} reach 1B behaviour --- the earlier tie was an artefact of a lenient checker, not a
property of the model. (iii) The gap to Qwen2.5-1.5B (388) is driven almost entirely by knowledge
(72/87 vs.\ 40/87) and tool use (62/125 vs.\ 43/125), both pre-training-token-bound; on emotional
response we are level (10/18 each) and on code the two are within one item (10/25 vs.\ 9/25).
(iv) A commercial-API anchor at 532 is not a fair target for a 1.5B model trained on 36B tokens; it
is there to calibrate how much of the ruler's headroom a small model leaves unused.""")

# --------------------------------------------------- 6. status: 进度与 ms5 口径
block(r"""writing the run is \textbf{44\%} through this budget (15.82B tokens seen, 21{,}183 token/s
sustained, validation loss 3.13; Figure~\ref{fig:val}).""",
r"""writing the run is \textbf{60.0\%} through this budget (21.59B tokens seen, step 109{,}820 of
183{,}105, 21{,}448 token/s sustained; Figure~\ref{fig:val}).""")

block(r"""arm \texttt{ms5} (200k rows, 131/610) is the number quoted throughout.""",
r"""arm \texttt{ms5} (200k rows) scores \textbf{168/610} under the current judge (v5.2) and
131/610 under the original one (v3, 2026-11-13); the board quotes 168 and the older number is kept
only where it labels a v3-era table.""")

# --------------------------------------------------- 7. discussion: ms5/ms13b
block(r"""The three 0.5B experiments together give the trade-off in one line: ms5 (200k rows) scores 131/610 with 4/20 traps;""",
r"""The three 0.5B experiments together give the trade-off in one line: ms5 (200k rows) scores 131/610 under judge v3 (168/610 under v5.2) with 4/20 traps;""")

TEX.write_text(t, encoding="utf-8")
print("paper.tex 已改，长度", len(t))
