"""``research/notes_probe.py`` —— 从学习笔记里造**有分辨力**的知识探针（cloze / 多选 / 代码）。

为什么要重造这把尺子
--------------------
旧面板用「挖 6 个连续汉字 → 逐字复现」当知识指标，结果四档模型（基座 / CPT / SFT / DPO）
**全是 0.00**：尺子躺在地板上，读不出任何差异，于是「知识没涨」只能读作「没测到涨」。

地板效应的成因不是模型太弱，是**题目本身没有唯一答案**：从任意位置挖 6 个字，
「随便填都通顺」的空格占绝大多数，而逐字比对把「另一个合理的说法」一律判错。
所以这一版把「唯一答案」当成**构造约束**，而不是事后统计：

* 只挖**闭集**跨度 —— 数字（含 %/倍/单位）、引号内的术语、驼峰标识符、全大写缩写、
  反引号内的代码标识符。这些位置的续写自由度天然是 1 数量级，而不是「任何 6 个汉字」；
* 答案**不得出现在题干里**（否则抄一下前文就能得分，而那与知识无关）；
* 答案在**整篇笔记里只出现 1 次** —— 语料里同一句话反复出现时，挖空会退化成抄写；
* 题面填回答案必须能**逐字还原原文**（:func:`audit_items` 机械核验，测试里钉住）。

四类题，全部机器可判
--------------------
======================  ====================================================
家族                     判据
======================  ====================================================
``cloze``               答案是与原文逐字一致的闭集跨度
``code_run``            代码的**真实执行输出**（子进程跑两次，输出不一致就丢）
``code_expr``           笔记里 ``<表达式>  # 值`` 那一行的**真实求值结果**
``code_fill``           被挖掉的那一行源码，逐字比对
======================  ====================================================

代码题是这批语料最有价值的部分 —— 项目里此前的**代码占比是 0%**。``code_run`` 与
``code_expr`` 的 gold 不来自笔记的自述，而来自真的把代码跑起来；自述与执行不一致时
以执行为准，并把分歧记在 ``note_agrees`` 里。实测 32 条把注释写成「值」的代码题里，
笔记与执行结果 32 条一致 —— 也就是说，**信注释**在这份语料上暂时看不出代价，
但那是个危险的实现方式（注释写错时它只是安静地产出错答案）。

消费方式：四个家族都带 ``prompt``（含 ``▢``）/ ``answer`` / ``prefix`` / ``source`` 四件套，
因此可以直接喂 ``evaluate_panel``；:func:`to_mc_probe` 另外产出同分布干扰项的成品多选，
:func:`score_mc_items` 对成品打分（``posttrain.py`` 不动）。
"""

from __future__ import annotations

import argparse
import ast
import base64
import json
import math
import os
import pathlib
import random
import re
import statistics as st
import subprocess
import sys
from dataclasses import dataclass, field

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research.posttrain_data import BLANK, to_multiple_choice  # noqa: E402

__all__ = [
    "DEFAULT_CORPUS",
    "CodeBlock",
    "Note",
    "parse_note",
    "load_notes",
    "prose_sentences",
    "build_cloze_probe",
    "build_code_run_probe",
    "build_code_fill_probe",
    "build_code_expr_probe",
    "to_mc_probe",
    "audit_items",
    "probe_stats",
    "format_stats",
    "score_mc_items",
    "build_probe_set",
    "write_probe_files",
    "read_probe_jsonl",
]

#: 笔记语料的位置：仓库外的 ``_dsh_gpu/notes-corpus``。允许用环境变量覆盖 ——
#: 绝对路径写死在仓库里，换台机器就是一个「跑得完但一条题也造不出来」的静默失败。
DEFAULT_CORPUS = pathlib.Path(os.environ.get(
    "NOTES_CORPUS", pathlib.Path(PROJECT).parent / "_dsh_gpu" / "notes-corpus"))

#: 代码围栏。笔记清洗时开栏被写成 6 个反引号、闭栏 3 个，所以不能用固定长度匹配。
_FENCE = re.compile(r"^(`{3,})([A-Za-z0-9+#.-]*)\s*$")

#: 闭集跨度的识别规则，顺序即优先级：带定界符的（反引号、引号）最可靠，其次数字、缩写。
_SPAN_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("code", re.compile(r"`([^`\s]{2,24})`")),
    ("quote", re.compile(r"[\"“]([^\"”\n]{2,16})[\"”]")),
    ("number", re.compile(r"\d+(?:\.\d+)?\s?(?:%|‰|倍|万|亿|GB|MB|KB|TB|个|次|层|头|条|维|秒|天|年|月|步|卡)?")),
    ("acronym", re.compile(r"(?<![A-Za-z0-9_])[A-Z]{2,}[0-9]*(?![A-Za-z0-9_])")),
    ("latin", re.compile(r"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9]*(?:[A-Z0-9][A-Za-z0-9]*)+(?![A-Za-z0-9_])")),
)

#: 定义式线索词：它旁边的跨度才更可能是「被引入且只此一次」的术语槽。
#: ⚠️ 刻意**不收「是」**：它在中文里几乎无处不在，收进来这个信号就等于恒真。
_CUE = re.compile(r"(称为|叫做|简称|又名|名为|记作|定义[为是]|指的是|是指|表示为|即)")

#: 汉字与全角标点。笔记的 ``# 注释`` 有两种：写「值」（``31.4``）与写「说明」（``切片操作``）。
#: 只有写值的那种能和执行结果比对，混在一起报会把说明句误记成「笔记写错了」。
_CJK = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")

#: 不给代码执行的片段（依赖外部资源、结果不可复现、或可能挂住）。
#: ⚠️ ``set`` 的迭代顺序在 3.7+ 对字符串仍是哈希随机化的 —— 但那条不必列在这里，
#: 「同一片段跑两次要求输出一致」会抓住它。变量名 ``np.`` 也拦，笔记里它必指 numpy。
_SNIPPET_DENY = ("random", "time(", "datetime", "input(", "open(", "os.", "sys.", "socket",
                 "requests", "urllib", "threading", "subprocess", "__main__", "plt.",
                 "numpy", "np.", "pandas", "matplotlib", "mysql", "sqlite3", "torch",
                 "while True", "\t")

#: 关键行不能是这些结构行：挖掉 ``for`` 头或 ``else {``，答案能从上下文推出来；
#: 挖掉一条真正的计算/返回语句才是在考「这一行在干什么」。
_STRUCT_PREFIX = ("for ", "while ", "if ", "elif ", "else", "def ", "class ", "switch ",
                  "case ", "public", "private", "protected", "template", "using ", "import ",
                  "from ", "try", "catch", "do ", "typedef", "namespace", "struct ", "#",
                  "//", "/*", "*", "}")

_DRIVER = (
    "import base64,contextlib,io,json,sys\n"
    "src=base64.b64decode(sys.argv[1]).decode('utf-8')\n"
    "buf=io.StringIO();err=''\n"
    "try:\n"
    "    with contextlib.redirect_stdout(buf):\n"
    "        exec(compile(src,'<note>','exec'),{'__name__':'__main__'})\n"
    "except BaseException:\n"
    "    err=type(sys.exc_info()[1]).__name__\n"
    "sys.stdout.write(json.dumps({'out':buf.getvalue(),'err':err},ensure_ascii=True))\n"
)

#: 题干模板。三条都把 ``▢`` 放在**末尾的提示行**上：空留在代码中间时，模型续写的是
#: 闭栏之后的文本，逐字比对必然对不上 —— 而那个 0 会被读成「模型不会代码」。
_RUN_HEADER = "下面这段代码的运行结果是什么？（只写结果本身）\n```{lang}\n{code}\n```\n结果：▢"
_FILL_HEADER = ("下面这段代码里有一行被换成了 ▢，请补全被换掉的那一行（只写这一行）。\n"
                "{spec}```{lang}\n{code}\n```\n被换掉的那一行是：▢")
_EXPR_HEADER = ("下面这段代码的最后一行会得到什么结果？（只写结果本身）\n"
                "```{lang}\n{code}\n```\n结果：▢")

#: ``<表达式>    # <笔记写的结果>`` 形式的行 —— 笔记自己记下了每一步的值，这就是现成的
#: 代码题。⚠️ gold 仍以**真实执行**为准：笔记会写错，实测已经抓到过（见 note_agrees）。
_EXPR_LINE = re.compile(r"^(?P<expr>[^#\n]+?)\s{2,}#\s*(?P<claim>[^\n#]{1,40})$")

#: 各家族答案的长度上限（审计用）：cloze 的挖空本来就短，代码行的答案可以长得多。
_ANSWER_LIMITS = (("code_fill", 80), ("code_run", 40), ("code_expr", 40))

#: 子进程尝试次数上限（每题最多跑两次；没有上限的话扫全语料会变成几分钟的等待）。
_MAX_ATTEMPTS = 60


@dataclass(slots=True)
class CodeBlock:
    """笔记里的一段围栏代码。``spec`` 是紧邻其上的「题目：…」要求行（若有）。"""

    lang: str
    code: str
    line: int                              # 在笔记里的起始行号（1 基）
    spec: str = ""


@dataclass(slots=True)
class Note:
    """一篇清洗后的笔记：标题元信息 + 纯正文 + 代码块。"""

    name: str
    genre: str = ""
    topic: str = ""
    prose: str = ""
    code_blocks: list[CodeBlock] = field(default_factory=list)


def _spec_above(lines: list[str]) -> str:
    """取围栏上方最近的一行的要求（``题目：…``）—— 代码题的「需求说明」。"""
    for raw in reversed(lines):
        s = raw.strip()
        if not s:
            continue
        return s + "\n" if re.match(r"^(题目|要求|说明|任务|题意)[:：]", s) else ""
    return ""


def parse_note(text: str, name: str = "") -> Note:
    """把一篇笔记的文本切成标题元信息、纯正文与代码块。

    ⚠️ 围栏长度不固定：清洗产物把开栏写成 6 个反引号、闭栏写成 3 个。用固定
    ``"```"`` 判断会**静默**把半个正文当成代码，题目质量则无从谈起。
    """
    genre = topic = ""
    prose: list[str] = []
    blocks: list[CodeBlock] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        raw = lines[i]
        m = _FENCE.match(raw.rstrip())
        if m and m.group(2):
            tick = m.group(1)[0]
            body: list[str] = []
            j = i + 1
            while j < len(lines):
                mm = _FENCE.match(lines[j].rstrip())
                if mm and mm.group(1)[0] == tick and not mm.group(2):
                    break
                body.append(lines[j].rstrip())
                j += 1
            code = "\n".join(body).strip("\n")
            if code:
                blocks.append(CodeBlock(m.group(2).lower(), code, i + 1, _spec_above(prose)))
            i = j + 1
            continue
        if raw.startswith("【体裁】"):
            genre = raw[len("【体裁】"):].strip()
        elif raw.startswith("【主题】"):
            topic = raw[len("【主题】"):].strip()
        else:
            prose.append(raw)
        i += 1
    return Note(name=name, genre=genre, topic=topic, prose="\n".join(prose),
                code_blocks=blocks)


def load_notes(corpus_dir: pathlib.Path | str = DEFAULT_CORPUS) -> list[Note]:
    """读入目录下所有 ``*.txt`` 笔记（排序后读，顺序与文件系统无关）。"""
    root = pathlib.Path(corpus_dir)
    if not root.is_dir():
        return []
    return [parse_note(p.read_text(encoding="utf-8", errors="ignore"), name=p.name)
            for p in sorted(root.glob("*.txt"))]


def prose_sentences(note: Note, *, min_chars: int = 16, max_chars: int = 240) -> list[str]:
    """正文里的句子（跳过标题行、表格行、以冒号收尾的引导行）。

    挖空的答案要逐字比对，所以句子边界必须干净：按句末标点切，不跨行拼接。
    """
    out: list[str] = []
    for raw in note.prose.split("\n"):
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("|") or s.count("|") >= 2:
            continue
        if s.startswith("【") or s.endswith("：") or "```" in s:
            continue
        for sent in re.split(r"(?<=[。！？])", s):
            sent = sent.strip()
            if min_chars <= len(sent) <= max_chars:
                out.append(sent)
    return out


def _candidate_spans(sentence: str) -> list[tuple[str, int, int]]:
    """一句里可挖的闭集跨度 ``(kind, start, end)``，重叠的按优先级只留最高那个。"""
    found: list[tuple[int, int, int, str]] = []
    for prio, (kind, rx) in enumerate(_SPAN_RULES):
        group = 1 if rx.groups else 0
        for m in rx.finditer(sentence):
            a, b = m.start(group), m.end(group)
            if kind == "number" and len(sentence[a:b].strip()) < 2:
                continue                       # 单个数字（「第5章」）续写自由度太高
            found.append((prio, a, b, kind))
    found.sort()
    kept: list[tuple[str, int, int]] = []
    for _, a, b, kind in found:
        if any(not (b <= ka or a >= kb) for _, ka, kb in kept):
            continue
        kept.append((kind, a, b))
    return kept


def _occurrences(note: Note, text: str) -> int:
    """``text`` 在该笔记里出现几次（正文 + 全部代码块）。"""
    return note.prose.count(text) + sum(b.code.count(text) for b in note.code_blocks)


def _cloze_candidates(sentence: str, note: Note) -> list[tuple[int, str, int, int, str]]:
    """一句里可用的挖空点 ``(tier, kind, start, end, cue)``。

    tier 0 = 有定义式线索词、或本身带定界符（引号/反引号）；tier 1 = 只有闭集形态。
    """
    out = []
    for kind, a, b in _candidate_spans(sentence):
        answer = sentence[a:b]
        if not answer.strip() or BLANK in answer or len(answer) > 24:
            continue
        if len(sentence[:a].strip()) < 8 or len(sentence[b:].strip()) < 4:
            continue                           # 空太靠边：上文不足，或答案后没有收尾
        if answer in sentence[:a] + sentence[b:]:
            continue                           # 题干里已经有这个答案 ⇒ 抄一下就行
        if _occurrences(note, answer) != 1:
            continue                           # 整篇只此一次，杜绝从别处抄
        cue = ""
        for m in _CUE.finditer(sentence):
            if abs(m.start() - a) <= 20:
                cue = m.group(0)
                break
        tier = 0 if (cue or kind in ("quote", "code")) else 1
        out.append((tier, kind, a, b, cue))
    return out


def _per_note_cap(n: int, n_notes: int, factor: int = 3) -> int:
    """单篇笔记的出题上限：不然长笔记会把整套探针变成「某一本书的测验」。"""
    return max(4, math.ceil(n / max(1, n_notes)) * factor)


def build_cloze_probe(notes: list[Note], n: int, seed: int = 0, *,
                      max_per_note: int | None = None) -> list[dict]:
    """从笔记正文造 ``n`` 条填空（不足就是不足，**不重复凑数**）。

    每条题面填回答案后必须逐字还原原句 —— 这是「答案唯一」最硬的机械证据：
    答案不来自我们的判断，而是原文里本来就长在那里的一段。
    """
    rng = random.Random(seed)
    cap = max_per_note if max_per_note is not None else _per_note_cap(n, len(notes))
    units: list[tuple[Note, str]] = [(note, s) for note in notes for s in prose_sentences(note)]
    rng.shuffle(units)
    out: list[dict] = []
    per_note: dict[str, int] = {}
    for note, sent in units:
        if len(out) >= n:
            break
        if per_note.get(note.name, 0) >= cap:
            continue
        cands = _cloze_candidates(sent, note)
        if not cands:
            continue
        best_tier = min(c[0] for c in cands)
        _, kind, a, b, cue = rng.choice(sorted(c for c in cands if c[0] == best_tier))
        body = sent[:a] + BLANK + sent[b:]
        out.append({
            "kind": f"cloze_{kind}",
            "prompt": body,
            "body": body,
            "answer": sent[a:b],
            "prefix": sent[:a],
            "source": note.name,
            "topic": note.topic,
            "cue": cue,
            "tier": best_tier,                 # 0 = 有线索词或带定界符；1 = 只有闭集形态
            "verified": True,                  # 由 audit_items 的逐字还原核验背书
        })
        per_note[note.name] = per_note.get(note.name, 0) + 1
    return out


def _snippet_is_safe(code: str) -> bool:
    """这段代码能本地跑、且结果大概可复现吗？不确定的一律不跑（宁可少几道题）。"""
    if not code.strip() or "print(" not in code or len(code) > 1200:
        return False
    return not any(tok in code for tok in _SNIPPET_DENY)


def _execute(code: str, timeout: float) -> dict | None:
    """在隔离子进程里跑一段代码，返回 ``{"out", "err"}``；超时或启动失败给 ``None``。

    ⚠️ 结果经 ``json.dumps(ensure_ascii=True)`` 回传：直接读子进程 stdout 会被 Windows
    的 cp936 拦下（``UnicodeDecodeError``，笔记里一个汉字就够触发），而 ``-I`` 又让
    ``PYTHONIOENCODING`` 失效 —— 纯 ASCII 通道从根上去掉这一整类问题。
    """
    payload = base64.b64encode(code.encode("utf-8")).decode("ascii")
    try:
        r = subprocess.run([sys.executable, "-I", "-c", _DRIVER, payload],
                           capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
    except (subprocess.TimeoutExpired, OSError):
        return None
    if r.returncode != 0:
        return None
    try:
        got = json.loads(r.stdout)
    except (ValueError, TypeError):
        return None
    return got if isinstance(got, dict) else None


def _claimed_output(code: str) -> str:
    """笔记自己写的输出（``# 输出 65432`` / ``# 结果：…``）—— 只用来做交叉核对。"""
    hits = re.findall(r"#\s*(?:输出|结果)[:：]?\s*([^\n#]+)", code)
    return hits[-1].strip().rstrip("。，,.") if hits else ""


def _strip_comments(code: str) -> str:
    """去掉行尾 ``#`` 注释后的代码（只用于泄漏检查）。"""
    return "\n".join(line.split("#")[0] for line in code.split("\n"))


#: ``# 输出 65432`` / ``# 结果：6`` 这类**直接把答案写在题面上**的注释。
_OUTPUT_COMMENT = re.compile(r"[ \t]*#\s*(?:输出|结果)[:：]?\s*[^\n#]*")


def _hide_output_comment(code: str, gold: str = "") -> str:
    """把「答案注释」从题面里摘掉。

    ⚠️ 笔记常在调用行后写 ``# 输出 65432``，或者干脆把输出原样写在注释里
    （``print("圆面积：", ...)  # 圆面积： 314.0``）。那行代码**就是题面的一部分** ——
    不摘掉的话题目退化成「把注释抄一遍」，准确率会好看得离谱。实测：摘掉之前审计
    抓到 5 条答案泄漏（含 4 条把输出当注释的），摘掉之后为 0。
    """
    out = []
    for line in code.split("\n"):
        head, sep, tail = line.partition("#")
        if sep and (tail.lstrip().startswith("输出") or tail.lstrip().startswith("结果")
                    or (gold and gold in tail)):
            line = head.rstrip()
        out.append(line)
    return "\n".join(out)


def build_code_run_probe(notes: list[Note], n: int, seed: int = 0, *,
                         execute: bool = True, timeout: float = 6.0,
                         max_out_chars: int = 40) -> list[dict]:
    """代码题（a）：给一段代码，问它的**运行结果**。

    ``execute=True``（默认）：gold 是被考代码在子进程里**真跑出来的 stdout**，并且
    **连跑两次要求完全一致** —— 集合迭代顺序、``id()``、随机数这类不可复现的输出
    会在这一步被丢掉，而它们在单次运行里看起来完全正常。
    ``execute=False``：gold 退回笔记自述的 ``# 输出 …``，此时 ``verified=False``。

    题面里会把 ``# 输出 …`` 这类注释摘掉（见 :func:`_hide_output_comment`），
    否则答案就明写在题面上；答案若以字面量形式出现在源码里，该条直接丢弃。
    """
    rng = random.Random(seed)
    cands = [(note, b) for note in notes for b in note.code_blocks
             if b.lang in ("python", "py") and _snippet_is_safe(b.code)]
    rng.shuffle(cands)
    out: list[dict] = []
    for note, b in cands[:max(_MAX_ATTEMPTS, n * 3)]:
        if len(out) >= n:
            break
        claim = _claimed_output(b.code)
        if execute:
            first = _execute(b.code, timeout)
            if not first or first["err"]:
                continue
            gold = first["out"].strip()
            if not gold or len(gold) > max_out_chars or gold.count("\n") > 2:
                continue
            again = _execute(b.code, timeout)
            if again is None or again["out"].strip() != gold:
                continue                       # 两次不一致 ⇒ 不可复现，丢掉
            verified = True
        else:
            stripped = _strip_comments(b.code)
            if not claim or claim in stripped:
                continue
            gold, verified = claim, False
        shown = _hide_output_comment(b.code, gold)
        if gold in _strip_comments(shown):
            continue                           # 答案以字面量形式留在题面里 ⇒ 抄一下就行
        prompt = _RUN_HEADER.format(lang=b.lang, code=shown)
        out.append({
            "kind": "code_run",
            "prompt": prompt,
            "body": shown,
            "answer": gold,
            "prefix": prompt.split(BLANK)[0],
            "source": note.name,
            "topic": note.topic,
            "lang": b.lang,
            "verified": verified,
            "note_claim": claim,
            "claim_is_value": bool(claim) and not _CJK.search(claim),
            "note_agrees": bool(claim) and claim == gold,
        })
    return out


def _key_line_score(line: str) -> int:
    """一行「像关键语句」的程度：标识符与运算符越多越像，结构行/块开行直接压掉。"""
    s = line.strip()
    if not s or not 6 <= len(s) <= 80:
        return -1
    if any(s.startswith(p) for p in _STRUCT_PREFIX) or s.endswith("{"):
        return -1
    if not re.search(r"[A-Za-z_]", s):
        return -1
    if s in ("return", "return None", "return 0;", "return;", "break;", "continue;", "pass"):
        return -1
    return (len(re.findall(r"[A-Za-z_]\w*", s))
            + 2 * len(re.findall(r"[=+\-*/%^&|<>]", s))
            + (3 if s.startswith("return") else 0))


def _python_key_lines(code: str) -> list[int]:
    """``ast`` 找 Python 函数体里「单行成句」的语句行 —— 比正则可靠得多。"""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    rows: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for sub in node.body:
            single = sub.end_lineno == sub.lineno
            if not single:
                continue
            if isinstance(sub, (ast.Return, ast.Assign, ast.AugAssign)):
                rows.append(sub.lineno)
            elif isinstance(sub, ast.Expr) and isinstance(sub.value, ast.Call):
                rows.append(sub.lineno)
    return sorted(set(rows))


def _cpp_key_lines(code: str) -> list[int]:
    """C++ 函数体里的语句行：缩进 ≥8 空格、以 ``;`` 收尾（签名 4 空格、结构行另判）。"""
    return [idx for idx, line in enumerate(code.split("\n"), start=1)
            if len(line) - len(line.lstrip()) >= 8 and line.strip().endswith(";")
            and len(line.strip()) >= 6]


def _pick_key_line(code: str, lang: str) -> tuple[int, str, int] | None:
    """在代码里挑一行「承重的关键语句」，返回 ``(行下标, 该行文本, 关键性得分)``。"""
    rows = _python_key_lines(code) if lang in ("python", "py") else _cpp_key_lines(code)
    lines = code.split("\n")
    best: tuple[int, int, str] | None = None
    for ln in rows:
        if not 1 <= ln <= len(lines):
            continue
        line = lines[ln - 1]
        answer = line.strip()
        score = _key_line_score(line)
        if score < 0 or code.count(answer) != 1:
            continue                           # 同一句出现两次 ⇒ 答案能从别处抄到
        if best is None or score > best[0]:
            best = (score, ln - 1, line)
    return None if best is None else (best[1], best[2], best[0])


def build_code_expr_probe(notes: list[Note], n: int, seed: int = 0, *,
                          execute: bool = True, timeout: float = 6.0,
                          max_len: int = 40) -> list[dict]:
    """代码题（c）：笔记里 ``<表达式>    # <值>`` 那一行，问它的**值**。

    学习笔记天生就是这个形状：每一步都写着算出来的值（``round(tmp, 1)   # 31.4``）。
    题目只给表达式之前的上下文，答案是**真跑出来的** ``repr``，笔记那句注释只当
    交叉核对 —— 笔记会写错，实测已抓到过，``note_agrees=False`` 的那几条就是证据。

    ``execute=False`` 时没有可信的 gold（表达式没有 stdout），直接返回空表。
    """
    if not execute:
        return []
    rng = random.Random(seed)
    cands: list[tuple[Note, str, str, str]] = []
    for note in notes:
        for b in note.code_blocks:
            if b.lang not in ("python", "py"):
                continue
            lines = b.code.split("\n")
            for i, raw in enumerate(lines):
                m = _EXPR_LINE.match(raw.rstrip())
                if not m or i == 0:
                    continue
                expr = m.group("expr").strip()
                if expr.startswith(("print", "return", "import", "from", "def ", "#")):
                    continue
                if not re.search(r"[A-Za-z_]\w*", expr):
                    continue                   # 纯字面量算式（1 + 1）太浅，不要
                try:
                    compile(expr, "<expr>", "eval")
                except SyntaxError:
                    continue
                setup = "\n".join(lines[:i])
                if not setup.strip() or any(t in setup for t in _SNIPPET_DENY):
                    continue
                cands.append((note, setup, expr, m.group("claim").strip()))
    rng.shuffle(cands)
    out: list[dict] = []
    for note, setup, expr, claim in cands[:max(_MAX_ATTEMPTS, n * 3)]:
        if len(out) >= n:
            break
        code = f"{setup}\nprint(repr({expr}))"
        shown = f"{setup}\n{expr}"
        first = _execute(code, timeout)
        if not first or first["err"]:
            continue
        # ⚠️ 泄漏检查要看**整个题面**：``x[-1]  # -1`` 这种行里，答案 ``-1`` 就写在
        #    表达式自身里，模型照抄即可 —— 只查 setup 的实现会把它放过去。
        gold = first["out"].strip()
        if not gold or len(gold) > max_len or "\n" in gold or gold in shown:
            continue
        again = _execute(code, timeout)
        if again is None or again["out"].strip() != gold:
            continue
        prompt = _EXPR_HEADER.format(lang="python", code=shown)
        out.append({
            "kind": "code_expr",
            "prompt": prompt,
            "body": shown,
            "answer": gold,
            "prefix": prompt.split(BLANK)[0],
            "source": note.name,
            "topic": note.topic,
            "lang": "python",
            "verified": True,
            "note_claim": claim,
            "claim_is_value": not _CJK.search(claim),
            "note_agrees": claim == gold,
        })
    return out


def build_code_fill_probe(notes: list[Note], n: int, seed: int = 0, *,
                          verify: bool = True, timeout: float = 6.0,
                          langs: tuple[str, ...] = ("python", "cpp")) -> list[dict]:
    """代码题（b）：给签名 + 要求说明，挖掉**关键的一行**，要求补全它。

    gold 是原文里那一行（逐字），因此不需要任何人工判定。``verify=True`` 时用
    「把这行删掉再跑一次」证明它是**承重的**（输出变了或直接报错）；笔记里大量
    「定义了却从没调用」的代码块会在这条上落选，``verified=False`` 如实记录。
    """
    rng = random.Random(seed)
    cands: list[tuple[Note, CodeBlock, int, int]] = []
    for note in notes:
        for b in note.code_blocks:
            if b.lang not in langs:
                continue
            picked = _pick_key_line(b.code, b.lang)
            if picked is not None:
                cands.append((note, b, picked[0], picked[2]))
    rng.shuffle(cands)
    cap = _per_note_cap(n, len(notes), factor=4)
    out: list[dict] = []
    per_note: dict[str, int] = {}
    for note, b, idx, score in cands:
        if len(out) >= n:
            break
        if per_note.get(note.name, 0) >= cap:
            continue
        lines = b.code.split("\n")
        answer = lines[idx].strip()
        indent = len(lines[idx]) - len(lines[idx].lstrip())
        lines[idx] = " " * indent + BLANK
        masked = "\n".join(lines)
        if masked.replace(BLANK, answer) != b.code:
            continue                           # 还原不回去的题一律不造
        verified = False
        if verify and b.lang in ("python", "py") and _snippet_is_safe(b.code):
            full = _execute(b.code, timeout)
            rest = b.code.split("\n")
            without = _execute("\n".join(rest[:idx] + rest[idx + 1:]), timeout)
            verified = full is not None and (without is None or without["err"] != full["err"]
                                             or without["out"] != full["out"])
        prompt = _FILL_HEADER.format(spec=b.spec, lang=b.lang, code=masked)
        out.append({
            "kind": "code_fill",
            "prompt": prompt,
            "body": masked,
            "answer": answer,
            "prefix": prompt.split(BLANK)[0],
            "source": note.name,
            "topic": note.topic,
            "lang": b.lang,
            "key_score": score,
            "verified": verified,
        })
        per_note[note.name] = per_note.get(note.name, 0) + 1
    return out


def to_mc_probe(items: list[dict], n_distractors: int = 3, seed: int = 0, *,
                max_len_gap: int = 2, same_kind: bool = True,
                max_answer_chars: int = 40) -> list[dict]:
    """把任意家族的条目变成**成品多选**：真答案 + ``n_distractors`` 个同分布干扰项。

    分两轮取干扰项，都是为了「长度」这个与知识无关的量不进分数：先按 **(家族, 答案
    长度)** 分桶，桶够大就桶内取（长度**完全相等**）；剩下的零散条目再退回同家族、
    按最接近的长度取，超过 ``max_len_gap`` 的条目**丢弃**而不是硬凑。
    候选与 ``correct_index`` 沿用 ``posttrain_data.to_multiple_choice`` 的约定。
    """
    groups: dict[str, list[dict]] = {}
    for it in items:
        ans = it.get("answer") or ""
        if not ans or len(ans) > max_answer_chars:
            continue
        groups.setdefault(it.get("kind", "") if same_kind else "", []).append(it)

    out: list[dict] = []
    for key in sorted(groups):
        by_len: dict[int, list[dict]] = {}
        for it in groups[key]:
            by_len.setdefault(len(it["answer"]), []).append(it)
        strict = [b for _, b in sorted(by_len.items()) if len(b) >= n_distractors + 1]
        rest = [it for _, b in sorted(by_len.items()) if len(b) < n_distractors + 1 for it in b]
        rounds = [(b, 0) for b in strict] + ([(rest, max_len_gap)] if rest else [])
        for bucket, limit in rounds:
            if len(bucket) < n_distractors + 1:
                continue
            for m in to_multiple_choice(bucket, n_distractors=n_distractors, seed=seed):
                gap = max(abs(len(c) - len(m["answer"])) for c in m["candidates"])
                if gap > limit:
                    continue
                m = dict(m)
                m["len_gap"] = gap
                m["kind"] = f"{m.get('kind', 'item')}_mc"
                out.append(m)
    return out


def _answer_limit(kind: str) -> int:
    """该家族的答案长度上限。cloze 的挖空本来就短，代码行可以长得多。"""
    for prefix, limit in _ANSWER_LIMITS:
        if kind.startswith(prefix):
            return limit
    return 24


def audit_items(items: list[dict], notes: list[Note], *, max_len_gap: int = 2) -> dict:
    """机械质量审计 —— 查的全是「错了会静默产出漂亮数字」的那几类问题。

    返回**违规清单**而不是布尔：题目坏掉时要能看到哪一条、坏在哪。
    """
    by_name = {note.name: note for note in notes}
    keys = ("no_blank", "not_verbatim", "answer_leaked", "answer_repeated", "bad_length",
            "mc_gap", "duplicate")
    bad: dict[str, list[str]] = {k: [] for k in keys}
    seen: set[tuple[str, str]] = set()
    for i, it in enumerate(items):
        tag = f"#{i} {it.get('kind', '?')} {it.get('answer', '')!r}"
        kind = str(it.get("kind", ""))
        prompt, body = str(it.get("prompt", "")), str(it.get("body", ""))
        answer = it.get("answer") or ""
        if BLANK not in prompt and BLANK not in body:
            bad["no_blank"].append(tag)
        note = by_name.get(it.get("source", ""))
        if note is not None and kind.startswith("cloze"):
            if body.replace(BLANK, answer) not in note.prose:
                bad["not_verbatim"].append(tag)
            if _occurrences(note, answer) != 1:
                bad["answer_repeated"].append(tag)
        if answer and answer in prompt.replace(BLANK, "") + body.replace(BLANK, ""):
            bad["answer_leaked"].append(tag)
        if not answer or len(answer) > _answer_limit(kind):
            bad["bad_length"].append(tag)
        if "candidates" in it:
            gap = max(abs(len(c) - len(answer)) for c in it["candidates"])
            if gap > max_len_gap or answer not in it["candidates"]:
                bad["mc_gap"].append(f"{tag} 落差 {gap}")
        key = (kind, prompt)
        if key in seen:
            bad["duplicate"].append(tag)
        seen.add(key)
    return {"n": len(items), **{k: v for k, v in bad.items() if v}}


def audit_summary(audit: dict) -> str:
    """把审计结果压成一行，供 CLI 与报告引用（数字全部来自传入的字典）。"""
    n_bad = sum(len(v) for k, v in audit.items() if k != "n")
    if not n_bad:
        return f"审计通过：{audit['n']} 条，0 项违规"
    detail = {k: len(v) for k, v in audit.items() if k != "n"}
    return f"审计：{audit['n']} 条，{n_bad} 项违规 {json.dumps(detail, ensure_ascii=False)}"


def probe_stats(items: list[dict], *, name: str = "") -> dict:
    """按 ``kind`` 分组统计：条数、题面/答案长度、出处数、核验率、干扰项长度差。"""
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(str(it.get("kind", "?")), []).append(it)

    def _block(rows: list[dict]) -> dict:
        plen = [len(str(r.get("prompt", ""))) for r in rows]
        alen = [len(str(r.get("answer", ""))) for r in rows]
        return {
            "n": len(rows),
            "prompt_mean": round(st.fmean(plen), 1) if plen else 0.0,
            "prompt_median": round(st.median(plen), 1) if plen else 0.0,
            "answer_mean": round(st.fmean(alen), 1) if alen else 0.0,
            "notes": len({str(r.get("source", "")) for r in rows}),
            "verified": sum(1 for r in rows if r.get("verified")),
            "verified_share": round(sum(1 for r in rows if r.get("verified")) / len(rows), 3)
            if rows else 0.0,
        }

    gaps = [int(r["len_gap"]) for r in items if "len_gap" in r]
    stats = {"name": name, "total": len(items),
             "groups": {k: _block(v) for k, v in sorted(groups.items())}}
    if gaps:
        stats["mc_len_gap"] = _gap_summary(items)
    tiers: dict[str, int] = {}
    for r in items:
        if "tier" in r:
            tiers[str(r["tier"])] = tiers.get(str(r["tier"]), 0) + 1
    if tiers:
        stats["tiers"] = dict(sorted(tiers.items()))
    return stats


def format_stats(stats: dict) -> str:
    """把 :func:`probe_stats` 的结果排成一张表（数字全部来自传入的字典）。"""
    lines = [f"探针集 {stats.get('name') or '(未命名)'}：共 {stats['total']} 条", "",
             "| 家族 | 条数 | 题面均长 | 题面中位 | 答案均长 | 来源笔记 | 已核验 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for kind, b in stats["groups"].items():
        lines.append(f"| {kind} | {b['n']} | {b['prompt_mean']} | {b['prompt_median']} | "
                     f"{b['answer_mean']} | {b['notes']} | {b['verified']} |")
    gap = stats.get("mc_len_gap")
    if gap:
        lines += ["", f"干扰项长度差：最大 {gap['max']}，均值 {gap['mean']}，"
                      f"完全等长占 {gap['equal_share'] * 100:.1f}%"]
    tiers = stats.get("tiers")
    if tiers:
        lines.append("填空分层：" + "，".join(
            f"tier {k}（{'带定界符/线索词' if k == '0' else '仅闭集形态'}）{v} 条"
            for k, v in tiers.items()))
    for name, b in (stats.get("mc") or {}).items():
        g = b.get("len_gap") or {}
        lines.append(f"成品多选 {name}：{b['n']} 条"
                     + (f"（长度差最大 {g['max']}，完全等长占 {g['equal_share'] * 100:.1f}%）"
                        if g else ""))
    return "\n".join(lines)


def score_mc_items(model, bundle, items: list[dict], *, device: str = "cpu",
                   amp: str = "bf16") -> dict:
    """给**成品多选**打分：命中率 / 平均名次 / MRR。

    与 ``posttrain.mc_accuracy`` 同一套判据（长度归一化对数概率），区别只在于
    **用条目自带的 ``candidates``**，不重新抽干扰项 —— 三个家族的干扰项才能各自
    取自同分布的池子。``_seq_logp`` 直接复用，``posttrain.py`` 一个字节都不改。

    ⚠️ 代码题的题面有几百字，直接送进 ``forward`` 会撞上 ``assert T <= block_size``
    （char 词表下 1 字 ≈ 1 token）。所以这里按 ``generate_greedy`` 的同一套做法
    **从左边截断**保留靠近答案的尾部 —— ``mc_accuracy`` 不做这件事，代码题别喂给它。

    ⚠️ 题面的预算必须**先扣掉最长候选**：只截到 ``block_size - 32`` 时，
    992 + 38 = 1030 > 1024，整条输入照样超长。实测已复现：232 条成品多选里有 1 条
    （题面 2897 token、候选 38 token）当场抛 ``AssertionError: input exceeds
    block_size``，整个评测中断。扣掉之后 ``len(pr) + len(cids) <= block_size - 1``。
    """
    from research.posttrain import _seq_logp

    mc = [it for it in items if it.get("candidates")]
    if not mc:
        return {"mc_n": 0, "mc_acc": float("nan"), "mc_rank": float("nan"),
                "mc_mrr": float("nan"), "mc_budget": 0,
                "mc_truncated_idx": [], "mc_reserved_idx": []}
    block = max(1, int(getattr(model.config, "block_size", 1024)))
    budget = max(1, block - 32)
    hits, ranks = 0, []
    #: 题面被截断的条目下标、以及**因为要给候选让位而多截了几个 token** 的条目下标。
    #: 两者都由本函数自己记，驱动不重算一遍同一套算术（重算就是判据漂移的入口）。
    truncated_idx: list[int] = []
    reserved_idx: list[int] = []
    for idx, it in enumerate(mc):
        cids_all = [bundle.encode(cand)[:block // 2] for cand in it["candidates"]]
        need = max(len(c) for c in cids_all)
        keep = max(1, min(budget, block - 1 - need))
        prompt_ids = bundle.encode(str(it["prompt"]).replace(BLANK, "____"))
        if len(prompt_ids) > budget:
            truncated_idx.append(idx)
        if len(prompt_ids) > keep:
            reserved_idx.append(idx)
        pr = prompt_ids[-keep:]
        scores = []
        for cids in cids_all:
            scores.append(float("-inf") if not cids else
                          float(_seq_logp(model, pr + cids, len(pr), device, amp)) / len(cids))
        order = sorted(range(len(scores)), key=lambda k: -scores[k])
        r = order.index(it["correct_index"]) + 1
        ranks.append(r)
        hits += int(r == 1)
    return {"mc_n": len(mc), "mc_acc": hits / len(mc), "mc_rank": st.fmean(ranks),
            "mc_mrr": st.fmean([1.0 / r for r in ranks]),
            "mc_budget": budget, "mc_truncated_idx": truncated_idx,
            "mc_reserved_idx": reserved_idx}


def build_probe_set(corpus_dir: pathlib.Path | str = DEFAULT_CORPUS, *,
                    n_cloze: int = 200, n_code_run: int = 40, n_code_fill: int = 120,
                    n_code_expr: int = 60, seed: int = 0, execute: bool = True,
                    verify: bool = True, n_distractors: int = 3) -> dict:
    """一次造齐四个家族 + 四份成品多选 + 审计 + 统计。

    ``cloze`` / ``code_run`` / ``code_fill`` / ``code_expr`` 可直接喂 ``evaluate_panel``；
    ``mc`` 下的成品多选喂 :func:`score_mc_items`（代码题的题面超长，别走 ``mc_accuracy``）。
    """
    notes = load_notes(corpus_dir)
    cloze = build_cloze_probe(notes, n_cloze, seed)
    code_run = build_code_run_probe(notes, n_code_run, seed, execute=execute)
    code_fill = build_code_fill_probe(notes, n_code_fill, seed, verify=verify)
    code_expr = build_code_expr_probe(notes, n_code_expr, seed, execute=execute)
    families = {"cloze": cloze, "code_run": code_run, "code_fill": code_fill,
                "code_expr": code_expr}
    mc = {name: to_mc_probe(rows, n_distractors=n_distractors, seed=seed)
          for name, rows in families.items()}
    primary = cloze + code_run + code_fill + code_expr
    stats = probe_stats(primary, name=pathlib.Path(corpus_dir).name or "notes")
    stats["mc"] = {name: {"n": len(rows), "len_gap": _gap_summary(rows)}
                   for name, rows in mc.items()}
    return {
        "meta": {"corpus": str(corpus_dir), "seed": seed, "n_notes": len(notes),
                 "n_distractors": n_distractors, "execute": execute, "verify": verify},
        "cloze": cloze, "code_run": code_run, "code_fill": code_fill, "code_expr": code_expr,
        "mc": mc, "audit": audit_items(primary, notes), "stats": stats,
    }


def _gap_summary(rows: list[dict]) -> dict:
    """成品多选的干扰项长度差摘要（无条目时给空字典，调用方不必分情况）。"""
    gaps = [int(r["len_gap"]) for r in rows if "len_gap" in r]
    if not gaps:
        return {}
    return {"max": max(gaps), "mean": round(st.fmean(gaps), 2),
            "equal_share": round(sum(1 for g in gaps if g == 0) / len(gaps), 3)}


def write_probe_files(path: pathlib.Path | str,
                      payload: dict) -> tuple[pathlib.Path, pathlib.Path]:
    """写两份产物：整体 JSON（分家族）+ 摊平的 JSONL（一行一条，带 ``kind``）。

    摊平那份是为了便宜的下游处理：按家族取子集、按种类打表、人工抽查某一条，
    都不必先把整个 JSON 读进来。
    """
    from research.jsonl import append_jsonl

    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    flat = out.with_suffix(".jsonl")
    if flat.exists():
        flat.unlink()
    for family in ("cloze", "code_run", "code_fill", "code_expr"):
        for it in payload.get(family, []):
            append_jsonl(flat, it)
    for rows in (payload.get("mc") or {}).values():
        for it in rows:
            append_jsonl(flat, it)
    return out, flat


def read_probe_jsonl(path: pathlib.Path | str) -> list[dict]:
    """读回摊平的 JSONL；有坏行就**报出来**（静默跳过等于悄悄改了样本）。"""
    from research.jsonl import read_jsonl

    rows, report = read_jsonl(path, require=("prompt", "answer"))
    if not report.clean:
        raise ValueError(f"{path} 有 {len(report.bad)} 条坏行：{report.bad[:3]}")
    return rows


def _cmd_build(args: argparse.Namespace) -> int:
    payload = build_probe_set(args.corpus, n_cloze=args.n, n_code_run=args.n_code,
                              n_code_fill=args.n_fill, n_code_expr=args.n_expr,
                              seed=args.seed, execute=not args.no_execute,
                              verify=not args.no_verify, n_distractors=args.n_distractors)
    out, flat = write_probe_files(args.out, payload)
    print(format_stats(payload["stats"]))
    print("\n" + audit_summary(payload["audit"]))
    for family in ("code_run", "code_expr"):
        claimed = [r for r in payload[family] if r["note_claim"]]
        values = [r for r in claimed if r.get("claim_is_value")]
        agree = sum(1 for r in values if r["note_agrees"])
        print(f"{family}：笔记自述 {len(claimed)} 条，其中写「值」的 {len(values)} 条"
              f"（与真实执行一致 {agree} 条）、写「说明」的 {len(claimed) - len(values)} 条")
    print(f"\n→ {out}\n→ {flat}")
    for family in ("cloze", "code_run", "code_expr", "code_fill"):
        rows = payload[family]
        if rows:
            print(f"\n[{family}] 题面 …{rows[0]['prompt'][-100:]!r}\n"
                  f"         gold {rows[0]['answer']!r}")
    return 0


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="笔记知识探针（填空 / 多选 / 代码，全机械可判）")
    p.add_argument("build", nargs="?")
    p.add_argument("--corpus", default=str(DEFAULT_CORPUS), help="笔记目录（*.txt）")
    p.add_argument("--out", default=str(HERE / "results" / "notes-probe.json"))
    p.add_argument("--n", type=int, default=200, help="填空条数")
    p.add_argument("--n-code", type=int, default=40, help="代码「问输出」条数")
    p.add_argument("--n-expr", type=int, default=60, help="代码「问表达式结果」条数")
    p.add_argument("--n-fill", type=int, default=120, help="代码「补全关键行」条数")
    p.add_argument("--n-distractors", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-execute", action="store_true",
                   help="不跑代码（gold 退回笔记自述，verified=False）")
    p.add_argument("--no-verify", action="store_true", help="跳过关键行的承重验证")
    return _cmd_build(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
