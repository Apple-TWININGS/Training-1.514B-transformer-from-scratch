"""从作者本人（夜神月GSK）的笔记与叙事造 SFT 数据 —— 并机械证明与笔记探针零重叠。

⚠️ 叙事那一路的署名口径：语料由作者原创，**故事部分为作者与 AI 助手共同创作**
（同见 `PROVENANCE.md` §3 与 `docs/runbook-pilot.md` §1.7 / §7.1）。

三类样本，全部「答案逐字来自原文」，不含任何改写或生成：

======================  ==========================================================
类型                     来源与做法
问答（各科基础）          笔记正文里机械识别「定义 / 枚举 / 做法 / 原因 / 区别 /
                        标题→首句」，答案就是那句话本身；模板与 ``research/chat.py``
                        的 ``问：{q}\\n答：`` 逐字一致（训练与推理对不上就白学）
填空式指令                ``posttrain_data.build_cloze_set`` + ``to_sft``
叙事续写                  故事语料挖空与续写，教「一段话说得完」
======================  ==========================================================

**与探针隔离的两道闸**（``research/results/notes-probe.json`` 是唯一一把干净的尺子）：

1. **整篇留出**：``HELDOUT_NOTES`` 里的笔记一字不进训练集；
2. **逐句剔除**：其余笔记里凡是被探针挖空的那句话，先整句从正文删掉再抽取。

``audit_overlap`` 用「12 字 shingle 交集」与「规范化子串」两种口径逐条对账，
重叠计数写进产物 JSON —— 结论不靠「我觉得没重叠」。
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research import notes_probe as NP  # noqa: E402
from research import posttrain_data as PD  # noqa: E402

#: ⚠️ 问答模板。**必须**与 ``research/chat.py:QA_TEMPLATE`` 逐字相同 ——
#: 训练用一套壳、推理用另一套的话，模型会把提问当成一段没见过的文本继续写，
#: 症状看起来像「SFT 没效果」，而根因只是两处字符串不一致。
QA_TEMPLATE = "问：{q}\n答："

#: 整篇不进训练集的笔记。挑选口径：**探针题数 / 正文字数**比值高者先留出。
#: 合计 28 条成品多选（232 的 12.1%）、正文 23,607 字（199,697 的 11.8%）——
#: 用最小代价换一组「训练时从没见过的笔记」，好把 mc_acc 的涨幅分开读。
HELDOUT_NOTES = (
    "系统与算法.txt",
    "物理学.txt",
    "清华大学计算机系《数据结构》期末复习笔记.txt",
    "opus-1005268921344852001.txt",
)

#: 学科名（只给分布表人读，不参与任何判据）。探针报告里的 by_source 用文件名。
SUBJECT_LABEL = {
    "LeetCode C++ 题解.txt": "LeetCode / C++",
    "Python与正则表达式、MySQL、NumPy、Matplotlib、递归、动态规划、贪心、分治.txt":
        "Python / 正则 / SQL / 算法",
    "《金融数学方法与应用》核心笔记.txt": "金融数学",
    "大模型基础与工程.txt": "大模型基础与工程",
    "天文学与天体物理.txt": "天文学与天体物理",
    "机器学习与分布式系统.txt": "机器学习与分布式系统",
    "机器学习概述.txt": "机器学习",
    "量化投资.txt": "量化投资",
    "系统与算法.txt": "系统与算法",
    "物理学.txt": "物理学",
    "清华大学计算机系《数据结构》期末复习笔记.txt": "数据结构",
    "opus-1005268921344852001.txt": "杂项",
}

#: 挖空占位符沿用 ``posttrain_data`` 的口径，本模块不另造一套。
BLANK = PD.BLANK
_SENT_END = "。！？…"

#: 问题模板：每条规则给 2–4 条，避免模型只学会某一个固定前缀。
_Q_TEMPLATES = {
    "def": ("{t}是什么？", "什么是{t}？", "{t}指的是什么？"),
    "enum": ("{t}包括哪些内容？", "{t}有哪些？"),
    "how": ("{t}怎么做？", "{t}的方法是什么？"),
    "why": ("为什么{t}？", "{t}的原因是什么？"),
    "diff": ("{t}的区别是什么？", "{t}有什么不同？"),
    "topic": ("{t}是什么？", "什么是{t}？", "请说明{t}。"),
}

# ⚠️ 术语里出现这些字符就说明它是代码或公式，不该当概念问。不挡的话会造出
# ``问：plan = {是什么？`` 这种题 —— 实测 ``build_qa_pairs`` 在笔记上产出 23 条，
# 一多半是这种。宁可少出题，也不要把代码片段当学科概念。
_CODEISH = set("={}()<>[]#`\\/|*_~^$@\t")

#: 定义式的**分隔标记**（按优先级从左到右试）。用 finditer 逐个位置试，而不是
#: 让贪婪/懒惰一次定死：``尤其是…`` 这种句子会让 ``.{2,22}?是`` 切出
#: ``活动星系核（AGN）反馈，尤其`` 这种半截术语（实测抓到过）。
_DEF_SEP_RE = re.compile(r"是一种|是一个|指的是|是指|是|称为|被称为|又叫|也叫|即")
#: 枚举式 ``X包括…`` / ``X分为…``
_ENUM_RE = re.compile(r"^(?P<t>.{2,22}?)(?:包括|包含|分为|主要有|有以下)(?P<d>.{6,})$")
#: 做法式 ``X的方法是…``
_HOW_RE = re.compile(r"^(?P<t>.{2,22}?)(?:的方法是|的做法是|的步骤是|的流程是|的实现方式是)"
                     r"[：:]?(?P<d>.{6,})$")
#: 原因式 ``X是因为…`` / ``之所以X，是因为…``
_WHY_RE = re.compile(r"^(?:之所以)?(?P<t>.{2,26}?)(?:是因为|是由于|的原因在于)(?P<d>.{6,})$")
#: 区别式 ``X的区别在于…``
_DIFF_RE = re.compile(r"^(?P<t>.{2,26}?)(?:的区别在于|的区别是|与.{1,18}?的区别)[，,:：]?(?P<d>.{6,})$")
#: 标题行：markdown 井号 或 数字编号（``1.1 xxx``）
_HEAD_RE = re.compile(r"^(?:#{1,4}\s*|\d+(?:\.\d+)*\s+)(?P<h>.{2,80})$")
#: 术语行 ``**术语**：一句话解释。``
_TERM_RE = re.compile(r"^(?P<t>[^：:\n]{2,22})[：:]\s*(?P<d>.{10,})$")
#: 术语开头的章节编号（``第3章``、``1.1``、``九、``、``（一）``）—— 问题里不该有它。
_NUM_PREFIX_RE = re.compile(
    r"^(?:[（(]?[0-9一二三四五六七八九十]+[）)]?\s*[、.．]|第\s*[0-9一二三四五六七八九十]+\s*"
    r"[章节讲部篇]|[0-9]+(?:\.[0-9]+)*)\s*[：:、.]?\s*")
#: 术语不该以这些词收尾 —— 它们是半截短语的信号，不是概念名。
_TERM_TAIL_BAD = ("的", "等", "和", "与", "及", "或", "尤其", "例如", "包括", "在于", "因为")
#: 代词/指示词打头的术语不是概念名（实测会造出 ``问：这也指的是什么？``）。
_TERM_START_BAD = ("这", "那", "它", "他", "她", "我", "你", "此", "该", "其", "本", "上述", "以下")
#: 术语里出现这些标点就说明切歪了（``，尤其`` / ``——特别`` / ``九、``）。
_TERM_PUNCT_BAD = set("，,、；;：:——…")


def split_sentences(text: str) -> list[str]:
    """按句末标点切句，标点**留着**（答案要能整句收尾，逐字比对才成立）。"""
    out: list[str] = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            continue
        for sent in re.split(f"(?<=[{_SENT_END}])", s):
            sent = sent.strip()
            if sent:
                out.append(sent)
    return out


def clean_term(term: str) -> str:
    """术语归一到可读的问法：去 markdown 强调、列表符号、章节编号与包裹括号。"""
    t = term.strip().strip("*-·●○•> \t　")
    t = t.replace("**", "").replace("`", "").strip()
    t = re.sub(r"^[（(【\[]\s*", "", t).strip("）)】]")
    return _NUM_PREFIX_RE.sub("", t).strip()


def _term_ok(term: str) -> bool:
    """术语像不像「一个概念」：长度合适、含汉字、不含代码字符与切歪的标点。"""
    if not 2 <= len(term) <= 22:
        return False
    if any(ch in _CODEISH for ch in term) or any(ch in _TERM_PUNCT_BAD for ch in term):
        return False
    if term.endswith(_TERM_TAIL_BAD):
        return False
    if term.startswith(_TERM_START_BAD):
        return False
    # 括号必须配平：``延迟（Latency`` 这种半截术语是切歪了，不是概念名
    if term.count("（") != term.count("）") or term.count("(") != term.count(")"):
        return False
    if not re.search(r"[\u4e00-\u9fff]", term):
        return False
    if re.fullmatch(r"[\d.%\s]+", term):
        return False
    return True


def _answer_ok(ans: str) -> bool:
    """答案像不像一句完整中文：够长、以句末标点收尾、汉字占比过半、没混进围栏。"""
    a = ans.strip()
    if not 10 <= len(a) <= 240 or "```" in a:
        return False
    if a[-1] not in _SENT_END:
        return False
    cjk = len(re.findall(r"[\u4e00-\u9fff]", a))
    return cjk >= 8 and cjk / len(a) >= 0.5


def _heading_parts(title: str) -> tuple[str, str]:
    """``第3章：A —— B`` → ``(A, B)``；无解释时返回 ``(术语, "")``。"""
    left, sep, right = title.partition("：")
    if not sep:
        left, _, right = title.partition("——")
    term = clean_term(left).split("——")[0].strip()
    desc = right.strip()
    if not term:
        term = clean_term(right).split("——")[0].strip()
        desc = ""
    return term, desc


def _first_sentence_after(lines: list[str], start: int) -> str:
    """标题之后第一句完整的句子（跳过空行、子标题、表格行与列表行）。"""
    for raw in lines[start:start + 5]:
        s = raw.strip()
        if not s or s.startswith(("#", "|", "-", "*", ">", "●", "○")):
            continue
        if _HEAD_RE.match(s):
            continue
        for sent in split_sentences(s):
            if _answer_ok(sent):
                return sent
    return ""


def _emit(q_kind: str, term: str, answer: str, rng: random.Random,
          note: str, subject: str) -> dict | None:
    """``(规则, 术语, 答案句)`` → 一条 SFT 样本；模板随机挑一条。"""
    t = clean_term(term)
    if not _term_ok(t) or not _answer_ok(answer):
        return None
    return {"prompt": QA_TEMPLATE.format(q=rng.choice(_Q_TEMPLATES[q_kind]).format(t=t)),
            "answer": answer.strip(), "kind": q_kind, "source": note, "subject": subject}


def _def_terms(sent: str) -> list[tuple[str, str]]:
    """一句话里所有「术语 → 解释」的切法，按分隔标记从左到右给出，已过滤可读性。"""
    out = []
    for m in _DEF_SEP_RE.finditer(sent):
        term, rest = sent[:m.start()], sent[m.end():]
        if len(rest) >= 8 and _term_ok(clean_term(term)):
            out.append((term, sent))
    return out


def _rule_hit(sent: str, rng: random.Random, note: str, subject: str) -> dict | None:
    """一句话依次过各条规则，命中第一条可用的就返回（一句最多出一题）。"""
    for kind, rx in (("diff", _DIFF_RE), ("why", _WHY_RE), ("how", _HOW_RE),
                     ("enum", _ENUM_RE)):
        m = rx.match(sent)
        if m:
            item = _emit(kind, m.group("t"), sent, rng, note, subject)
            if item:
                return item
    for term, _ in _def_terms(sent):
        item = _emit("def", term, sent, rng, note, subject)
        if item:
            return item
    m = _TERM_RE.match(sent)
    if m and m.group("d").strip().endswith(tuple(_SENT_END)):
        return _emit("def", m.group("t"), m.group("d").strip(), rng, note, subject)
    return None


def qa_from_document(text: str, note: str, subject: str,
                     rng: random.Random) -> list[dict]:
    """一篇文档 → 各科基础问答。答案一律是 ``text`` 里连续的一句话。

    标题类规则取**紧随其后的首句**当答案：标题本身多半不以句号收尾，直接当答案
    会产出「半个句子」，而我们要教的正是完整句子。
    """
    out: list[dict] = []
    lines = text.split("\n")
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s:
            continue
        head = _HEAD_RE.match(s)
        if head:
            term, desc = _heading_parts(clean_term(head.group("h")))
            if desc and _answer_ok(desc):
                item = _emit("def", term, desc, rng, note, subject)
                if item:
                    out.append(item)
                    continue
            follow = _first_sentence_after(lines, i + 1)
            if follow:
                item = _emit("topic", term or clean_term(head.group("h")), follow,
                             rng, note, subject)
                if item:
                    out.append(item)
            continue
        for sent in split_sentences(s):
            item = _rule_hit(sent, rng, note, subject)
            if item:
                out.append(item)
    return out


def load_probe_sentences(probe_path) -> dict[str, list[str]]:
    """探针的**原文片段**（按来源笔记分组）：填空题把 ``▢`` 填回去就是原句。

    代码题只登记不剔除 —— 本模块的 SFT 文本取自 ``parse_note`` 的 ``prose``，
    围栏代码整段不在里面，所以代码题面天然不相交（``audit_overlap`` 仍会核）。
    """
    payload = json.loads(pathlib.Path(probe_path).read_text(encoding="utf-8"))
    spans: dict[str, list[str]] = {}
    for it in payload.get("cloze") or []:
        sent = str(it["body"]).replace(NP.BLANK, str(it["answer"]))
        spans.setdefault(str(it["source"]), []).append(sent)
    return spans


def strip_probe_sentences(text: str, sentences: list[str]) -> tuple[str, list[str]]:
    """把探针挖过空的原句整句从正文里删掉；返回 ``(干净正文, 没定位到的句子)``。

    ⚠️ 删掉的位置补的是**空行**（``\\n\\n``）而不是一个换行：``chunk_documents``
    按空行分段，补一个换行的话挖出的答案可能跨过删除点、在原文里并不连续
    —— 实测 ``verify_answers`` 抓到 2 条这种答案（前导 ``\\n`` 是删除留下的）。
    """
    missed = []
    for sent in sentences:
        if sent in text:
            text = text.replace(sent, "\n\n")
        else:
            missed.append(sent)
    return text, missed


def probe_reference_strings(probe_path, *, with_mc: bool = True) -> list[str]:
    """探针里**所有**会被当参考的字符串：题面、正文、答案、成品多选的候选。

    ⚠️ 只拿填空原句做隔离是不够的 —— 代码题的题面是 Python 源码，而 ``__init__(self``
    ``@staticmethod`` 这类**通用代码惯用法**在笔记正文（行内代码）里本来就有。
    实测只按填空句隔离时，代码题里 56 条仍与训练文本共享 12 字片段。
    """
    payload = json.loads(pathlib.Path(probe_path).read_text(encoding="utf-8"))
    out: list[str] = []
    for fam in ("cloze", "code_run", "code_fill", "code_expr"):
        for it in payload.get(fam) or []:
            body = str(it.get("body", ""))
            if str(it.get("kind", "")).startswith("cloze"):
                body = body.replace(NP.BLANK, str(it.get("answer", "")))
            out += [str(it.get("prompt", "")), body, str(it.get("answer", ""))]
    if with_mc:
        for rows in (payload.get("mc") or {}).values():
            for it in rows or []:
                out += [str(it.get("prompt", "")), str(it.get("answer", ""))]
                out += [str(c) for c in (it.get("candidates") or [])]
    return out


def probe_shingle_set(probe_path, *, n: int = 12, full: bool = False) -> set[str]:
    """探针的 ``n`` 字片段集合。``full=False`` 只用填空原句（行级过滤用）。

    行级过滤用窄口径：把全部代码题面也算进来的话，笔记正文里凡带行内代码的行
    都会被删掉。逐条闸用 ``full=True``，于是成品层面「零重叠」是构造出来的。
    """
    out: set[str] = set()
    if full:
        for s in probe_reference_strings(probe_path):
            out |= shingles(s, n)
        return out
    for sents in load_probe_sentences(probe_path).values():
        for s in sents:
            out |= shingles(s, n)
    return out


def drop_leaky_lines(text: str, probe_sh: set[str], *, n: int = 12) -> tuple[str, int, int]:
    """删掉与探针原句共享 ``n`` 字片段的**整行**；返回 ``(文本, 删的行数, 删的字数)``。

    ⚠️ 为什么光删原句不够：笔记里有**近义重复段**。实测天文学那篇「银河系中心
    Sgr A* 质量约 4×10⁶ M☉，通过跟踪恒星运动被证实」一句，删掉挖空的那一版之后，
    另一版措辞略有不同的同义句仍在，探针的 12 字片段照样留在训练集里。
    逐行过滤之后该篇代价 1,488 / 25,697 字，八篇合计 1.8%。
    """
    kept, dropped_lines, dropped_chars = [], 0, 0
    for line in text.split("\n"):
        if line.strip() and shingles(line, n) & probe_sh:
            dropped_lines += 1
            dropped_chars += len(line)
            continue
        kept.append(line)
    return "\n".join(kept), dropped_lines, dropped_chars


def build_notes_pairs(notes_dir, probe_path, *, seed: int = 20261004) -> dict:
    """笔记 → 问答 / 填空式指令；``HELDOUT_NOTES`` 里的笔记整篇不进训练集。"""
    rng = random.Random(seed)
    spans = load_probe_sentences(probe_path)
    probe_sh = probe_shingle_set(probe_path)
    qa: list[dict] = []
    cloze_pairs: list[dict] = []
    per_note: dict[str, dict] = {}
    for note in NP.load_notes(notes_dir):
        subject = SUBJECT_LABEL.get(note.name, note.topic or note.name)
        if note.name in HELDOUT_NOTES:
            per_note[note.name] = {"subject": subject, "held_out": True,
                                   "prose": len(note.prose)}
            continue
        clean, missed = strip_probe_sentences(note.prose, spans.get(note.name, []))
        clean, n_line, c_line = drop_leaky_lines(clean, probe_sh)
        rows = qa_from_document(clean, note.name, subject, rng)
        items = PD.build_cloze_set(clean, 4000, seed=seed)
        pairs = PD.to_sft(items, seed)
        for p, it in zip(pairs, items):
            p.update({"kind": "cloze", "source": note.name, "subject": subject})
        qa.extend(rows)
        cloze_pairs.extend(pairs)
        per_note[note.name] = {"subject": subject, "held_out": False,
                               "prose": len(note.prose), "clean": len(clean),
                               "stripped": len(spans.get(note.name, [])),
                               "missed": len(missed), "lines_dropped": n_line,
                               "chars_dropped": c_line, "qa": len(rows),
                               "cloze": len(pairs)}
    return {"qa": dedupe(qa), "cloze": cloze_pairs, "per_note": per_note}


def dedupe(rows: list[dict]) -> list[dict]:
    """按 (题面, 答案) 去重，保留第一次出现 —— 笔记里同一句会被多个标题带出来。"""
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []
    for r in rows:
        key = (r["prompt"], r["answer"])
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


#: 叙事续写模板。与 ``posttrain_data._SFT_TEMPLATES`` 一样给多条：只给一条的话
#: 模型学的是那个固定前缀，而不是「接着往下写」这件事。
STORY_TEMPLATES = (
    "请接着往下写。\n{body}\n续写：",
    "下面是一段故事的开头，请把它写下去。\n{body}\n{answer}",
    "续写下面这段文字：\n{body}\n{answer}",
)


def build_story_pairs(stories_dir, *, n_continue: int = 1200, n_cloze: int = 1200,
                      seed: int = 20261004) -> dict:
    """故事语料 → 续写样本 + 填空式指令（答案都是原文里连续的一段）。

    ⚠️ 续写只从**单行段落**里切：跨行段落经 ``split_sentences`` 拼接后
    首尾的换行会被吃掉，那就不是原文的连续片段了（``verify_answers`` 会当场炸）。
    """
    rng = random.Random(seed)
    docs: list[tuple[str, str]] = []
    for p in sorted(pathlib.Path(stories_dir).glob("*.txt")):
        raw = p.read_text(encoding="utf-8", errors="ignore")
        head, _, body = raw.partition("\n")
        docs.append((p.name, body if body else raw))
    cont: list[dict] = []
    for name, text in docs:
        for para in re.split(r"\n\s*\n", text):
            para = para.strip()
            if len(para) < 120 or "\n" in para:
                continue
            sents = split_sentences(para)
            if len(sents) < 3:
                continue
            cut = max(1, int(len(sents) * 0.55))
            body, tail = "".join(sents[:cut]), "".join(sents[cut:cut + 3])
            if len(body) < 40 or not _answer_ok(tail) or len(tail) > 240:
                continue
            cont.append({"prompt": rng.choice(STORY_TEMPLATES).format(body=body, answer=""),
                         "answer": tail, "kind": "story_continue", "source": name,
                         "subject": "叙事"})
    rng.shuffle(cont)
    cloze: list[dict] = []
    for name, text in docs:
        items = PD.build_cloze_set(text, n_cloze // max(1, len(docs)) + 40, seed=seed)
        for p, it in zip(PD.to_sft(items, seed), items):
            p.update({"kind": "story_cloze", "source": name, "subject": "叙事"})
            cloze.append(p)
    rng.shuffle(cloze)
    return {"continue": cont[:n_continue], "cloze": cloze[:n_cloze]}


def normalise(text: str) -> str:
    """比较口径：去掉全部空白与占位符差异，只留字符本身。"""
    t = str(text).replace(NP.BLANK, "").replace("____", "").replace("▢", "")
    return re.sub(r"\s+", "", t)


def sha1(text: str) -> str:
    return hashlib.sha1(normalise(text).encode("utf-8")).hexdigest()


def shingles(text: str, n: int = 12) -> set[str]:
    """``n`` 字连续片段集合。中文用字符 shingle 而非词：分词本身会引入变量。"""
    t = normalise(text)
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def audit_overlap(sft: list[dict], probe_path, extra_refs: dict | None = None,
                  *, n: int = 12) -> dict:
    """SFT 数据 vs 探针 / 其它集合：逐条对账，计数全部进产物。

    **判据口径（题面才是尺子，答案不是）**

    * A 逐条题面：探针题面与 SFT 题面的规范化**子串**双向包含；
    * B1 原文句：探针还原 ``▢`` 后的整句（**同一句话挖另一个空也算**）的 ``n`` 字
      shingle 与 SFT 文本的交集；
    * B2 题面：探针题面/代码正文（不含答案）的 ``n`` 字 shingle 交集；
    * B3 答案串：**单独报**。答案是一个术语，术语在同一篇笔记的其它句子里本来就会
      再出现 —— 它衡量的是「这个词有没有被见过」，不是「题目有没有进训练集」；
    * C 整条哈希：规范化 ``(题面, 答案)`` 的 sha1 完全相同。

    A / B1 / B2 / C 是硬条件，必须为 0；B3 只作披露（示例一并写进产物）。
    """
    payload = json.loads(pathlib.Path(probe_path).read_text(encoding="utf-8"))
    probe_items: list[dict] = []
    for fam in ("cloze", "code_run", "code_fill", "code_expr"):
        probe_items.extend(payload.get(fam) or [])
    mc_items = [it for rows in (payload.get("mc") or {}).values() for it in (rows or [])]

    sft_prompts = [normalise(x["prompt"]) for x in sft]
    sft_pairs = {f"{sha1(x['prompt'])}|{sha1(x['answer'])}" for x in sft}
    # ⚠️ 逐条取 shingle 再并集，**不能**先把所有样本拼成一个大串：拼接处会造出
    #    原样本里不存在的跨样本片段（实测那样算 B1 会虚报 56 条），而训练时每个
    #    样本是各自独立的一条序列，跨样本片段从来不会进模型。
    sft_sh: set[str] = set()
    for x in sft:
        sft_sh |= shingles(normalise(x["prompt"]) + normalise(x["answer"]), n)

    def _collect(ref_items: list[tuple[str, dict]], key) -> list[dict]:
        """逐条取 ``key`` 拼出的参考串，报它有多少个 ``n`` 字片段落进 SFT 文本。"""
        hits = []
        for tag, it in ref_items:
            ref = key(it)
            inter = shingles(ref, n) & sft_sh
            if inter:
                hits.append({"probe_idx": tag, "kind": it.get("kind"),
                             "source": it.get("source"), "n_hit": len(inter),
                             "sample": sorted(inter)[:2]})
        return hits

    tagged = [(i, it) for i, it in enumerate(probe_items)]
    mc_tagged = [(f"mc{i}", it) for i, it in enumerate(mc_items)]
    hits_a = []
    for i, it in enumerate(probe_items):
        p = normalise(str(it.get("prompt", "")))
        if not p:
            continue
        for j, s in enumerate(sft_prompts):
            if p == s or (len(p) >= 8 and (p in s or s in p)):
                hits_a.append({"probe_idx": i, "kind": it.get("kind"),
                               "source": it.get("source"), "sft_idx": j})
    def _restored(it: dict) -> str:
        """探针的**原文片段**：填空把 ``▢`` 填回去，代码题就是题面那段代码。"""
        body = str(it.get("body", ""))
        if str(it.get("kind", "")).startswith("cloze"):
            body = body.replace(NP.BLANK, str(it.get("answer", "")))
        return normalise(body)

    hits_b1 = _collect(tagged + mc_tagged, _restored)
    hits_b2 = _collect(tagged + mc_tagged,
                       lambda it: normalise(str(it.get("prompt", ""))))
    hits_b3 = _collect([(i, it) for i, it in tagged if it.get("kind", "").startswith("cloze")],
                       lambda it: normalise(str(it.get("answer", ""))))
    hits_b3 += _collect(mc_tagged, lambda it: normalise(str(it.get("answer", ""))))
    hits_c = [{"probe_idx": i, "kind": it.get("kind")} for i, it in enumerate(mc_items)
              if f"{sha1(it.get('prompt', ''))}|{sha1(it.get('answer', ''))}" in sft_pairs]

    extra = {}
    for name, rows in (extra_refs or {}).items():
        row_hit = sh_hit = 0
        for r in rows:
            p, a = normalise(r.get("prompt", "")), normalise(r.get("answer", ""))
            if not p:
                continue
            if any(p == s or (len(p) >= 8 and (p in s or s in p)) for s in sft_prompts):
                row_hit += 1
            if shingles(p + a, n) & sft_sh:
                sh_hit += 1
        extra[name] = {"n_ref": len(rows), "prompt_substring_hits": row_hit,
                       "shingle_hits": sh_hit}
    return {"shingle_n": n, "n_sft": len(sft), "n_probe_items": len(probe_items),
            "n_mc_items": len(mc_items), "sft_chars": len(sft_sh),
            "A_prompt_overlap": len(hits_a), "A_examples": hits_a[:5],
            "B1_source_sentence_overlap": len(hits_b1), "B1_examples": hits_b1[:5],
            "B2_probe_prompt_overlap": len(hits_b2), "B2_examples": hits_b2[:5],
            "B3_answer_term_overlap": len(hits_b3), "B3_examples": hits_b3[:5],
            "C_pair_hash_overlap": len(hits_c), "C_examples": hits_c[:5],
            "extra": extra}


def verify_answers(sft: list[dict], docs: dict[str, str]) -> dict:
    """每条答案必须能在它的来源文档里逐字找到 —— 出不了处就是造数据，直接抛。"""
    bad = []
    for x in sft:
        doc = docs.get(x.get("source", ""))
        if doc is None:
            bad.append({"source": x.get("source"), "why": "来源文档不在登记表里"})
        elif x["answer"] not in doc:
            bad.append({"source": x["source"], "answer": x["answer"][:40],
                        "why": "答案不是来源文档的连续片段"})
    if bad:
        raise AssertionError(f"{len(bad)} 条答案没有出处，例如 {bad[:3]}")
    return {"n": len(sft), "sourced": len(sft), "violations": 0}


def drop_leaky_samples(sft: list[dict], probe_sh: set[str], *, n: int = 12) -> tuple:
    """最后一道闸：逐条丢掉与探针原句共享 ``n`` 字片段的样本。

    前两道闸（删原句、删整行）作用在**源文本**上；这一道作用在**成品**上，
    于是「零重叠」是构造出来的、不是事后测出来的 —— 模板拼接、术语去 markdown
    这些衍生步骤万一造出新的片段，也在这里被拦下。
    """
    kept, dropped = [], []
    for x in sft:
        if shingles(normalise(x["prompt"]) + normalise(x["answer"]), n) & probe_sh:
            dropped.append(x)
            continue
        kept.append(x)
    return kept, dropped


def build_all(notes_dir, stories_dir, probe_path, *, seed: int = 20261004) -> dict:
    """一次造齐三类数据，跑完出处核验与最后一道探针隔离闸。"""
    notes = build_notes_pairs(notes_dir, probe_path, seed=seed)
    stories = build_story_pairs(stories_dir, seed=seed)
    sft = notes["qa"] + notes["cloze"] + stories["continue"] + stories["cloze"]
    random.Random(seed).shuffle(sft)
    sft, dropped = drop_leaky_samples(sft, probe_shingle_set(probe_path, full=True))
    survived = {id(x) for x in sft}
    docs = {p.name: p.read_text(encoding="utf-8", errors="ignore")
            for p in pathlib.Path(stories_dir).glob("*.txt")}
    for note in NP.load_notes(notes_dir):
        docs[note.name] = note.prose
    return {"sft": sft, "qa": [x for x in notes["qa"] if id(x) in survived],
            "per_note": notes["per_note"], "dropped_samples": len(dropped),
            "dropped_kinds": dict(collections.Counter(x["kind"] for x in dropped)),
            "sourced": verify_answers(sft, docs)}


def subject_table(qa: list[dict]) -> list[dict]:
    """按学科打表：条数、平均问长、平均答长、规则分布（全由数据算出）。"""
    buckets: dict[str, list[dict]] = collections.defaultdict(list)
    for x in qa:
        buckets[x["subject"]].append(x)
    rows = []
    for name, xs in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        rows.append({"subject": name, "n": len(xs),
                     "avg_q_chars": round(sum(len(x["prompt"]) for x in xs) / len(xs), 1),
                     "avg_a_chars": round(sum(len(x["answer"]) for x in xs) / len(xs), 1),
                     "kinds": dict(collections.Counter(x["kind"] for x in xs).most_common())})
    return rows


def _cmd_build(args) -> int:
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} 已存在；不覆盖（换 --out 或显式给 --force）")
    data = build_all(args.notes, args.stories, args.probe, seed=args.seed)
    extra: dict[str, list[dict]] = {}
    td = pathlib.Path(args.training_data) if args.training_data else None
    if td and td.is_file():
        lines = td.read_text(encoding="utf-8", errors="ignore").split("\n")
        extra[td.name] = [{"prompt": ln.strip(), "answer": ""}
                          for ln in lines if len(ln.strip()) >= 12]
    ej = pathlib.Path(args.eval_json) if args.eval_json else None
    if ej and ej.is_file():
        extra[ej.name] = (json.loads(ej.read_text(encoding="utf-8")).get("cloze") or [])
    audit = audit_overlap(data["sft"], args.probe, extra, n=args.shingle)
    payload = {"sft": data["sft"], "qa": data["qa"], "per_note": data["per_note"],
               "audit": audit, "sourced": data["sourced"],
               "dropped_samples": data["dropped_samples"],
               "dropped_kinds": data["dropped_kinds"],
               "subjects": subject_table(data["qa"]), "seed": args.seed,
               "heldout_notes": list(HELDOUT_NOTES)}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8",
                   newline="\n")
    print(f"  SFT {len(data['sft'])} 条（其中问答 {len(data['qa'])}）；"
          f"末道闸丢弃 {data['dropped_samples']} 条 {data['dropped_kinds']}")
    print(f"  重叠（必须为 0）：A={audit['A_prompt_overlap']} "
          f"B1={audit['B1_source_sentence_overlap']} "
          f"B2={audit['B2_probe_prompt_overlap']} C={audit['C_pair_hash_overlap']}"
          f"；披露 B3（答案术语复现）={audit['B3_answer_term_overlap']}"
          f"（口径 {audit['shingle_n']} 字 shingle）")
    print(f"  其它集合：{json.dumps(audit['extra'], ensure_ascii=False)}")
    return 0


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="笔记/故事 → SFT 数据（含探针隔离对账）")
    p.add_argument("build", nargs="?")
    p.add_argument("--notes", required=True)
    p.add_argument("--stories", required=True)
    p.add_argument("--probe", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--training-data", default=None)
    p.add_argument("--eval-json", default=None)
    p.add_argument("--shingle", type=int, default=12)
    p.add_argument("--seed", type=int, default=20261004)
    p.add_argument("--force", action="store_true")
    return _cmd_build(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
