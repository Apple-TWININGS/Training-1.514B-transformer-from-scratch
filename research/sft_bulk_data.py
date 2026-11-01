"""把 SFT 数据量做上去：**逐句机械抽取**，答案一律是来源文档里的连续片段。

上一批只有 2961 条 × 800 步 × batch 16 = 12,800 个样本、训练 23 秒，判读是
「这个能量连把格式刻进去都勉强」。提规模只有一条正路：**把样本数提上去**。
``research/compression.py`` 把 ≤10 epoch 写成场馆惯例，本项目也已因 21.7 epoch
把一次 CPT 从 4070 步砍到 376 步（2 epoch）—— 所以本模块不放宽任何质量闸，
只把「一句可出一题」这件事**在每一句上**做一遍，并把 epoch 数如实报出来。

四类产物，全部由磁盘上的原文机械抽出，**没有一条是模型生成的**：

============  ================================================================
类型           做法与答案来源
============  ================================================================
问答           定义 / 枚举 / 做法 / 原因 / 区别 / 标题→首句 / 回目→首句，答案就是
              ``research/sft_notes_data`` 那套规则命中的**那一句话本身**
逐句填空       每句在锚点（数字 / 拉丁术语 / 定义式术语）上挖 1–2 个空，答案是
              被挖掉的那一段；锚点顺序即优先级，数字与专名最像「知识」
段填空         ``posttrain_data.build_cloze_set``（与上一批逐字相同的口径）
叙事续写       段落前 55% 当题面、后 1–3 句当答案，两边都是原文连续片段
============  ================================================================

**两把尺子都不许进训练集**：``notes-probe.json``（379 原始题 / 232 成品多选）与
``pilot-l-cloze-val.json``。隔离分三道闸，与上一批同一套判据：

1. 整篇留出：``sft_notes_data.HELDOUT_NOTES`` 那 4 篇笔记一字不进；
2. 源文本闸：删掉被探针挖空的原句、并删掉与探针原句共享 12 字片段的**整行**
   （笔记里有近义重复段，只删原句实测仍报 88 条命中）；
3. 成品闸：逐条丢掉与任一尺子共享 12 字片段的样本 —— 于是「零重叠」是构造出来的。

``verify_answers`` 逐条核对「答案必须是来源文档的连续片段」，核不过**直接抛异常**。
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
from research import sft_notes_data as SN  # noqa: E402

QA_TEMPLATE = SN.QA_TEMPLATE
BLANK = PD.BLANK
FAMILIES = ("notes", "classics", "stories", "wiki")

#: 数字锚点：``1915年`` / ``4.5%`` / ``1024`` / ``330M``。量词后缀一起吃掉，
#: 免得答案只剩 ``1915`` 而把「年」留在一个语义残缺的题面里。
_NUM_RE = re.compile(
    r"[0-9０-９]+(?:[.,][0-9]+)?(?:\s?[%‰])?"
    r"(?:年|月|日|号|个|次|元|万|亿|千|百|倍|米|千米|公里|秒|分钟|小时|天|人|岁|"
    r"层|维|片|条|种|轮|版|bit|B|KB|MB|GB|TB|Hz|kHz|MHz|GHz|M|K)?")
#: 拉丁术语锚点：``Transformer`` / ``AdamW`` / ``Latency``。要求 3 字符起步，
#: 单个字母（公式里的 ``x``）不挖 —— 那种空连人都不确定该填什么。
_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.\-]{2,}")
#: 回目式标题：``第一回 甄士隱夢幻識通靈`` / ``卷三 …``。古籍正文里唯一的标题结构。
_CHAPTER_RE = re.compile(r"^\s*第\s*[0-9０-９一二三四五六七八九十百千]+\s*[回章卷篇节]\s*(?P<h>\S.{1,60})$")
#: 成品长度上限。``posttrain.encode_sft`` 会把 token 截到 ``seq_len+1 = 513``；
#: 超长的样本答案会被整个截掉 —— 那一条就变成**纯噪声**（loss 只看见题面）。
_MAX_ITEM_CHARS = 500


def load_sources(notes_dir, mix_dir) -> dict[str, dict[str, str]]:
    """三族来源文档 ``{族: {来源名: 正文}}``；来源名就是 ``verify_answers`` 的键。

    ``classics`` 取 ``mix_dir/*.txt``（公版古典小说），``stories`` 取
    ``mix_dir/story-*/*.txt``（作者原创、**故事部分与 AI 助手共同创作**的叙事，
    键带目录名以防重名撞键）。
    """
    notes_root, mix_root = pathlib.Path(notes_dir), pathlib.Path(mix_dir)
    out: dict[str, dict[str, str]] = {"notes": {}, "classics": {}, "stories": {}}
    for p in sorted(notes_root.glob("*.txt")):
        out["notes"][p.name] = p.read_text(encoding="utf-8", errors="ignore")
    for p in sorted(mix_root.glob("*.txt")):
        out["classics"][p.name] = p.read_text(encoding="utf-8", errors="ignore")
    for p in sorted(mix_root.glob("story-*/*.txt")):
        out["stories"][f"{p.parent.name}/{p.name}"] = p.read_text(
            encoding="utf-8", errors="ignore")
    return out


def _cjk_ratio(text: str) -> float:
    if not text:
        return 0.0
    return len(re.findall(r"[\u4e00-\u9fff]", text)) / len(text)


def _cloze_sentence_ok(sent: str) -> bool:
    """句子够不够当填空题：长度、汉字占比、不是围栏/表格/标题行。"""
    if not 16 <= len(sent) <= 240:
        return False
    if "```" in sent or BLANK in sent or "____" in sent:
        return False
    if sent[0] in "#|>":
        return False
    cjk = len(re.findall(r"[\u4e00-\u9fff]", sent))
    return cjk >= 8 and _cjk_ratio(sent) >= 0.35


def _span_ok(span: str) -> bool:
    """被挖掉的那一段够不够当答案：2–40 字、无占位符、不是纯标点。"""
    s = span.strip()
    if not 2 <= len(s) <= 40:
        return False
    if BLANK in s or "```" in s:
        return False
    return bool(re.search(r"[\u4e00-\u9fffA-Za-z0-9]", s))


#: 定义式术语的答案闸要额外挡的字符。``sft_notes_data._TERM_PUNCT_BAD`` 里没有
#: 句末标点与引号，而古文里「…新太爺____是隱在門內看時」切出来的术语是
#: ``到任．丫鬟于`` —— 实测紅樓夢 856 条 ``cloze_term`` 里六成是这种跨标点碎片。
_SPAN_STOP = set("。！？…．，,、；;：:「」“”‘’《》\"'（）()")
#: 以这些字收尾的术语是半截短语（``見世人都`` / ``原来`` 之外的多数情况）。
_SPAN_TAIL_BAD = ("的", "是", "在", "与", "和", "了", "就", "都")


def _term_span_ok(span: str) -> bool:
    """术语型答案：不许跨标点、不许带引号、不许以虚词收尾。"""
    s = span.strip()
    if set(s) & _SPAN_STOP or s.endswith(_SPAN_TAIL_BAD):
        return False
    if any(ch in s for ch in "0123456789") and _cjk_ratio(s) < 0.5:
        return False
    return _span_ok(s)


def anchor_spans(sent: str) -> list[tuple[str, int, int]]:
    """一句话里可挖的锚点 ``(kind, start, end)``，优先级即返回顺序。

    数字在前、拉丁术语其次、定义式术语最后 —— 前两者是最像**知识**的目标
    （``1915年``、``AdamW``），而泛泛的「是」切出来的术语噪声最大。
    """
    out: list[tuple[str, int, int]] = []
    for m in _NUM_RE.finditer(sent):
        if _span_ok(m.group(0)):
            out.append(("cloze_num", m.start(), m.end()))
    for m in _LATIN_RE.finditer(sent):
        if _span_ok(m.group(0)):
            out.append(("cloze_tech", m.start(), m.end()))
    for term, _rest in SN._def_terms(sent):
        pos = sent.find(term)
        if pos >= 0 and _term_span_ok(term):
            out.append(("cloze_term", pos, pos + len(term)))
    return out


#: 数字量词 → 疑问词。把 ``1915年`` 换成 ``哪一年`` 就得到一句**自然的中文问句**，
#: 而答案是那个数字片段本身 —— 这是本项目唯一能做到「问得像人话 + 答案逐字来自
#: 原文 + 完全不靠模型生成」的问答放大方式。匹配不到量词时退回 ``多少``。
_WH_BY_UNIT = (("年", "哪一年"), ("月", "哪个月"), ("日", "哪一天"), ("号", "哪一天"),
               ("岁", "多少岁"), ("%", "百分之多少"), ("‰", "千分之多少"),
               ("元", "多少钱"), ("人", "多少人"), ("次", "多少次"), ("倍", "多少倍"),
               ("小时", "多少小时"), ("分钟", "多少分钟"), ("秒", "多少秒"),
               ("米", "多少米"), ("公里", "多少公里"), ("千米", "多少千米"),
               ("天", "多少天"), ("个", "多少个"), ("种", "多少种"), ("维", "多少维"),
               ("层", "多少层"), ("bit", "多少位"), ("B", "多少字节"),
               ("KB", "多少 KB"), ("MB", "多少 MB"), ("GB", "多少 GB"),
               ("Hz", "多少赫兹"), ("倍", "多少倍"))


def _wh_word(span: str) -> str:
    """数字片段 → 疑问词（``1915年`` → ``哪一年``，``4.5%`` → ``百分之多少``）。"""
    for unit, word in _WH_BY_UNIT:
        if span.endswith(unit):
            return word
    return "多少"


def qa_wh_numbers(sents: list[str], source: str, subject: str,
                  rng: random.Random, *, max_per_sent: int = 2) -> list[dict]:
    """数字 → 疑问词的机械问答：``…于1915年提出…`` → ``问：…于哪一年提出…？``。

    答案就是 ``1915年`` 本身，是来源句的连续片段。与填空的区别在于题面读起来
    像一句人话，「问：/答：」的壳也就有真内容可学，而不是只有句读。
    """
    out: list[dict] = []
    for sent in sents:
        if not _cloze_sentence_ok(sent):
            continue
        n_made = 0
        for m in _NUM_RE.finditer(sent):
            if n_made >= max_per_sent:
                break
            span = m.group(0)
            if not _span_ok(span):
                continue
            q = sent[:m.start()] + _wh_word(span) + sent[m.end():]
            q = q.rstrip("。！？…").strip()
            if not 6 <= len(q) <= 300 or "？" in q:
                continue
            prompt = QA_TEMPLATE.format(q=q + "？")
            if len(prompt) + len(span) > _MAX_ITEM_CHARS:
                continue
            out.append({"prompt": prompt, "answer": span, "kind": "qa_wh_num",
                        "source": source, "subject": subject})
            n_made += 1
    return out


def qa_terms(sents: list[str], source: str, subject: str,
             rng: random.Random) -> list[dict]:
    """拉丁术语 → ``什么是 AdamW？``，答案就是**那一整句**（含该术语的原文句）。"""
    out: list[dict] = []
    seen: set[str] = set()
    for sent in sents:
        if not _answer_ok_sentence(sent):
            continue
        for m in _LATIN_RE.finditer(sent):
            term = m.group(0)
            if term.lower() in seen or not 3 <= len(term) <= 24:
                continue
            seen.add(term.lower())
            item = SN._emit("def", term, sent, rng, source, subject)
            if item is not None:
                item["kind"] = "qa_term"
                out.append(item)
    return out


def _answer_ok_sentence(sent: str) -> bool:
    """整句当答案时的门槛：走 ``sft_notes_data`` 的同一把尺子，不另立一套。"""
    return SN._answer_ok(sent) and _cjk_ratio(sent) >= 0.4


#: 古籍问答闸要挡的东西：术语带引号（``"那僧道``）或答案是对话引文。
_QUOTE_CHARS = "「」“”‘’《》\"'"
#: 实测：紅樓夢一篇出 1207 条 ``def``，绝大多数是 ``问：什么是道人問道？`` 这种
#: 把对话引文里的「道」当定义式切出来的噪声。古籍只保留这四类规则。
_CLASSICAL_KINDS = ("enum", "how", "why", "diff", "topic")


def _qa_gate(fam: str, rows: list[dict]) -> list[dict]:
    """按族过滤问答：古籍只留结构性规则，叙事丢掉引文切出来的假定义。

    ⚠️ 判据是「问题里有没有引号 / 答案是不是以引号开头」：``是`` 在古文与小说
    对白里根本不是系词，``…道人道：“…`` 被切出来就变成 ``什么是道人道？``。
    实测紅樓夢一篇 1207 条 ``def`` 里 96% 是这种，留着只会把「对话」教成噪声。
    """
    if fam in ("notes", "wiki"):
        return rows
    out = []
    for r in rows:
        if fam == "classics" and r["kind"] not in _CLASSICAL_KINDS:
            continue
        q = r["prompt"].split("问：", 1)[-1]
        if set(q) & set(_QUOTE_CHARS) or r["answer"][0] in "「“\"'《":
            continue
        if fam == "classics" and (set(r["answer"]) & set(_QUOTE_CHARS)):
            continue
        if fam == "stories" and not _answer_ok_sentence(r["answer"]):
            continue
        out.append(r)
    return out


def sentence_clozes(sents: list[str], source: str, subject: str, rng: random.Random,
                    *, text: str = "", max_per_sent: int = 2) -> list[dict]:
    """逐句挖空 —— 这是把样本数提上去的主力。

    每句最多挖 ``max_per_sent`` 个**互不重叠**的空（同一段被挖两次的话，两个题面
    只差一个空，模型见到的是同一句话两遍，边际信息为零）。

    句子短于 60 字时把上一句也放进题面：评测集（``pilot-l-cloze-val``）给的是
    两百字以上的上下文，题面太光秃会让训练与推理的难度对不上。
    ``split_sentences`` 会吃掉换行，所以拼接前必须验一句 ``prev+sent in text``
    —— 不验的话题面里有 12% 的条目是**原文里并不存在**的拼接串。
    """
    out: list[dict] = []
    for i, sent in enumerate(sents):
        if not _cloze_sentence_ok(sent):
            continue
        used: list[tuple[int, int]] = []
        for kind, a, b in anchor_spans(sent):
            if len(used) >= max_per_sent:
                break
            if any(a < u1 and b > u0 for u0, u1 in used):
                continue
            body, off = sent, 0
            prev = sents[i - 1] if 0 < i else ""
            if (len(sent) < 60 and prev and len(prev) <= 160
                    and (text and prev + sent in text or not text)):
                body, off = prev + sent, len(prev)
            a, b = a + off, b + off
            item = _cloze_item(body, a, b, kind, source, subject, rng)
            if item is not None:
                out.append(item)
                used.append((a, b))
    return out


def _masked_ok(masked: str) -> bool:
    """题面里的空必须**唯一、且恰好是 4 个下划线**。

    实测两种塌陷，都会让「答案该填在哪」变得不唯一：
    ① 源文本自带 ``____``（紅樓夢 正文里就有），掩码后题面出现两个空 —— 审计按
       「替换第一个」去核，5 条里 2 条是这么报的假违规，而模型同样分不清；
    ② ``_LATIN_RE`` 命中了 ``__new__`` / ``__exit__`` / ``__gt__`` 里的 ``new__``，
       掩码后变成 6 个连着的下划线（``调用顺序：______ → init``）。
    """
    return re.findall(r"_+", masked) == ["____"]


def _cloze_item(body: str, a: int, b: int, kind: str, source: str, subject: str,
                rng: random.Random) -> dict | None:
    span = body[a:b]
    masked = body[:a] + "____" + body[b:]
    if not _span_ok(span) or not _masked_ok(masked):
        return None
    prompt = rng.choice(PD._SFT_TEMPLATES).format(body=masked, answer="")
    if len(prompt) + len(span) > _MAX_ITEM_CHARS:
        return None
    return {"prompt": prompt, "answer": span, "kind": kind, "source": source,
            "subject": subject}


def paragraph_clozes(text: str, source: str, subject: str, seed: int,
                     *, per_chars: int = 120, floor: int = 400,
                     ceiling: int = 6000) -> list[dict]:
    """``build_cloze_set`` 的段落口径（与上一批同一套产物，便于对照）。

    预算按**正文长度**给（每 120 字一个空），而不是每篇固定 400 个 —— 固定值会让
    一篇 65 万字的古籍和一个 2,000 字的故事拿到同样的配额，样本数就被短文档卡死。
    """
    n = min(ceiling, max(floor, len(text) // per_chars))
    items = PD.build_cloze_set(text, n, seed=seed)
    pairs = PD.to_sft(items, seed)
    for p, it in zip(pairs, items):
        p.update({"kind": "cloze_para", "source": source, "subject": subject})
    # ⚠️ 丢掉答案里含换行的条目：``make_cloze`` 允许答案以 ``\n`` 收尾，于是古文
    #    里会产出 ``…罵襲人：“忘\n`` 这种目标 —— 它确实逐字在原文里，但让模型学的
    #    是「在行尾停下」，而评测集（pilot-l-cloze-val）的答案没有一条带换行。
    #    空唯一性同理：紅樓夢 正文自带 ``____``，掩码后会同时出现两个空。
    return [p for p in pairs
            if "\n" not in p["answer"]
            and _masked_ok(strip_template(p["prompt"]) or "")
            and len(p["prompt"]) + len(p["answer"]) <= _MAX_ITEM_CHARS]


def continuations(text: str, source: str, subject: str, rng: random.Random,
                  *, n: int = 120) -> list[dict]:
    """段落 → 续写：前 55% 当题面、后 1–3 句当答案，两边都是原文连续片段。

    只从**单行段落**里切：跨行段落经 ``split_sentences`` 拼接后首尾换行会被吃掉，
    那就不是原文的连续片段了，``verify_answers`` 会当场炸。
    """
    out: list[dict] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if len(para) < 120 or "\n" in para:
            continue
        sents = SN.split_sentences(para)
        if len(sents) < 3:
            continue
        cut = max(1, int(len(sents) * 0.55))
        body, tail = "".join(sents[:cut]), "".join(sents[cut:cut + 3])
        if len(body) < 40 or not SN._answer_ok(tail) or len(tail) > 240:
            continue
        prompt = rng.choice(SN.STORY_TEMPLATES).format(body=body, answer="")
        if len(prompt) + len(tail) > _MAX_ITEM_CHARS:
            continue
        out.append({"prompt": prompt, "answer": tail, "kind": "story_continue",
                    "source": source, "subject": subject})
    rng.shuffle(out)
    return out[:n]


def qa_from_chapters(text: str, source: str, subject: str,
                     rng: random.Random) -> list[dict]:
    """``第一回 甄士隱夢幻識通靈`` → 紧随其后的首句；答案是原文里的那一句。"""
    lines = text.split("\n")
    out: list[dict] = []
    for i, raw in enumerate(lines):
        m = _CHAPTER_RE.match(raw)
        if not m:
            continue
        ans = SN._first_sentence_after(lines, i + 1)
        if not ans:
            continue
        item = SN._emit("topic", m.group("h"), ans, rng, source, subject)
        if item is not None:
            out.append(item)
    return out


def dedupe(rows: list[dict]) -> list[dict]:
    """按 ``(题面, 答案)`` 的规范化形式去重，保留第一次出现。"""
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []
    for r in rows:
        key = (SN.normalise(r["prompt"]), SN.normalise(r["answer"]))
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def dedupe_near(rows: list[dict], *, n: int = 12) -> tuple[list, dict]:
    """近似重复：题面的 5-最小哈希相同就只留第一条。

    为什么需要它：语料里有**同一段文字的多份拷贝**。``stories`` 目录下 30 个
    ``story-rNN`` 装的是同一批故事的不同版本，措辞差一两个字，于是 ``(题面, 答案)``
    精确去重抓不住（实测原始 41,850 条只在精确去重后剩 8,453 条，而剩下的仍有两三成
    是互为近邻的拷贝）。近重复不删的话，样本数会被少数段落撑起来 —— 那正是
    「把一句话反复过几十遍」的另一种形态，只是藏得更深。
    """
    seen: set[tuple] = set()
    kept, dropped = [], []
    for r in rows:
        k = minhash_key(r["prompt"], n)
        if k is not None and k in seen:
            dropped.append(r)
            continue
        if k is not None:
            seen.add(k)
        kept.append(r)
    return kept, {"n": len(dropped),
                  "kinds": dict(collections.Counter(x["kind"] for x in dropped))}


def cap_answer_repeats(rows: list[dict], k: int, seed: int) -> tuple[list, dict]:
    """同一个答案最多保留 ``k`` 条 —— 控住「一句话被问二十种问法」的膨胀。

    语料里同一句会反复出现（古籍尤甚），不设上限的话样本数会被少数句子撑起来，
    而模型见到的仍是同一件事。被丢掉的条数按 kind 记账返回。
    """
    rng = random.Random(seed)
    buckets: dict[str, list[int]] = collections.defaultdict(list)
    for i, r in enumerate(rows):
        buckets[SN.normalise(r["answer"])].append(i)
    keep: set[int] = set()
    dropped: list[dict] = []
    for _ans, idx in buckets.items():
        if len(idx) <= k:
            keep.update(idx)
        else:
            picked = set(rng.sample(idx, k))
            keep.update(picked)
            dropped += [rows[i] for i in idx if i not in picked]
    return [r for i, r in enumerate(rows) if i in keep], \
        dict(collections.Counter(x["kind"] for x in dropped))


def ruler_shingles(path, *, n: int = 12) -> set[str]:
    """测尺自身的 ``n`` 字片段集合：探针 JSON 与 cloze-val JSON 两种结构都吃。

    ⚠️ 两种结构**都有** ``cloze`` 键，所以判别必须看 ``mc`` / ``code_run`` 这类
    探针独有的键 —— 只看 ``cloze`` 的话探针会被当成 cloze-val 解析，代码题与成品
    多选整批漏掉，而审计照样打印「重叠 0」。填空条的 ``▢`` 必须先填回答案再取
    片段，否则跨空窗口会拼出一个原文里不存在的字符串。
    """
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    is_probe = any(k in payload for k in ("mc", "code_run", "code_fill", "code_expr"))
    if is_probe:
        return SN.probe_shingle_set(path, n=n, full=True)
    out: set[str] = set()
    for it in payload.get("cloze") or []:
        body = str(it.get("body") or it.get("prompt") or "")
        if NP.BLANK in body:
            body = body.replace(NP.BLANK, str(it.get("answer", "")))
        out |= SN.shingles(body, n)
        out |= SN.shingles(str(it.get("answer", "")), n)
    return out


def audit_ruler(sft: list[dict], path, *, n: int = 12) -> dict:
    """逐条对账：SFT 文本与某把尺子共享 ``n`` 字片段的条目数（必须为 0）。

    ⚠️ 逐条取 shingle 再与尺子的集合求交，**不能**先把全部样本拼成一个大串：
    拼接处会造出原样本里不存在的跨样本片段（上一批实测那样算会虚报 56 条）。
    口径是「题面+答案」的规范化文本，与 ``sft_notes_data.audit_overlap`` 的 B1 同源。
    """
    sh = ruler_shingles(path, n=n)
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    refs = []
    for fam in ("cloze", "code_run", "code_fill", "code_expr"):
        refs += list(payload.get(fam) or [])
    for rows in (payload.get("mc") or {}).values():
        refs += list(rows or [])
    if not refs:
        refs = list(payload.get("cloze") or [])
    sft_prompts = {SN.normalise(x["prompt"]) for x in sft}
    sft_pairs = {f"{SN.sha1(x['prompt'])}|{SN.sha1(x['answer'])}" for x in sft}
    hits = []
    for i, x in enumerate(sft):
        inter = SN.shingles(SN.normalise(x["prompt"]) + SN.normalise(x["answer"]), n) & sh
        if inter:
            hits.append({"idx": i, "kind": x["kind"], "source": x["source"],
                         "n_hit": len(inter), "sample": sorted(inter)[:2]})
    hash_hits = [i for i, it in enumerate(refs)
                 if f"{SN.sha1(it.get('prompt', ''))}|{SN.sha1(it.get('answer', ''))}"
                 in sft_pairs]
    prompt_hits = [i for i, it in enumerate(refs)
                   if SN.normalise(str(it.get("prompt", ""))) in sft_prompts]
    return {"ruler": pathlib.Path(path).name, "shingle_n": n, "n_sft": len(sft),
            "n_refs": len(refs), "ruler_shingles": len(sh), "overlap": len(hits),
            "pair_hash_overlap": len(hash_hits), "prompt_exact_overlap": len(prompt_hits),
            "examples": hits[:5]}


def _doc_rows(fam: str, source: str, text: str, subject: str, seed: int,
              rng: random.Random) -> list[dict]:
    """一篇文档 → 全部机械样本（问答 / 逐句填空 / 段填空 / 续写）。

    数字疑问式问答（``qa_wh_num``）只给现代汉语的三族：古文里的阿拉伯数字是
    回目序号或页码，替换成疑问词后是 ``问：多少，寶玉才情不凡…`` 这种残句。
    """
    sents = SN.split_sentences(text)
    qa = _qa_gate(fam, SN.qa_from_document(text, source, subject, rng)
                  + qa_from_chapters(text, source, subject, rng))
    if fam != "classics":
        qa += qa_wh_numbers(sents, source, subject, rng)
        qa += qa_terms(sents, source, subject, rng)
    doc_seed = int(hashlib.sha1(source.encode("utf-8")).hexdigest()[:8], 16) ^ seed
    rows = qa + sentence_clozes(sents, source, subject, rng, text=text)
    rows += paragraph_clozes(text, source, subject, doc_seed)
    if fam == "stories":
        rows += continuations(text, source, subject, rng)
    return rows


def strip_template(prompt: str) -> str | None:
    """把 ``posttrain_data`` / ``sft_notes_data`` 的任一模板从题面里剥掉，只留正文。

    审计要靠它把题面还原成正文、再把空填回去与原文比对 —— 剥不出模板就返回 ``None``，
    由调用方记一笔，**不猜**。
    """
    for tmpl in PD._SFT_TEMPLATES + SN.STORY_TEMPLATES:
        head, sep, tail = tmpl.partition("{body}")
        if not sep:
            continue
        tail = tail.replace("{answer}", "")
        if prompt.startswith(head) and prompt.endswith(tail) \
                and len(prompt) >= len(head) + len(tail):
            return prompt[len(head):len(prompt) - len(tail)]
    return None


#: 最小哈希用几个片段做「近似重复」的键。取 5 个最小哈希值：集合相似的两条题面
#: 极可能撞到同一个键，而 5×64 位哈希的偶然碰撞可以忽略。
_MINHASH_K = 5


def minhash_key(text: str, n: int = 12) -> tuple | None:
    """题面的 5-最小哈希键；短于 ``n`` 字（片段集为空）时返回 ``None``。"""
    sh = SN.shingles(text, n)
    if not sh:
        return None
    hs = sorted(int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:16], 16) for s in sh)
    return tuple(hs[:_MINHASH_K])


def audit_rows(sft: list[dict], docs: dict[str, str], *, n: int = 12) -> dict:
    """成品机械自查：出处分级、**填空位置一致性**、近似重复、长度分布。

    「填空位置一致性」是本模块自己造出来的那一步的独立复核：把题面的 ``____``
    填回答案、剥掉模板，得到的串必须在来源文档里找得到。它比 ``verify_answers``
    强 —— 后者只查答案能不能找到，查不出「答案被填在了错误的地方」。
    """
    sourced = templated = blank_ok = blank_checked = 0
    blank_bad: list[dict] = []
    keys: dict[tuple, list[int]] = collections.defaultdict(list)
    by_kind_len: dict[str, list[int]] = collections.defaultdict(list)
    for i, x in enumerate(sft):
        doc = docs.get(x["source"], "")
        if x["answer"] in doc:
            sourced += 1
        body = strip_template(x["prompt"])
        if body is None:
            by_kind_len[x["kind"]].append(len(x["answer"]))
            continue
        templated += 1
        by_kind_len[x["kind"]].append(len(x["answer"]))
        if "____" in body:
            blank_checked += 1
            if body.replace("____", x["answer"], 1) in doc:
                blank_ok += 1
            elif len(blank_bad) < 5:
                blank_bad.append({"idx": i, "kind": x["kind"], "source": x["source"],
                                  "body": body[:80], "answer": x["answer"][:30]})
        k = minhash_key(x["prompt"], n)
        if k is not None:
            keys[k].append(i)
    clusters = sorted((len(v) for v in keys.values()), key=lambda z: -z)
    dup_items = sum(c for c in clusters if c > 1)
    return {
        "n": len(sft), "sourced": sourced, "answer_is_doc_substring": sourced == len(sft),
        "template_stripped": templated, "blank_position_checked": blank_checked,
        "blank_position_ok": blank_ok,
        "blank_position_bad": blank_checked - blank_ok, "blank_bad_examples": blank_bad,
        "minhash_near_dup_groups": sum(1 for c in clusters if c > 1),
        "minhash_items_in_dup_groups": dup_items,
        "minhash_largest_group": clusters[0] if clusters else 0,
        "answer_len_by_kind": {k: {"n": len(v), "mean": round(sum(v) / len(v), 1),
                                   "min": min(v), "max": max(v)}
                               for k, v in sorted(by_kind_len.items(),
                                                  key=lambda kv: -len(kv[1]))},
    }


def build_bulk(notes_dir, mix_dir, probe_path, val_path, *, seed: int = 20261005,
               caps: dict | None = None, answer_cap: int = 8,
               wiki_text: str | None = None) -> dict:
    """三族（+ 可选维基）→ 一份去重、零重叠、逐条可溯源的 SFT 数据。"""
    caps = {"notes": 0, "classics": 18000, "stories": 18000, "wiki": 0} | (caps or {})
    sources = load_sources(notes_dir, mix_dir)
    if wiki_text:
        # ⚠️ 维基语料按 50 万字切成伪文档：整份当一篇的话，``split_sentences`` 会
        #    一次性建出上百万条句子、``build_cloze_set`` 也只拿到一个种子，
        #    而且「每篇一个配额」这件事就失效了。切片后 ``verify_answers`` 的键
        #    也仍是原来那份文本 —— 答案照样逐字可查。
        step = 500_000
        sources["wiki"] = {f"wiki-train-{i // step:05d}": wiki_text[i:i + step]
                           for i in range(0, len(wiki_text), step)}
    spans = SN.load_probe_sentences(probe_path)
    narrow_sh = SN.probe_shingle_set(probe_path)
    rulers = [SN.probe_shingle_set(probe_path, full=True), ruler_shingles(val_path)]
    rng = random.Random(seed)

    raw: dict[str, list[dict]] = collections.defaultdict(list)
    per_source: dict[str, dict] = {}
    for fam in FAMILIES:
        for source, text in sources.get(fam, {}).items():
            if fam == "notes" and source in SN.HELDOUT_NOTES:
                per_source[source] = {"family": fam, "held_out": True, "chars": len(text)}
                continue
            clean = text
            if fam == "notes":
                clean, missed = SN.strip_probe_sentences(clean, spans.get(source, []))
                clean, n_line, c_line = SN.drop_leaky_lines(clean, narrow_sh)
            else:
                missed, n_line, c_line = [], 0, 0
            subject = SN.SUBJECT_LABEL.get(source, fam)
            if fam == "stories":
                subject = "叙事"
            elif fam == "classics":
                subject = "古籍"
            rows = _doc_rows(fam, source, clean, subject, seed, rng)
            raw[fam] += rows
            per_source[source] = {"family": fam, "held_out": False, "chars": len(text),
                                  "clean": len(clean), "stripped": len(spans.get(source, [])),
                                  "missed": len(missed), "lines_dropped": n_line,
                                  "chars_dropped": c_line, "rows": len(rows)}

    kept, fam_table = [], {}
    for fam in FAMILIES:
        rows = raw.get(fam) or []
        n0 = len(rows)
        rows = dedupe(rows)
        n1 = len(rows)
        rows, near = dedupe_near(rows)
        n1b = len(rows)
        rows, drop_kinds = cap_answer_repeats(rows, answer_cap, seed)
        n2 = len(rows)
        rng.shuffle(rows)
        limit = int(caps.get(fam) or 0)
        if limit and len(rows) > limit:
            rows = rows[:limit]
        kept += rows
        fam_table[fam] = {"raw": n0, "after_pair_dedup": n1,
                          "after_near_dedup": n1b, "near_dropped": near,
                          "after_answer_cap": n2,
                          "capped": len(rows), "answer_cap_dropped": drop_kinds,
                          "cap": limit}
    rng.shuffle(kept)
    n_before_leak = len(kept)
    survived = []
    leak_drop: dict[str, int] = collections.Counter()
    for x in kept:
        sh = SN.shingles(SN.normalise(x["prompt"]) + SN.normalise(x["answer"]))
        if any(sh & r for r in rulers):
            leak_drop[x["kind"]] += 1
            continue
        survived.append(x)
    docs = {k: v for fam in FAMILIES for k, v in sources.get(fam, {}).items()}
    return {"sft": survived, "families": fam_table, "per_source": per_source,
            "sources": docs, "dropped_samples": n_before_leak - len(survived),
            "dropped_kinds": dict(leak_drop), "seed": seed,
            "heldout_notes": list(SN.HELDOUT_NOTES), "answer_cap": answer_cap}


def summarise(data: dict, probe_path, val_path) -> dict:
    """产物自检 + 两条审计 + 分布表；``verify_answers`` 不合就抛异常。"""
    sft = data["sft"]
    return {
        "n_sft": len(sft),
        "sourced": SN.verify_answers(sft, data["sources"]),
        "kinds": dict(collections.Counter(x["kind"] for x in sft).most_common()),
        "families": data["families"],
        "subjects": SN.subject_table(sft),
        "avg_prompt_chars": round(sum(len(x["prompt"]) for x in sft) / max(1, len(sft)), 1),
        "avg_answer_chars": round(sum(len(x["answer"]) for x in sft) / max(1, len(sft)), 1),
        "qa_template_share": round(sum(x["prompt"].startswith("问：") for x in sft)
                                   / max(1, len(sft)), 4),
        "audit_probe": audit_ruler(sft, probe_path),
        "audit_cloze_val": audit_ruler(sft, val_path),
        "selfcheck": audit_rows(sft, data["sources"]),
        "dropped_samples": data["dropped_samples"],
        "dropped_kinds": data["dropped_kinds"],
        "by_source_top": dict(sorted(
            collections.Counter(x["source"] for x in sft).items(),
            key=lambda kv: -kv[1])[:12]),
    }


def sample_rows(sft: list[dict], docs: dict[str, str], *, k: int = 20,
                seed: int = 20261005) -> list[dict]:
    """随机抽 ``k`` 条并附上**机械判据**，供人逐条判「成不成立」。

    判据只回答「能不能在原文里接上」，回答不了「问得好不好」—— 后者要人看，
    所以这里把题面/答案/来源原样带出来，不替代人的判断。
    """
    out = []
    for x in random.Random(seed).sample(sft, min(k, len(sft))):
        doc = docs.get(x["source"], "")
        body = strip_template(x["prompt"])
        ok = x["answer"] in doc
        if body is not None and "____" in body:
            ok = ok and body.replace("____", x["answer"], 1) in doc
        out.append({"kind": x["kind"], "source": x["source"], "prompt": x["prompt"],
                    "answer": x["answer"], "mechanically_ok": bool(ok)})
    return out


def _cmd_build(args) -> int:
    out = pathlib.Path(args.out)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} 已存在；不换 --out 就得显式给 --force")
    wiki_text = None
    if args.wiki_chars:
        from data.pipeline import TokenizedCorpus
        from data.tokenizers import load_bundle

        tc = TokenizedCorpus(args.wiki_corpus, args.tokenized_name)
        ids = tc.load_dtype("train")
        bundle = load_bundle(tc.dir / "tokenizer")
        wiki_text = bundle.decode(ids[:args.wiki_chars].tolist())
        print(f"  维基 train 前 {args.wiki_chars:,} token → {len(wiki_text):,} 字")
    caps = {"notes": args.cap_notes, "classics": args.cap_classics,
            "stories": args.cap_stories, "wiki": args.cap_wiki}
    data = build_bulk(args.notes, args.mix, args.probe, args.val, seed=args.seed,
                      caps=caps, answer_cap=args.answer_cap, wiki_text=wiki_text)
    rep = summarise(data, args.probe, args.val)
    rep["samples_20"] = sample_rows(data["sft"], data["sources"], seed=args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"sft": data["sft"], "report": rep, "seed": args.seed,
                               "heldout_notes": data["heldout_notes"],
                               "per_source": data["per_source"]},
                              ensure_ascii=False), encoding="utf-8", newline="\n")
    # ⚠️ 报告单独落一份**小文件**：训练数据本身 18–28 MB，不入库；审计与分布
    #    只有 ~200 KB，是「结论不靠印象」的那份证据，必须连同生产者一起提交。
    if args.report_out:
        rp = pathlib.Path(args.report_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(rep, ensure_ascii=False, indent=1),
                      encoding="utf-8", newline="\n")
    sc = rep["selfcheck"]
    print(f"  SFT {rep['n_sft']:,} 条（去重后）；末道闸丢 {rep['dropped_samples']:,} 条")
    print(f"  族分布 {json.dumps(rep['families'], ensure_ascii=False)}")
    print(f"  口径 {json.dumps(rep['kinds'], ensure_ascii=False)}")
    print(f"  探针重叠 {rep['audit_probe']['overlap']}；"
          f"cloze-val 重叠 {rep['audit_cloze_val']['overlap']}（12 字 shingle）；"
          f"pair 哈希 {rep['audit_probe']['pair_hash_overlap']}/"
          f"{rep['audit_cloze_val']['pair_hash_overlap']}")
    print(f"  自查：出处 {sc['sourced']}/{sc['n']}；填空位置 {sc['blank_position_ok']}/"
          f"{sc['blank_position_checked']}；近似重复组 {sc['minhash_near_dup_groups']}"
          f"（涉及 {sc['minhash_items_in_dup_groups']} 条，最大组 {sc['minhash_largest_group']}）")
    print(f"  → {out}")
    return 0


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="批量机械抽取 SFT 数据（含两把尺子的零重叠对账）")
    p.add_argument("build", nargs="?")
    p.add_argument("--notes", required=True)
    p.add_argument("--mix", required=True)
    p.add_argument("--probe", default=str(HERE / "results" / "notes-probe.json"))
    p.add_argument("--val", default=str(HERE / "results" / "pilot-l-cloze-val.json"))
    p.add_argument("--out", required=True)
    p.add_argument("--report-out", default=None,
                   help="把小份的审计报告单独落一份（入库用；训练数据本身不入库）")
    p.add_argument("--wiki-corpus", default="corpus/wiki-330m")
    p.add_argument("--tokenized-name", default="char-pad32000")
    p.add_argument("--wiki-chars", type=int, default=0)
    p.add_argument("--cap-notes", type=int, default=0)
    p.add_argument("--cap-classics", type=int, default=18000)
    p.add_argument("--cap-stories", type=int, default=18000)
    p.add_argument("--cap-wiki", type=int, default=0)
    p.add_argument("--answer-cap", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261005)
    p.add_argument("--force", action="store_true")
    return _cmd_build(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
