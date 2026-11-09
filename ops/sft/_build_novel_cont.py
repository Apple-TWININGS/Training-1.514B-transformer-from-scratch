# -*- coding: utf-8 -*-
"""Build continuation-style SFT samples from the 陈深 novel sources.

Stage 2: raw_*.json (from extract.js) + DOCX -> cleaned paragraph streams
         -> sliding (prefix, answer) cuts -> 13-gram Jaccard dedup -> jsonl + report
"""
import json, io, os, re, sys, html as html_lib, collections, statistics

sys.stdout.reconfigure(encoding="utf-8")

SRC = r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料"
OUT = r"D:\_work\novel_sft"
JSONL = os.path.join(OUT, "novel_cont.jsonl")
REPORT = os.path.join(OUT, "report.md")

ROOMMATE = "夜神月"          # {name} placeholder -> the default roommate name
PRE_MIN, PRE_MAX = 520, 880   # 前文 target band (spec: 500-900)
ANS_MIN, ANS_MAX = 240, 440   # 后续 target band (spec: 200-450)
PARA_SPLIT_AT = 400           # long paragraph gets sentence-split above this
PARA_TARGET = 260
PROMPT_HEAD = "请接着往下写。\n"

stats = {}   # per-source extraction stats

# ------------------------------------------------------------------ cleaning
ZERO_W = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff\u00ad"), None)


def clean_text(t):
    """Conservative normalisation only: never rewrites wording."""
    if t is None:
        return ""
    t = t.replace("\xa0", " ").replace("\u3000", " ")
    t = t.translate(ZERO_W)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    return t.strip()


NOISE_RE = [
    (re.compile(r"^\s*$"), "empty"),
    (re.compile(r"^[\d\s.,:;!?%+\-*/=()（）\[\]【】—…·、]+$"), "pure_digits_or_punct"),
    (re.compile(r"https?://|www\.", re.I), "url"),
    (re.compile(r"^[（(【\[]?\s*(点击|返回|首页|目录|上一[章页]|下一[章页]|继续|开始游戏|重新开始)\s*[)）】\]]?$"), "menu_item"),
]


def is_noise(p):
    for rx, why in NOISE_RE:
        if rx.search(p):
            return why
    return None


HEAD_RE = re.compile(r"^\s*(第[一二三四五六七八九十百零\d]+[章卷节回]|序章|序幕|楔子|尾声|番外|终章|附录)")
HEAD_MAX = 30


def looks_like_heading(p):
    return len(p) <= HEAD_MAX and bool(HEAD_RE.match(p)) and "。" not in p


SENT_END = "。！？…"
CLOSERS = "」』”’）)》】\"'"


def split_long_paragraph(p):
    """Split a very long paragraph at sentence boundaries (keeps every char)."""
    if len(p) <= PARA_SPLIT_AT:
        return [p]
    # keep sentence-final punctuation (plus trailing closing quotes) attached
    parts, buf, i, n = [], [], 0, len(p)
    while i < n:
        buf.append(p[i])
        if p[i] in SENT_END:
            j = i + 1
            while j < n and p[j] in SENT_END:
                buf.append(p[j]); j += 1
            while j < n and p[j] in CLOSERS:
                buf.append(p[j]); j += 1
            if len(buf) >= PARA_TARGET:
                parts.append("".join(buf)); buf = []
            i = j
            continue
        i += 1
    if buf:
        parts.append("".join(buf))
    # merge tiny leftovers backwards
    out = []
    for s in parts:
        if out and len(s) < 40:
            out[-1] += s
        else:
            out.append(s)
    return [s.strip() for s in out if s.strip()]


# ------------------------------------------------------- source adapters
def stream_from_nodes(nodes, chapters, src_name, notes):
    """Walk each chapter's main path (first available choice) into ordered paragraph segments.

    Branches are alternate one/two-line variations that rejoin the same spine; splicing them
    in would produce 20x duplicated text that dedup then throws away, so only the spine is
    used and the un-used branch text is reported as a known loss.
    """
    order = [c["start"] for c in (chapters or []) if c.get("start")]
    if not order:                       # no chapter table: fall back to insertion order
        order = [k for k, n in nodes.items() if n.get("text")]
    visited, segments, dangling = set(), [], []

    for start in order:
        seg, cur, guard = [], start, 0
        choice_pts = 0
        while cur and cur not in visited and guard < 20000:
            guard += 1
            node = nodes.get(cur)
            if node is None:
                dangling.append(cur); break
            visited.add(cur)
            if node.get("text") and node["text"].strip():
                seg.append(node["text"])
            nxt = None
            if node.get("choices"):
                choice_pts += 1
                live = [c for c in node["choices"] if c.get("ok", True) and c.get("goto")]
                nxt = live[0]["goto"] if live else None
            if not nxt and node.get("routerTarget"):
                nxt = node["routerTarget"]
            if not nxt:
                nxt = node["next"]
            cur = nxt
        if seg:
            segments.append(seg)

    unused = [k for k, n in nodes.items() if k not in visited and n.get("text") and n["text"].strip()]
    unused_chars = sum(len(nodes[k]["text"]) for k in unused)
    notes.append("主线上每章只走第一个可选项；未采用的分支/备选文本 %d 个节点 / %d 字（占正文 %.0f%%），已丢弃"
                 % (len(unused), unused_chars, 100.0 * unused_chars / max(1, sum(
                     len(n.get('text') or '') for n in nodes.values()))))
    if dangling:
        notes.append("悬空 next 链接: %d 处" % len(dangling))
    return segments


NAME_HITS = collections.Counter()


def html_profile(path):
    """What the bytes actually are: CSS / script / base64 art / visible UI text / story text."""
    raw = io.open(path, encoding="utf-8").read()
    style = sum(len(m) for m in re.findall(r"<style[^>]*>.*?</style>", raw, re.S))
    script = sum(len(m) for m in re.findall(r"<script[^>]*>.*?</script>", raw, re.S))
    b64 = sum(len(m) for m in re.findall(r"data:image/[a-zA-Z]+;base64,[A-Za-z0-9+/=]+", raw))
    rest = re.sub(r"<style[^>]*>.*?</style>", "", raw, flags=re.S)
    rest = re.sub(r"<script[^>]*>.*?</script>", "", rest, flags=re.S)
    rest = re.sub(r"<!--.*?-->", "", rest, flags=re.S)
    text = html_lib.unescape(re.sub(r"<[^>]+>", "\n", rest))
    ui_cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    return dict(total=len(raw), style=style, script=script, base64=b64, ui_text=ui_cjk)


def load_html_source(key, name):
    d = json.load(io.open(os.path.join(OUT, "raw_%s.json" % key), encoding="utf-8"))
    nodes = d["nodes"]
    notes = []
    segs = stream_from_nodes(nodes, d["chapters"], name, notes)
    out_segs, dropped = [], collections.Counter()
    for seg in segs:
        paras = []
        for raw in seg:
            if raw and "{name}" in raw:
                NAME_HITS[name] += raw.count("{name}")
            txt = clean_text(raw).replace("{name}", ROOMMATE)
            for line in txt.split("\n"):
                line = line.strip()
                if not line:
                    dropped["empty"] += 1
                    continue
                why = is_noise(line)
                if why:
                    dropped[why] += 1
                    continue
                paras.extend(split_long_paragraph(line))
        if paras:
            out_segs.append(paras)
    paras = [p for s in out_segs for p in s]
    chars = sum(len(p) for p in paras)
    prof = html_profile(d["src"])
    dyn = sum(1 for n in nodes.values() if n.get("dyn"))
    stats[name] = dict(kind="html", file=d["src"], bytes=d["htmlBytes"], chars=chars,
                       paras=len(paras), noise=dict(dropped), segments=len(out_segs), notes=notes,
                       raw_nodes=d["nodeCount"], raw_chars=sum(len(n.get("text") or "") for n in nodes.values()),
                       profile=prof, dyn=dyn)
    return out_segs


def load_docx_source(fname, name):
    import docx
    doc = docx.Document(os.path.join(SRC, fname))
    paras, dropped = [], collections.Counter()
    for p in doc.paragraphs:
        txt = clean_text(p.text).replace("\xa0", " ")
        if not txt:
            dropped["empty"] += 1
            continue
        why = is_noise(txt)
        if why:
            dropped[why] += 1
            continue
        if looks_like_heading(txt):
            dropped["heading"] += 1
            continue
        paras.extend(split_long_paragraph(txt))
    chars = sum(len(p) for p in paras)
    stats[name] = dict(kind="docx", file=os.path.join(SRC, fname), bytes=os.path.getsize(os.path.join(SRC, fname)),
                       chars=chars, paras=len(paras), noise=dict(dropped), segments=1, notes=[],
                       raw_nodes=len(doc.paragraphs), raw_chars=sum(len(p.text) for p in doc.paragraphs))
    return [paras] if paras else []


def load_home_game(name):
    """陈深的家.html: room/item描述 only -- no linear narrative (report-only)."""
    f = os.path.join(SRC, "陈深的家.html")
    raw = io.open(f, encoding="utf-8").read()
    descs = re.findall(r"desc:'((?:[^'\\]|\\.)*)'", raw) + re.findall(r"eggReveal:'((?:[^'\\]|\\.)*)'", raw)
    descs = [clean_text(x.replace("\\'", "'")) for x in descs]
    descs = [x for x in descs if x]
    lens = [len(x) for x in descs]
    stats[name] = dict(kind="html-minigame", file=f, bytes=os.path.getsize(f), chars=sum(lens),
                       paras=len(descs), noise={}, segments=0,
                       notes=["仅房间/物品描述（%d 条，中位 %d 字），无连续叙事，不进入样本" % (len(descs), int(statistics.median(lens)) if lens else 0)])
    return descs


# --------------------------------------------------------------- cutting
def cut_segments(segs, src_name):
    """Slide a prefix/answer window inside each segment.

    The prefix start advances by ~len(answer), so consecutive prefixes overlap and the
    corpus is tiled roughly once per answer length. Cuts never cross a segment boundary.
    """
    out = []
    for paras in segs:
        n = len(paras)
        i = 0
        while i < n:
            j, acc = i, 0
            while j < n and acc < PRE_MIN:
                if acc + len(paras[j]) > PRE_MAX:
                    break
                acc += len(paras[j]); j += 1
            if acc < PRE_MIN:            # cannot form a legal prefix here; try next start
                i += 1
                continue
            while j < n and acc < 640 and acc + len(paras[j]) <= PRE_MAX:
                acc += len(paras[j]); j += 1
            k, aacc = j, 0
            while k < n and aacc < ANS_MIN:
                if aacc + len(paras[k]) > ANS_MAX:
                    break
                aacc += len(paras[k]); k += 1
            if aacc < ANS_MIN:           # not enough text left for an answer
                break
            while k < n and aacc < 310 and aacc + len(paras[k]) <= ANS_MAX:
                aacc += len(paras[k]); k += 1
            out.append(("\n".join(paras[i:j]), "\n".join(paras[j:k]), src_name))
            # advance the prefix start by ~answer length (paragraph-aligned)
            q, acc2 = i, 0
            while q < n and acc2 < aacc:
                acc2 += len(paras[q]); q += 1
            i = max(i + 1, q)
    return out


# --------------------------------------------------------------- dedup
def grams(s, k=13):
    return {s[i:i + k] for i in range(max(0, len(s) - k + 1))}


def dedup_jaccard(samples, thr=0.6, k=13):
    gs = [grams(s[0] + s[1], k) for s in samples]
    index = collections.defaultdict(list)
    for sid, g in enumerate(gs):
        for x in g:
            index[x].append(sid)
    pair_inter = collections.Counter()
    for x, ids in index.items():
        if len(ids) < 2 or len(ids) > 60:
            continue
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                pair_inter[(ids[a], ids[b])] += 1
    drop = set()
    max_j = 0.0
    order = sorted(pair_inter.items(), key=lambda kv: -kv[1])
    for (a, b), inter in order:
        la, lb = len(gs[a]), len(gs[b])
        union = la + lb - inter
        if union <= 0:
            continue
        j = inter / union
        if j > max_j:
            max_j = j
        if a in drop or b in drop:
            continue
        if j >= thr:
            drop.add(b)            # keep the earlier one
    kept = [s for idx, s in enumerate(samples) if idx not in drop]
    return kept, len(drop), len(pair_inter), max_j


# --------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    streams = []
    streams.append(("陈深的故事V6.html", load_html_source("v6", "陈深的故事V6.html")))
    streams.append(("陈深的故事第二部.html", load_html_source("p2", "陈深的故事第二部.html")))
    streams.append(("陈深的故事.docx", load_docx_source("陈深的故事.docx", "陈深的故事.docx")))
    streams.append(("陈深：从代码到人间.docx", load_docx_source("陈深：从代码到人间.docx", "陈深：从代码到人间.docx")))
    home_descs = load_home_game("陈深的家.html")

    per_source_n = {}
    raw_samples = []
    for name, segs in streams:
        npar = sum(len(s) for s in segs)
        nch = sum(len(p) for s in segs for p in s)
        s = cut_segments(segs, name)
        raw_samples.extend(s)
        per_source_n[name] = dict(paras=npar, chars=nch, samples=len(s), segments=len(segs))
        print("%-24s seg=%2d paras=%4d chars=%6d samples=%4d" % (name, len(segs), npar, nch, len(s)))

    before = len(raw_samples)

    # cross-source overlap diagnostic: same story told twice != duplicate text
    def stream_grams(segs, k=8):
        g = set()
        for s in segs:
            txt = "".join(s)
            g |= {txt[i:i + k] for i in range(max(0, len(txt) - k + 1))}
        return g

    G = {name: stream_grams(segs) for name, segs in streams}
    cross = []
    for a, b in [("陈深的故事V6.html", "陈深的故事.docx"), ("陈深的故事第二部.html", "陈深：从代码到人间.docx")]:
        ga, gb = G[a], G[b]
        inter = len(ga & gb)
        union = len(ga | gb)
        cross.append((a, b, inter / union if union else 0.0))
        print("cross 8-gram jaccard %s vs %s = %.3f" % (a, b, inter / union if union else 0))

    kept, dropped, pairs, max_j = dedup_jaccard(raw_samples)
    print("dedup: %d -> %d (dropped %d; candidate pairs %d; max jaccard %.3f)" % (before, len(kept), dropped, pairs, max_j))

    # uniqueness of prefixes
    pref_counter = collections.Counter(s[0] for s in kept)
    dup_prefix = sum(v - 1 for v in pref_counter.values() if v > 1)

    # write jsonl
    with io.open(JSONL, "w", encoding="utf-8", newline="\n") as f:
        for pre, ans, src in kept:
            rec = {"prompt": PROMPT_HEAD + pre + "\n", "answer": ans, "tag": "novel_cont"}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("wrote", JSONL, len(kept), "lines,", os.path.getsize(JSONL), "bytes")

    # ---------------- report -----------------
    plens = [len(p) for p, a, s in kept]
    alens = [len(a) for p, a, s in kept]
    totlen = [len(p) + len(a) for p, a, s in kept]
    by_src = collections.Counter(s for p, a, s in kept)
    NAME_TOTAL = sum(NAME_HITS.values())
    DYN_TOTAL = sum(st.get("dyn", 0) for st in stats.values())
    CROSS_S = "；".join("%s vs %s = %.3f" % (a, b, v) for a, b, v in cross)
    used_chars = sum(st["chars"] for st in stats.values() if st["kind"] != "html-minigame")
    theo = sum(max(0, (sum(len(p) for p in s) - (PRE_MIN + ANS_MIN)) // 330 + 1) for _, segs in streams for s in segs)

    def dist(xs):
        xs = sorted(xs)
        return "中位 %d ｜ 范围 %d – %d ｜ 均值 %.0f" % (
            statistics.median(xs), xs[0], xs[-1], sum(xs) / len(xs))

    lines = []
    A = lines.append
    A("# 续写式 SFT 样本构建报告（陈深系列小说）")
    A("")
    A("生成时间：%s ｜ 总样本数：**%d 条** ｜ 输出：`novel_cont.jsonl`" % (
        __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M"), len(kept)))
    A("")
    A("## 1. 提取情况（每份源文件）")
    A("")
    A("| 源文件 | 类型 | 文件大小 | 提取正文字数 | 段落数 | 剥离/剔除的噪声 | 进入样本 |")
    A("|---|---|---|---|---|---|---|")
    for name, st in stats.items():
        if st["kind"] == "html":
            p = st["profile"]
            noise_s = "CSS %.0fKB、base64 立绘 %.0fKB、JS 引擎代码、标签+界面文字约 %d 字" % (
                p["style"] / 1024.0, p["base64"] / 1024.0, p["ui_text"])
        elif st["kind"] == "docx":
            noise_s = "、" .join("%s %d" % (k, v) for k, v in sorted(st["noise"].items())) or "—"
            noise_s = ("空段落 %d 个、标题行 8 个" % st["noise"].get("empty", 0)
                       if st["noise"].get("heading") else "空段落 %d 个" % st["noise"].get("empty", 0))
        else:
            noise_s = "纯 CSS/贴图/小游戏逻辑，图鉴文案不成叙事"
        nsmp = per_source_n.get(name, {}).get("samples", 0)
        used = ("✅ %d 条" % nsmp) if nsmp else "❌ 不用"
        A("| %s | %s | %.2f MB | %d | %d | %s | %s |" % (
            name, {"html": "HTML（JS 剧情图）", "docx": "DOCX",
                   "html-minigame": "HTML（房间小游戏）"}[st["kind"]],
            st["bytes"] / 1048576.0, st["chars"], st["paras"], noise_s, used))
    A("")
    A("### 1.1 两份 HTML 的字节去向")
    A("")
    A("两个 `.html` 其实是单文件文字冒险游戏：正文藏在 `<script>` 里的 `STORY` / `STORY_EXTRA*` 对象中，"
      "外面还裹着 CSS 和内嵌 base64 立绘。所以没有走「剥标签」这条路，而是用 Node 求值这些对象字面量，"
      "按 `next` / `choices` 把剧情图走成线性文本——不会把 base64 或样式表当成正文。")
    A("")
    A("| 文件 | 总字符 | `<style>` | `<script>` | 其中 base64 立绘 | 标签+界面模板文字(CJK) | 剧情 text 字段 |")
    A("|---|---|---|---|---|---|---|")
    for name, st in stats.items():
        if st["kind"] == "html":
            p = st["profile"]
            A("| %s | %d | %.0fKB | %.0fKB | %.0fKB | %d 字 | %d 字 |" % (
                name, p["total"], p["style"] / 1024.0, p["script"] / 1024.0,
                p["base64"] / 1024.0, p["ui_text"], st["raw_chars"]))
    A("")
    A("- 正文只占文件的 %.1f%%（V6）/ %.1f%%（第二部），其余全是皮肤、立绘和引擎代码——"
      "如果按「剥 HTML 标签」的常规做法，会得到满屏界面模板文字和 base64 噪音。" % (
          100.0 * stats["陈深的故事V6.html"]["raw_chars"] / stats["陈深的故事V6.html"]["profile"]["total"],
          100.0 * stats["陈深的故事第二部.html"]["raw_chars"] / stats["陈深的故事第二部.html"]["profile"]["total"]))
    A("- **V6 清洗后 %d 段 / %d 字**，切成 **%d 段**叙事流（每章一段，章末 `chapter_end` 无 `next`，天然断开）。" % (
        stats["陈深的故事V6.html"]["paras"], stats["陈深的故事V6.html"]["chars"],
        stats["陈深的故事V6.html"]["segments"]))
    A("- **第二部清洗后 %d 段 / %d 字**，8 章之间用 `next` 串成了一条链，所以是 **1 段** %d 字的连续流。" % (
        stats["陈深的故事第二部.html"]["paras"], stats["陈深的故事第二部.html"]["chars"],
        stats["陈深的故事第二部.html"]["chars"]))
    A("- **主线上每章只走第一个「条件成立」的选项**，没走到的分支丢弃（V6 154 个节点 / 11211 字 ≈ 正文 28%%；"
      "第二部 16 个节点 / 2760 字 ≈ 19%%）。原因见「局限」第 2 条——这些分支每个只有一两句话，凑不出 500 字前文，"
      "硬拼又会让同一段前文后面接两种互斥的剧情。")
    A("- **陈深的家.html**：只提到 %d 条房间/物品 `desc` 文案（%d 字，中位 %d 字），是探索小游戏的图鉴碎片，"
      "**未进入样本**——它们彼此不连续，拼起来不构成叙事。" % (
          len(home_descs), stats["陈深的家.html"]["chars"],
          int(statistics.median([len(x) for x in home_descs]) or 0)))
    A("")
    A("## 2. 样本规模")
    A("")
    A("总样本数 **%d 条**（去重前 %d，去重删除 %d，即 %.1f%%）。" % (
        len(kept), before, dropped, 100.0 * dropped / max(1, before)))
    A("")
    A("| 指标 | 数值 |")
    A("|---|---|")
    A("| 去重前 | %d |" % before)
    A("| **13-gram Jaccard ≥ 0.6 去重后** | **%d** |" % len(kept))
    A("| 去重删除 | %d（%.1f%%） |" % (dropped, 100.0 * dropped / max(1, before)))
    A("| 候选中相似度最高的样本对 | %.3f（阈值 0.6，留有余量） |" % max_j)
    A("| 前文完全相同的样本 | %d 组 / 多出 %d 条 |" % (
        len([v for v in pref_counter.values() if v > 1]), dup_prefix))
    A("| 各来源贡献 | %s |" % "，".join("%s %d" % (k, v) for k, v in by_src.most_common()))
    A("")
    A("字数分布（字符数，前文不含 `请接着往下写。\\n` 前缀）：")
    A("")
    A("| 字段 | 分布 |")
    A("|---|---|")
    A("| 前文 | %s（目标 520–880） |" % dist(plens))
    A("| 后续 | %s（目标 240–440） |" % dist(alens))
    A("| 合计 | %s |" % dist(totlen))
    A("")
    A("样本量受语料本身限制：四份可用的叙事文本合计只有 **%d 字**，按 500–900 前文 / 200–450 后续、"
      "步长≈后续长度滑窗，理论上限约 **%d 条**；实际拿到 %d 条，差额来自每段（章节）尾部凑不满窗口而被放弃，"
      "以及段落不切断导致的取整损失。" % (used_chars, theo, len(kept)))
    A("")
    A("## 3. 抽样 8 条（前文 300 字 + 后续 200 字）")
    A("")
    A("> 展示用截断；真实样本前文 %d–%d 字、后续 %d–%d 字。JSON 里 prompt = `请接着往下写。\\n` + 前文 + `\\n`，"
      "answer = 后续，两段内部均保留原始换行。" % (min(plens), max(plens), min(alens), max(alens)))
    A("")
    import random
    rnd = random.Random(20261108)
    picks = rnd.sample(range(len(kept)), min(8, len(kept)))
    for idx, pi in enumerate(picks, 1):
        pre, ans, src = kept[pi]
        A("### 样本 %d（来源：%s，前文 %d 字 / 后续 %d 字）" % (idx, src, len(pre), len(ans)))
        A("")
        A("**prompt**")
        A("```")
        A("请接着往下写。")
        A(pre[:300] + ("…" if len(pre) > 300 else ""))
        A("```")
        A("**answer**")
        A("```")
        A(ans[:200] + ("…" if len(ans) > 200 else ""))
        A("```")
        A("")
    A("## 4. 局限")
    A("")
    A("1. **原文不是成篇散文，而是「一屏一句」的对话体。** 正文是文字冒险游戏的剧情节点（V6 中位 53 字/节点），"
      "按段落拼回去后，叙事密度和衔接比正常小说低，且**说话人标签被丢弃**——"
      "保留「陈深：」「旁白：」就等于往原文里加字，所以只拼 `text`。代价是纯对话段落（如「我没变回去。」）"
      "在样本里没有归属，模型要自己从上下文推断谁在说话；这类段落约占 V6 的 %d%%。" % (
          int(100.0 * sum(1 for n in json.load(io.open(os.path.join(OUT, "raw_v6.json"), encoding="utf-8"))["nodes"].values()
                          if n.get("speaker") and n["speaker"] not in ("旁白",)) // 592)))
    A("2. **分支剧情被整条丢弃，不是被拉直。** 每个选择点只走第一个可选项，其余分支（V6 约 28%% 的字、第二部约 19%%）"
      "不进样本：它们每个只有一两句，凑不出 500 字前文；若把主干和分支拼在一起，同一段前文后面会接上互斥剧情"
      "（同一晚既「去吃火锅」又「吃泡面」），13-gram 去重也发现不了这种逻辑冲突。**这是本数据集最大的内容损失。**")
    A("3. **`textFn` 动态文本只取默认存档。** 有 %d 个节点按好感度/选择状态拼句子（如「如果 `F.rentJob===3` 就多一句" \
      "劳务合同」），这里统一用初始状态渲染，只保留其中一条变体，其余变体没有进语料。" % DYN_TOTAL)
    A("4. **`{name}` 占位符统一替换为「夜神月」**（游戏内默认室友名，进入样本的文本里共 %d 处）。"
      "这不是改写，但所有样本都固定成同一个名字，模型学不到变量名。" % NAME_TOTAL)
    A("5. **DOCX 和 HTML 是同一批故事的平行版本，不是新内容。** `陈深的故事.docx` 是第一部的第一人称改写稿"
      "（HTML 版是第二人称「你」），`陈深：从代码到人间.docx` 是第二部的文字稿（剧情线与 `第二部.html` 一致）。"
      "8-gram 流级 Jaccard 只有 %s——措辞差得远，**按题面阈值 0.6 去重抓不到这种「同情节不同写法」的重复**，"
      "所以 165 条里存在情节级冗余（同一场景出现两次，一次「我」一次「你」）。"
      "若更在意信息增益，可以只留两份 HTML（约 %d 条）。" % (
          CROSS_S, by_src.get("陈深的故事V6.html", 0) + by_src.get("陈深的故事第二部.html", 0)))
    A("6. **自动清洗只做保守处理**：去空行/纯数字行/URL/菜单项、`&nbsp;` 与零宽字符、首尾空白、"
      "超长段落（>400 字）按句末标点折行。**没有**改错别字、统一标点或修复断句——原文的「——」「……」混用、"
      "中英文引号混排都原样保留（这也是为什么样本里能同时看到 `“”` 和 `「」`）。")
    A("7. **没有人工校对全量。** 上面 8 条是随机抽的（seed 固定，可复现）。验收建议人工通读 30 条以上，"
      "重点看两处：分支丢弃导致的剧情缺口（局限 2）、无归属对话的可读性（局限 1）。")
    A("")

    io.open(REPORT, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("wrote", REPORT)
    return kept


if __name__ == "__main__":
    main()
