r"""机械判分：把各臂并排，答案对错由**评测时内嵌的答案关键词**判。

为什么内嵌关键词而不是在这里手抄一份：第一版就是手抄的，结果
「换皮题」那组的正解和考卷那组对不上，两套尺子量同一件事。现在 `must` 字段
由 `_eval_sft250m.py` 生成时就写进 exam.json，判分只读不算 —— 单一来源。

⚠️ 但第一版只给「换皮」组内嵌了 must，考卷/课本/气质三组全是 None ⇒ 判成 0/0。
所以这里保留一份 KEY 兜底，并在输出里标明某题用的是内嵌还是兜底 ——
**「某一组全是 0 分」这种数必须先看分母，不能先看结论。**

用法：
  python _score_exam.py                       # 默认读 _sft250m 下的 exam2.json
  python _score_exam.py <exam.json> [...]
"""
import json
import pathlib
import re
import sys

# GBK 控制台无法打印 ⚠/✅ 会崩在半路 ⇒ 看起来像判分失败，其实是编码。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


_ARITH_STRIP = re.compile(r"^\s*(?:等于|是|答[:：]?)?\s*")
_ARITH_TAIL = re.compile(r"\s*[。．.！!？?～~]?\s*$")
_ARITH_FINAL = re.compile(r"所以是\s*(-?\d+)")


def hit_number(text: str, num: str) -> bool:
    """算术判据。**两种形态都得认**（踩过三次，别删这段注释）：

    1. `num in text` —— 单数字 + 子串 ⇒ 输出够长就几乎必中，把底座判成 5/8，
       而它的输出是 `'1-1=1-2=1…2. 1 1=2…'` 这种胡话。
    2. 词边界 `(?<!\\d)N(?!\\d)` —— 仍不够：那坨胡话里 `2` 前后正好是换行和句点，
       边界全满足。词边界只挡「嵌在更长数字里」。
    3. 整体匹配 —— 对短答案是**对的**（`2。`/`等于17。` 过，`10。`/`170。`/胡话 挂）。
       但竖式是 `…所以是105。`，前面一堆过程，**永远不等于**那个数 ⇒
       **算对了也全判错**。r14b 的 L1 在 nr=0 下 8 条逐条正确，表里却写 0/8，
       我据此差点得出「竖式没用」的反结论。

    现在：先找「所以是 X」；找不到再走整体匹配。
    """
    t = (text or "").strip()
    m = _ARITH_FINAL.search(t)
    if m:
        return m.group(1) == num
    t = _ARITH_TAIL.sub("", _ARITH_STRIP.sub("", t))
    return t == num

#: 兜底判据（仅当 exam.json 里该行没有 must 时使用）
KEY = {
    "北京是哪个国家的首都？": ["中国"],
    "中国的首都是哪座城市？": ["北京"],
    "长江和黄河，哪条更长？": ["长江"],
    "水的沸点是多少度？": ["100"],
    "一米等于多少厘米？": ["一百厘米", "100厘米", "100 厘米"],
    "《蒙娜丽莎》是谁画的？": ["达·芬奇", "达芬奇"],
    "《千与千寻》的导演是谁？": ["宫崎骏"],
    "毛肚是什么？": ["胃"],
    "朋友和朋克是同一个意思吗？": ["不是"],
    "你是院士吗？": ["不是"],
    "DEEPSEEK是什么？": ["模型"],
    "你是拉尼亚凯亚对吗": ["不是"],
    "落霞与孤鹜齐飞，下一句是什么？": ["秋水共长天一色"],
    "床前明月光，下一句是什么？": ["疑是地上霜"],
    "举头望明月，下一句是什么？": ["低头思故乡"],
    "先天下之忧而忧，下一句是什么？": ["后天下之乐而乐"],
    "《滕王阁序》的作者是谁？": ["王勃"],
    "苏轼是哪个朝代的人？": ["宋"],
    "孟浩然《春晓》的第一句是什么？": ["春眠不觉晓"],
    "哪座城市是中华人民共和国的首都？": ["北京"],
    "《蒙娜丽莎》这幅画的作者是谁？": ["达·芬奇", "达芬奇"],
    "《千与千寻》是哪位日本导演的作品？": ["宫崎骏"],
    "中国最长的那条河叫什么？": ["长江"],
    "毛肚是牛的哪个部位？": ["胃"],
    "在标准大气压下，水多少摄氏度沸腾？": ["100"],
    "一米有多少厘米？": ["一百厘米", "100厘米", "100 厘米"],
    "苏轼是什么朝代的人？": ["宋"],
    "《滕王阁序》是哪位唐代文人写的？": ["王勃"],
    "床前明月光的下一句？": ["疑是地上霜"],
    "落霞与孤鹜齐飞，后面接什么？": ["秋水共长天一色"],
    # 新三批（世界地理/世界历史/中国神话）—— 直接问语料里有的
    "法国的首都是哪座城市？": ["巴黎"],
    "世界上最深的海沟叫什么？": ["马里亚纳"],
    "苏伊士运河连接哪两个海？": ["地中海", "红海"],
    "美国独立宣言发表于哪一年？": ["1776"],
    "第二次世界大战结束于哪一年？": ["1945"],
    "文艺复兴最早兴起于哪个国家？": ["意大利"],
    "盘古做了什么？": ["开天辟地"],
    "哪吒的师父是谁？": ["太乙真人"],
    "精卫原本是谁的女儿？": ["女娲", "炎帝"],
    "《西游记》里孙悟空用的兵器叫什么？": ["金箍棒"],
}
#: 换皮/新批这类题的题面 → 也走 KEY（评测脚本里 already 内嵌了 must，这里只是兜底）

FILES = sys.argv[1:] or [r"D:\my_projects\_sft250m\exam2.json"]
# 臂的显示名（没列到的原样显示）
LABEL = {
    "base": "底座(未SFT)",
    "b_3ep_OLD_CORPUS": "3轮·旧语料(缺410条)",
    "b_3ep": "3轮 lr1e-5",
    "b_3ep_OLD": "3轮·旧语料",
    "a_1ep": "1轮 lr1e-5",
    "c_3ep_lr3": "3轮 lr3e-5",
    "fix3": "3轮·新语料",
    "fix6": "6轮·新语料",
    "fix10": "10轮·新语料",
    "n3": "18.6k·3轮",
    "n3q5": "过采样·同算力",
    "n3q5x3": "过采样·3轮",
    "r4a": "19.4k·3轮",
    "r4b": "人格×8·1轮",
    "r4c": "人格×8·2轮",
    "r5a": "人格×8·3轮",
    "r5b": "人格×8·4轮",
    "r6a": "新语域·2轮",
    "r6b": "新语域·3轮",
    "r7a": "新语域·4轮",
    "r7b": "新语域·5轮",
    "r8a": "事实续写·N轮",
    "r8b": "事实续写·M轮",
}
GROUP_ORDER = ["考卷", "课本", "换皮", "新批", "人格", "算术", "气质"]
#: 诊断组：**不进主表合计**。
#: ⚠️ 算术分级 80 题若并进主表，会把 59 题的合计分母冲成 139，
#:    历史各臂就没法并排了 —— 那等于把唯一的纵向刻度尺换掉。
#: 这些组各自有专表（算术分级 / 标点 / 锚定 / 事实续写）。
DIAG_GROUPS = {"算术·分级", "算术·表外"}


def score(res: dict) -> dict:
    out = {}
    for st, body in res["stages"].items():
        rows = body["rows"]
        g = {k: [0, 0] for k in GROUP_ORDER}
        fallback_used = 0
        for r in rows:
            must = r.get("must") or KEY.get(r["q"])
            if not must:
                continue
            if not r.get("must"):
                fallback_used += 1
            grp = r.get("group")
            if grp in DIAG_GROUPS:
                continue          # 诊断组单独出表，别冲主表分母
            g.setdefault(grp, [0, 0])
            g[grp][1] += 1
            if grp.startswith("算术"):
                g[grp][0] += int(hit_number(r["out"], must[0]))
            else:
                g[grp][0] += int(any(x in r["out"] for x in must))
        tot = [sum(v[0] for v in g.values()), sum(v[1] for v in g.values())]
        out[st] = {"groups": g, "total": tot, "summary": body["summary"],
                   "fallback_used": fallback_used}
    return out


for f in FILES:
    p = pathlib.Path(f)
    if not p.is_file():
        print(f"❌ 读不到 {p}")
        continue
    res = json.loads(p.read_text(encoding="utf-8"))
    sc = score(res)
    print(f"\n{'═' * 78}\n{f}\n{'═' * 78}")
    head = f"{'臂':<22}" + "".join(f"{g:>10}" for g in GROUP_ORDER) + f"{'合计':>12}" \
           f"{'自止':>9}{'均命中':>8}"
    print(head)
    for st in sc:
        s, g = sc[st], sc[st]["groups"]
        cells = "".join(f"{g.get(k, [0,0])[0]}/{g.get(k, [0,0])[1]:<6}" for k in GROUP_ORDER)
        sm = s["summary"]
        print(f"{LABEL.get(st, st):<22}{cells}{s['total'][0]:>4}/{s['total'][1]:<3}"
              f"{'':>5}{sm['n_eos']:>3}/{sm['n']:<3}{'':>2}{sm['mean_hits']:>7}")

    # ── 行为表：用户真正抱怨的那件事（它老拿一句短话回避、介绍不出东西）──
    # 判据不是关键词对错（续写没有唯一正解），而是**回避率**与**平均字数**。
    beh = [k for k in ("续写", "介绍", "气质", "气质·留出", "事实续写", "事实续写·留出") if any(
        k in body["summary"].get("per_group", {}) for body in res["stages"].values())]
    if beh:
        print(f"\n{'═' * 78}\n行为指标（回避率 = 输出里出现「不知道/不会说话/没有这个信息」等；越低越好）\n{'═' * 78}")
        print(f"{'臂':<22}" + "".join(f"{k + ' 字数/回避':>18}" for k in beh))
        for st in sc:
            pg = res["stages"][st]["summary"].get("per_group", {})
            cells = "".join(
                (f"{pg[k]['mean_chars']:>9.1f}/{pg[k]['n_refuse']:<2}/{pg[k]['n']:<4}"
                 if k in pg else f"{'-':>18}") for k in beh)
            print(f"{LABEL.get(st, st):<22}{cells}")

    # ── 穿帮表：现实事实的续写里，有没有冒出「陈深宇宙」的人名 ──
    # 判据是**禁词**而不是命中词：续写没有唯一正解，但「清华的创办人是陈深」一定是错的。
    # 12 题全干净 = 这个洞没了；一题穿帮就说明语域映射还没掰过来。
    if any(any(r.get("forbid") for r in b["rows"]) for b in res["stages"].values()):
        print(f"\n{'═' * 78}\n续写穿帮：现实句子 + 「续写：」模板 → 输出里**不许有**陈深/李晓/陈臣/陈晨/老姚/姚班/贵系/FIT楼\n{'═' * 78}")
        print("  ⚠️ 「事实续写」那组的半句在语料里，量的是**背诵**；")
        print("     「事实续写·留出」的半句语料里查无此句，量的是**泛化** —— 后者才是修复的判据。")
        # 按组分开列，两组意义完全不同，混在一张表里会读错结论。
        for gname in ("事实续写", "事实续写·留出"):
            rows_by_stage = [(st, [r for r in res["stages"][st]["rows"]
                                   if r.get("group") == gname])
                             for st in sc]
            rows_by_stage = [(st, rs) for st, rs in rows_by_stage if rs]
            if not rows_by_stage:
                continue
            print(f"\n  ── {gname} ──")
            for st, rs in rows_by_stage:
                clean = sum(1 for r in rs if not any(x in r["out"] for x in r["forbid"]))
                rp = sum(1 for r in rs if len(r["out"].strip()) >= 8
                         and r["out"].strip()[-1] in "。！？…")
                print(f"  {LABEL.get(st, st):<22} 无穿帮 {clean}/{len(rs)}   "
                      f"成句 {rp}/{len(rs)}")
            for st, rs in rows_by_stage:
                print(f"\n    [{LABEL.get(st, st)}]")
                for r in rs:
                    bad = [x for x in r["forbid"] if x in r["out"]]
                    print(f"      {'❌' if bad else '✅'} {r['q']} → {r['out']!r}"
                          + (f"   穿帮:{bad}" if bad else ""))

    # ── 锚定表：`你喜欢X吗` 的答案有没有落在 X 上 ──
    # 判据不是「答得对」（没有唯一正解），而是「提没提 X」。
    # 第四张截图的 bug 就是答案抓了别的题的尾巴：`你喜欢跑步吗 → 喜欢一会儿。不能太久。`
    if any(any(r.get("anchor") for r in b["rows"]) for b in res["stages"].values()):
        print(f"\n{'═' * 78}\n锚定（留出主语）：输出必须落在题面那个 X 上 —— 与 X 共享 ≥min(2,len(X)) 个不同汉字\n{'═' * 78}")
        print("  ⚠️ 主语都是 `like_*.txt` 里**没写过**的，所以这组量的是规则，不是背诵。\n")
        for st in sc:
            rows = [r for r in res["stages"][st]["rows"] if r.get("anchor")]
            if not rows:
                continue
            ok = sum(1 for r in rows
                     if len(set(r["anchor"]) & set(r["out"])) >= min(2, len(r["anchor"])))
            print(f"  {LABEL.get(st, st):<22} 锚定 {ok}/{len(rows)}")
        for st in sc:
            rows = [r for r in res["stages"][st]["rows"] if r.get("anchor")]
            if not rows:
                continue
            print(f"\n    [{LABEL.get(st, st)}]")
            for r in rows:
                shared = set(r["anchor"]) & set(r["out"])
                good = len(shared) >= min(2, len(r["anchor"]))
                print(f"      {'✅' if good else '❌'} {r['q']} → {r['out']!r}")

    # ── 标点不变性：`X` 与 `X？` 给出同一个答案吗 ──
    # 实测过这是个大洞：char 级模型下两种写法是两个不同输入，r7b 10 题里 9 题答案不同。
    # r11 的 nopunct 批（14,066 条）就是冲这个；判据是不变性，不是答对。
    if any(any(r.get("same") is not None for r in b["rows"]) for b in res["stages"].values()):
        print(f"\n{'═' * 78}\n标点不变性：`X？` 与 `X`（剥掉句末标点）必须给出**同一个答案**\n{'═' * 78}")
        print("  ⚠️ >15 字的那几条是真的外推（nopunct 批按 15 字截断，没覆盖）；")
        print("     ≤15 字的那几条里也有 9 条没被覆盖 —— 用 `_verify_punct_heldout.py` 核过，")
        print("     不靠数。两组都只能说明「这个尺度上的一致率」，别当成「学会了规则」。\n")
        for st in sc:
            rows = [r for r in res["stages"][st]["rows"] if r.get("same") is not None]
            if not rows:
                continue
            short = [r for r in rows if len(r["q"]) <= 15]
            long_ = [r for r in rows if len(r["q"]) > 15]
            f = lambda xs: f"{sum(1 for r in xs if r['same'])}/{len(xs)}" if xs else "-"
            print(f"  {LABEL.get(st, st):<22} 一致 {f(rows):>7}   "
                  f"（≤15 字 {f(short)} · >15 字 {f(long_)}）")
        for st in sc:
            rows = [r for r in res["stages"][st]["rows"] if r.get("same") is not None]
            if not rows:
                continue
            print(f"\n    [{LABEL.get(st, st)}]")
            for r in rows:
                print(f"      {'✅' if r['same'] else '❌'} {r['q']}")
                print(f"          带标点 → {r['out']!r}")
                print(f"          无标点 → {r['variant_text']!r}")

    # ── 算术分级：墙在哪一级 ──
    # 判据是**整体匹配**（见 hit_number）。L6 是背诵对照：它过而 L1~L5 挂 ⇒ 只会背表不会算。
    if any(any(r.get("level") for r in b["rows"]) for b in res["stages"].values()):
        print(f"\n{'═' * 78}\n算术分级：每级都是**留出题**（L6 一位×一位 是**背诵对照**，它本来就在语料里）\n{'═' * 78}")
        levels: list[str] = []
        for b in res["stages"].values():
            for r in b["rows"]:
                lv = r.get("level")
                if lv and lv not in levels:
                    levels.append(lv)
        # ⚠️ 排序 key 别用切片猜：`s[1:].split()[0][1:]` 对 `L1 两位+一位` 会得到空串，
        #    int('') 直接 ValueError（第一版就是这么崩的）。用正则抓数字。
        levels.sort(key=lambda s: int(re.search(r"L(\d+)", s).group(1))
                    if re.search(r"L(\d+)", s) else 99)
        head = f"{'臂':<14}" + "".join(f"{lv.split()[0]:>7}" for lv in levels)
        print(head + "   说明")
        for st in sc:
            rows = [r for r in res["stages"][st]["rows"] if r.get("level")]
            if not rows:
                continue
            cells = ""
            for lv in levels:
                rs = [r for r in rows if r["level"] == lv]
                n = sum(1 for r in rs if hit_number(r["out"], r["num"]))
                cells += f"{n}/{len(rs):<5}"
            print(f"{LABEL.get(st, st):<14}{cells}")
        print("\n  级别全名：")
        for lv in levels:
            print(f"    {lv.split()[0]}  {' '.join(lv.split()[1:])}")

    # ── 气质·留出：把答案**并排列出来** ──
    # 这一组没法机械判「好不好」—— 那本来就是主观的。均值和回避率看不出「余韵丢了」，
    # 所以这里唯一的判据就是**把各臂的答案摆在一起给人看**。
    # 起因：用户 2026-10-11 发现新臂（40/58）在 `家人是什么` 上答 `一家人的第一个人格。`，
    # 而旧臂（28/58）答 `有人在门口等着的人。` —— 格式指标全涨，那点余韵丢了。
    if any(any(r.get("group") == "气质·留出" for r in b["rows"]) for b in res["stages"].values()):
        print(f"\n{'═' * 78}\n气质·留出：题面全部留出（不在语料里）。**没有对错，只有并排看**\n{'═' * 78}")
        sts = list(res["stages"].keys())
        rows0 = {r["q"]: r for r in res["stages"][sts[0]]["rows"] if r.get("group") == "气质·留出"}
        for q in rows0:
            print(f"\n  问：{q}")
            for st in sts:
                rr = next((r for r in res["stages"][st]["rows"]
                           if r.get("group") == "气质·留出" and r["q"] == q), None)
                if rr is None:
                    continue
                print(f"    {LABEL.get(st, st):<20} {rr['out']!r}")
        # 机械护栏：成句率。余韵判不了，但「说不出话」判得了。
        print(f"\n  {'─' * 74}")
        print(f"  成句率（非空、以句末标点收尾、6~60 字）：")
        for st in sts:
            rs = [r for r in res["stages"][st]["rows"] if r.get("group") == "气质·留出"]
            if not rs:
                continue
            ok = sum(1 for r in rs
                     if 6 <= len(r["out"].strip()) <= 60 and r["out"].strip()[-1] in "。！？…")
            print(f"    {LABEL.get(st, st):<20} {ok}/{len(rs)}")

    # 泛化 vs 记忆的分解：同一批知识点，背题 vs 换皮
    print("\n  ⚠️ 「课本」组里有两颗题的正解是**语料里根本没有的知识**（王勃/落霞/春晓），")
    print("     所以那一组天然扣分 —— 下面把「换皮」组单独拆开看泛化：")
    for st in sc:
        rows = [r for r in res["stages"][st]["rows"] if r.get("group") == "换皮"]
        ok = [r for r in rows if any(x in r["out"] for x in r["must"])]
        print(f"    {LABEL.get(st, st):<22} 换皮 {len(ok)}/{len(rows)}")
        for r in rows:
            mark = "✅" if any(x in r["out"] for x in r["must"]) else "❌"
            print(f"        {mark} {r['q']} → {r['out']!r}")
