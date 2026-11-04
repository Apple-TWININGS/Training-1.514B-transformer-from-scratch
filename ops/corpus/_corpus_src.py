# -*- coding: utf-8 -*-
"""**多源语料驱动**：按 中:英:码 ≈ 7:2:1 一路拉下去，无人值守、带磁盘闸、可续跑。

## 从哪来的

上一版 `_fwedu_fetch.py` 只做中文那一个源，而且**崩在第一片之后**：
    shutil.rmtree(CACHE / "datasets--" + REPO.replace(...))
`/` 和 `+` 的优先级让 `PosixPath + str` 直接 TypeError —— 一行错，整条管线停。
⇒ 这一版：
  1. 修掉那个括号 bug
  2. **泛化成多源**（中文/英文/代码/数学/维基各一个 profile）
  3. 每个源**独立产出 + 独立记账**，一个源失败不影响下一个
  4. **磁盘闸**：低于阈值就停（训练在写 checkpoint，盘不能满）
  5. 每片之后写 `_state.json` ⇒ **断电/重启自己能接着拉**

用法：
    python _corpus_src.py --profile zh   --max-files 20 --floor-gb 6
    python _corpus_src.py --profile en   --max-files 10 --floor-gb 6
    python _corpus_src.py --profile code --max-files 4  --floor-gb 6
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
T = pathlib.Path("/root/autodl-tmp")
ROOT = T / "corpus-raw"           #: 产出的正文（与分词器无关，先攒着）
CACHE = T / "_hfdl"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

#: 每个 profile = 一个源 + 怎么读它
PROFILES: dict[str, dict] = {
    "zh": dict(repo="opencsg/chinese-fineweb-edu-v2", pattern=r"^data/\d+\.parquet$",
               text="text", score="score", label="中文教育网页"),
    "en": dict(repo="HuggingFaceFW/fineweb-edu", pattern=r"sample/10BT/\d+_00000\.parquet$",
               text="text", score="score", label="英文教育网页"),
    #: ⚠️ 原来写 `^data/.+\.jsonl\.zst$` ⇒ **匹配到 0 个文件**（实测 `codeparrot/github-code`
    #:    是 parquet：`data/train-XXXXX-of-01126.parquet`，1126 个 283 MB）。
    #:    改用 `github-code-clean`（880 个 349 MB，`gated=False`，上游清过一遍）。
    "code": dict(repo="codeparrot/github-code-clean",
                 pattern=r"^data/train-\d+-of-\d+\.parquet$",
                 text="code", score=None, label="GitHub 代码（宽松许可·已清洗）"),
    "math": dict(repo="open-r1/OpenR1-Math-220k", pattern=r"\.parquet$",
                 text="problem", score=None, label="数学题"),
    "wiki-zh": dict(repo="wikimedia/wikipedia", pattern=r"^20231101\.zh/", text="text",
                    score=None, label="中文维基"),
}
MIN_CHARS = 200
MIN_CJK = 0.05          #: 中文档的中文占比下限（英文/代码档不查这条）

#: ###########################################################################
#: 2026-10-16 按**体裁**补数据新增。为什么要有这一组：
#:   实测 `corpus-65k/zh` 那 7.0B 全部来自 `chinese-fineweb-edu-v2` 一个源，
#:   体裁是「百科条目 25.6% + 未归类短碎 23% + 医疗 8.9% + 教辅 8.3% + 法律 7.9%
#:   + 新闻 7.3% + 财经 6.3%」，**小说只有 4.0%、论坛问答 0.2%**，
#:   而且文档中位长度只有 168 字（一半是 ≤168 字的碎片）。
#:   这些源就是冲着那个缺口去的，全部经 HF API 实测过规模/许可/字段。
#: ###########################################################################
PROFILES.update({
    #: 网文：9000 本 / ≈9B token / 10 个分片（每片≈3.9GB）。apache-2.0。
    "novel": dict(repo="wdndev/webnovel-chinese", pattern=r"webnovel_\d+\.jsonl$",
                  fields=["title", "chapter", "text"], score=None,
                  label="中文网文（apache-2.0，README 称≈9B token）"),
    #: THUCNews：836,075 行 / 16 个分类 jsonl。apache-2.0。缺点是只到 2011 年。
    "news": dict(repo="Tongjilibo/THUCNews", pattern=r"\.jsonl(\.gz)?$",
                 fields=["title", "content"], score=None,
                 label="中文新闻（THUCNews，apache-2.0，2004–2011）"),
    #: 过滤版中文维基（254,547 行 / 524MB / CC-BY-SA-3.0），正文字段是 completion。
    "wiki2": dict(repo="0xDing/wikipedia-cn-20230720-filtered", pattern=r"\.json$",
                  fields=["completion"], score=None, label="中文维基过滤版（CC-BY-SA-3.0）"),
    #: 古籍：corpus.jsonl 是原文（chapter+content），translate.jsonl 是文言→白话
    #: （instruction+input+output，1.92M 行）。CC0-1.0 —— 这轮许可最干净的一笔。
    "classic": dict(repo="gujilab/chinese-classical-corpus", pattern=r"^[ctp].*\.jsonl$",
                    fields=["chapter", "content", "instruction", "input", "output"],
                    score=None, label="古籍/文言↔白话（CC0-1.0）"),
    #: 知乎长回答：1,006,218 行 / 1.5GB。⚠️ license 字段是空的（知乎正文版权归用户）。
    "qa": dict(repo="wangrui6/Zhihu-KOL", pattern=r"\.parquet$",
               fields=["INSTRUCTION", "RESPONSE"], score=None,
               label="知乎长回答（⚠️license 空）"),
    #: 医疗口语体：799,743 行 / 634MB / apache-2.0，`output` 是真医嘱正文。
    #: ⚠️ 实测 `history` 在抽样 100 行里**100% 是 null** ⇒ 这一份是**纯单轮**，
    #:    带上它只是为了"有就拼"，不能指望它给出多轮。多轮靠 `dialogue`/`forum`。
    "med": dict(repo="ticoAg/Chinese-medical-dialogue", pattern=r"\.json$",
                fields=["history", "instruction", "input", "output"], score=None,
                label="医疗单轮问答（apache-2.0，history 实测全空）"),
    #: 法条：45,104 行 / 160MB / apache-2.0。量小但结构最规范。
    "law": dict(repo="twang2218/chinese-law-and-regulations", pattern=r"^data/.*\.parquet$",
                fields=["title", "content"], score=None,
                label="中文法律法规（apache-2.0）"),
    #: 数学题解：500,204 行 / 587MB / CC-BY-SA-4.0（含完整 LaTeX 解题过程）。
    "math2": dict(repo="Mxode/CMID-Chinese_Math_Instruct_Dataset", pattern=r"\.jsonl$",
                  fields=["query", "response"], score=None,
                  label="中文数学题解（CC-BY-SA-4.0）"),
    #: #######################################################################
    #: 第二轮（2026-10-16 晚）：补**对话/口语**这一格。
    #: 为什么单列一轮：第一轮把"书/新闻/题解/维基"补上了，但**对话仍然是 0.2%**，
    #: 而"模型只会端着一句话"这个病，最主要的处方就是这一格。
    #: 这一轮的每个源都**先看过字段原文**才敢用 —— 上一个候选
    #: `huatuo_consultation_qa`（32.7M 行）看着完美，`answers` 里存的却是网址。
    #: #######################################################################
    #: 多轮闲聊：base 6,850,506 行 + large 12,007,759 行，MIT。
    #: ⚠️ 原文是**分词版**（词之间带空格），必须 `unspace_cjk`；
    #: ⚠️ `thu-coai/lccc` 是空壳（3 个文件、15KB、零数据），真正的数据在 `silver/lccc`。
    "dialogue": dict(repo="silver/lccc", pattern=r"\.jsonl(\.gz|\.zst)?$",
                     fields=["dialog"], transform="unspace_cjk", score=None,
                     label="中文多轮闲聊（LCCC，MIT；⚠️原文分词版，已去词间空格）"),
    #: 论坛楼中楼多轮：11 个 jsonl.gz / 1.19GB，MIT。这是**唯一**靠谱的中文论坛口语源。
    #: ⚠️ 贴吧那两个（roycehe/Hanversion）已排除：是别的模型蒸馏出的角色扮演数据，
    #:    里面自报"我是孙笑川开发的 AI" —— 混进预训练会直接写进模型人格，
    #:    而我们现在的病之一就是"回答里冒出人名"。
    "forum": dict(repo="liwu/MNBVC", pattern=r"^forum/20230253/.*\.jsonl\.gz$",
                  fields=["主题", "回复"], transform="mnbvc_forum", score=None,
                  label="中文论坛多轮口语（MNBVC forum，MIT）"),
    #: 第二份知乎长回答（MNBVC 自取，5 片各 ~223MB，MIT）—— 字段是 `问`/`答`。
    "qa2": dict(repo="liwu/MNBVC", pattern=r"^qa/20230196/zhihu/.*\.jsonl\.gz$",
                fields=["问", "答"], score=None,
                label="知乎长回答（MNBVC qa，MIT）"),
    #: 医药百科问答：364,420 行 / 607MB / apache-2.0，`answers` 是真正文（实测 525 字均值）。
    #: ⚠️ `questions` 是**两层嵌套 list**，靠 `_flat` 递归拍平。
    "med2": dict(repo="FreedomIntelligence/huatuo_encyclopedia_qa", pattern=r"^train_datasets\.jsonl$",
                 fields=["questions", "answers"], score=None,
                 label="医药百科问答（apache-2.0）"),
    #: 医学教材/百科长文：`pretrain/` 那部分是长篇正文（apache-2.0）。
    #: ⚠️ viewer 直接 501（仓库用脚本），只能直连文件；字段名要从宽猜，靠日志里的
    #:    "一条都没留 —— 实际字段 [...]" 兜底。
    "med3": dict(repo="shibing624/medical", pattern=r"^pretrain/.*\.json$",
                 fields=["text", "content", "input", "output", "instruction", "question"],
                 score=None, label="医学教材长文（apache-2.0）"),
    #: #######################################################################
    #: 第三轮（按**行业标签**取的，2026-10-16 晚）—— 起因是一次勘察纠正：
    #:   我们那 7.0B 中文**不是"一个源、一种体裁"**，而是 8 个上游源的混合，
    #:   其中 `IndustryCorpus2` 占 36% 的字符（实测：25.42% 行 / 35.96% 字符）。
    #:   而 IndustryCorpus2 是**按 30 个行业分好类**的，行内有 `industry_type`
    #:   和 `quality_score`。我们那 26 个分片按自然比例采，所以里面的行业分布
    #:   也是自然的（教育 69GB / 医疗 49 / 法律 41 / 金融 41 最大）
    #:   —— 这正好解释了我实测出来的体裁分布（教辅+医疗+法律+财经 占 31%）。
    #: ⇒ 这一轮只取**自然比例里被压小的那几类**，用它的标签，不用我手写的词表。
    #:   ⚠️ 只取 `chinese/high`（高质量层），和 mini_qwen 的取法一致。
    #:   ⚠️ 子 repo `IndustryCorpus2_<name>` **不 gated**（主 repo 才 gated）。
    #: #######################################################################
    "ic2_lit": dict(repo="BAAI/IndustryCorpus2_literature_emotion",
                    pattern=r"^chinese/high/", fields=["text"], score="quality_score",
                    label="文学与情感（IndustryCorpus2 中文高质量）"),
    "ic2_film": dict(repo="BAAI/IndustryCorpus2_film_entertainment",
                     pattern=r"^chinese/high/", fields=["text"], score="quality_score",
                     label="影视娱乐（IndustryCorpus2 中文高质量）"),
    "ic2_tech": dict(repo="BAAI/IndustryCorpus2_technology_scientific_research",
                     pattern=r"^chinese/high/", fields=["text"], score="quality_score",
                     label="科学技术研究（IndustryCorpus2 中文高质量）"),
    "ic2_news": dict(repo="BAAI/IndustryCorpus2_news_media",
                     pattern=r"^chinese/high/", fields=["text"], score="quality_score",
                     label="新闻传媒（IndustryCorpus2 中文高质量）"),
    "ic2_code": dict(repo="BAAI/IndustryCorpus2_computer_programming_code",
                     pattern=r"^chinese/high/", fields=["text"], score="quality_score",
                     label="编程（IndustryCorpus2 中文高质量）"),
})


def free_gb() -> float:
    return shutil.disk_usage(T).free / 2 ** 30


#: 哪些 profile 属于「中文」⇒ 查中文占比。漏掉一个的后果是那一路混进整篇英文/乱码，
#: 而这种污染在 loss 曲线里看不出来，所以列成显式集合而不是靠 `kind == "zh"` 一条判断。
ZH_PROFILES = {"zh", "wiki-zh", "novel", "news", "wiki2", "classic", "qa", "med", "law",
               "math2", "dialogue", "forum", "qa2", "med2", "med3",
               "ic2_lit", "ic2_film", "ic2_tech", "ic2_news", "ic2_code"}
#: 每个 profile 的正文长度下限。
#: 为什么不能全用 200：
#:   · **对话本来就是短的** —— LCCC 一轮十来个字，多条拼起来也常不到 200 字，
#:     用 200 去卡等于把"对话"整格丢掉，而丢掉这一格正是我们要修的病。
#:   · **文言也是短的** —— 实测 `classic` 用 200 卡，0.77GB 原料只留下 **26M token**
#:     （目标的 1/10）。古籍一条几十个字才是常态，那不是低质，是体裁。
MIN_CHARS_BY_PROFILE = {"dialogue": 20, "forum": 80, "qa2": 150, "med2": 120, "classic": 80, "law": 80, "math2": 80}


def keep(text: str, kind: str) -> bool:
    t = str(text or "").strip()
    if len(t) < MIN_CHARS_BY_PROFILE.get(kind, MIN_CHARS):
        return False
    from collections import Counter
    c = Counter(t).most_common(1)[0][1] / len(t)
    if c > 0.30:                                   #: 刷屏字符
        return False
    if kind in ZH_PROFILES:
        n = sum(1 for ch in t if "\u4e00" <= ch <= "\u9fff")
        if n / len(t) < MIN_CJK:
            return False
    return True


def iter_rows(p: str):
    """按**扩展名**挑读法，统一产出「一行一个 dict」。

    为什么不在 PROFILES 里写死格式：新补的这批源格式五花八门（parquet / jsonl /
    jsonl.gz / 单个大 json），写死在表里就等于把「文件名写错」变成静默失败。
    这里按后缀自己认，认不出就抛异常 —— 异常会被 main 打出来，不会变成空语料。
    """
    low = p.lower()
    if low.endswith(".parquet"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=2048):
            d = batch.to_pydict()
            if not d:
                continue
            n = len(next(iter(d.values())))
            for i in range(n):
                yield {k: v[i] for k, v in d.items()}
        return
    if low.endswith(".jsonl.zst") or low.endswith(".jsonl.zstd"):
        with open(p, "rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as r:
            for line in r:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
        return
    if low.endswith(".gz"):
        import gzip
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
        return
    if low.endswith(".jsonl"):
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue
        return
    if low.endswith(".json"):
        raw = pathlib.Path(p).read_text(encoding="utf-8", errors="replace")
        try:
            o = json.loads(raw)
        except ValueError:
            #: ⚠️ 很多 HF 上叫 `.json` 的文件其实是 **JSONL**（一行一个对象）。
            #:    整份 `json.loads` 会抛，直接当失败就会静默产出 0 篇 —— 实测
            #:    `ticoAg/Chinese-medical-dialogue` 的 `data/train_0001_of_0001.json`
            #:    就是这样。所以这里退一步按行解析。
            ok = 0
            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                    ok += 1
                except ValueError:
                    continue
            if not ok:
                raise
            return
        if isinstance(o, list):
            yield from (x for x in o if isinstance(x, dict))
            return
        if isinstance(o, dict):
            for v in o.values():                    #: 有的 .json 其实是 {"data":[...]}
                if isinstance(v, list) and v and isinstance(v[0], dict):
                    yield from v
                    return
            yield o
            return
    raise ValueError(f"认不出格式：{p}")


def _flat(v) -> str:
    """把任意嵌套（list / dict / struct）拍平成文本。

    为什么必须递归：新补的源里嵌套很常见 —— `huatuo_encyclopedia_qa` 的
    `questions` 是 `[[...]]`（两层），MNBVC 的 `回复` 是 `list<struct>`，里面还有
    `扩展字段` 这种**字符串化的 json**。只按第一层取，会写进一堆 `{'...': ...}` 的 repr。
    """
    if isinstance(v, (list, tuple)):
        return "\n".join(x for x in (_flat(i) for i in v) if x)
    if isinstance(v, dict):
        return "\n".join(f"{a}：{_flat(b)}" for a, b in v.items() if _flat(b))
    return str(v).strip() if v is not None else ""


def join_fields(o: dict, fields: list[str]) -> str:
    """把一行里的若干字段拼成一段正文。

    拼接而不是取单一字段，是因为补的这批多数是**问答/题解格式**：
    只取 answer 会丢掉问题，模型学不到「问题→长回答」的相邻关系 ——
    而那正是我们缺的形状（实测 v17 语料里 58% 的回答 ≤15 字）。
    """
    return "\n".join(p for p in (_flat(o.get(k)) for k in fields) if p)


def unspace_cjk(s: str) -> str:
    """删掉**夹在两个中文字符之间**的空格（标点也算中文字符）。

    ⚠️ 为什么非做不可：LCCC 的原始 jsonl 是**已经分好词**的
    （实测 `"你 去 那儿 竟然 不喊 我 生气 了 ， 快点 给 我 道歉"`）。
    直接喂进去，模型会学到一个中文里根本不存在的规律 —— "词与词之间要打空格"，
    而且写作时会一直带着这个口音。
    标点也必须算进去：分词器把 `，` 也当一个词，所以 `了 ， 快点` 这样带空格。
    只删中文字符之间的空格，拉丁字母旁边的保留（英文那边本来就该有空格）。
    """
    cjk = r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]"
    return re.sub(rf"(?<={cjk})[ \t]+(?={cjk})", "", s)


def mnbvc_forum(o: dict, fields: list[str]) -> str:
    """MNBVC 论坛帖：标题 + 逐楼回复，只留**人说的话**。

    为什么不能只靠 `join_fields`：`回复` 是 `list<struct>`，每个 struct 里还有
    `楼ID` / `扩展字段`（扩展字段本身又是一个字符串化 json，装着回复人和时间）。
    照搬拼出来会掺进一堆脚手架。这里带上"谁说的"，因为多轮口语里说话人是信息。
    """
    parts: list[str] = []
    for k in ("主题", "标题", "title"):
        if o.get(k):
            parts.append(str(o[k]).strip())
    reps = o.get("回复") or o.get("posts") or []
    if isinstance(reps, list):
        for r in reps:
            if isinstance(r, dict):
                who, ext = "", r.get("扩展字段")
                if isinstance(ext, str) and ext.strip().startswith("{"):
                    try:
                        who = str(json.loads(ext).get("回复人", "") or "")
                    except ValueError:
                        who = ""
                t = str(r.get("回复") or r.get("内容") or r.get("content") or "").strip()
                if t:
                    parts.append(f"{who}：{t}" if who else t)
            elif isinstance(r, str) and r.strip():
                parts.append(r.strip())
    return "\n".join(parts)


#: profile → 拼正文的函数。签名统一是 `(行dict, 字段表) -> 文本`；不登记的走 `join_fields`。
#: **登记是显式的**：默认行为适用于"把几个字段摞起来"，而去词间空格、拆论坛脚手架
#: 都是**针对某个源的特例**；混进默认路径，下一个人会以为所有源都该那样处理。
TEXT_TRANSFORMS = {
    "unspace_cjk": lambda o, f: unspace_cjk(join_fields(o, f)),
    "mnbvc_forum": mnbvc_forum,
}


def download_guarded(repo: str, fname: str, cache: pathlib.Path,
                     stall_sec: int = 180, poll: int = 15):
    """下载一个文件；**停滞就放弃**（返回 None），让调用方跳下一个。

    ## 为什么需要它（实测三次，每次都是我人工发现并掐掉）

    hf-mirror 会 302 到 `cas-bridge.xethub.hf.co`，而**单个较大的文件会卡死在同一个位置**：

        `.incomplete` 停在 **115,343,360 字节 = 正好 110 MiB**，0 增长，一停几十分钟。
        实测：classic 的 `translate.jsonl`（卡 39 分钟）、math2 的 `train.jsonl`、
              qa2 的第 5 个 `jsonl.gz` —— 三次**字节数完全一样**。
        `HF_HUB_DISABLE_XET=1` **不解决**（镜像仍然重定向过去）。

    而 `hf_hub_download` 自带的重试对这种情况**不触发**：它不是"超时报错"，
    是"读得极慢或完全不动"。所以卡住的表现是**整条链无声地停在那里**，
    后面 8 个源全被堵着 —— 这正是它值得写进代码而不是靠盯的原因。

    ## 做法：子进程下载 + 父进程盯磁盘增长

    主线程里没法"看表"（`hf_hub_download` 是阻塞读），所以把它放进子进程，
    父进程每 `poll` 秒看一次缓存里 `.incomplete` 的总字节数；
    连续 `stall_sec` 秒不涨就 kill 子进程、返回 None。
    代价是**丢一个文件**；收益是**不会丢一整夜**。
    """
    import subprocess
    import tempfile

    fd, tmp = tempfile.mkstemp(suffix=".dl_path")
    os.close(fd)
    out = pathlib.Path(tmp)
    code = (
        "import os, sys\n"
        "os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')\n"
        "from huggingface_hub import hf_hub_download\n"
        "p = hf_hub_download(sys.argv[1], sys.argv[2], repo_type='dataset',\n"
        "                    cache_dir=sys.argv[3])\n"
        "open(sys.argv[4], 'w').write(p)\n")
    proc = subprocess.Popen([sys.executable, "-c", code, repo, fname, str(cache), str(out)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def blob_bytes() -> int:
        try:
            return sum(f.stat().st_size for f in cache.rglob("*.incomplete"))
        except OSError:
            return 0

    last, last_t = blob_bytes(), time.time()
    while proc.poll() is None:
        time.sleep(poll)
        cur = blob_bytes()
        if cur > last:
            last, last_t = cur, time.time()
        elif time.time() - last_t > stall_sec:
            proc.kill()
            print(f"  ⚠️ {fname} 停滞 {stall_sec}s（缓存停在 {cur:,} 字节）"
                  f"⇒ **放弃它、跳下一个**（别让一个文件堵住整轮）", flush=True)
            out.unlink(missing_ok=True)
            shutil.rmtree(cache, ignore_errors=True)
            return None
    if proc.returncode != 0 or not out.is_file():
        out.unlink(missing_ok=True)
        return None
    p = out.read_text(encoding="utf-8").strip()
    out.unlink(missing_ok=True)
    return p or None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, choices=sorted(PROFILES))
    ap.add_argument("--max-files", type=int, default=20)
    ap.add_argument("--floor-gb", type=float, default=6.0)
    ap.add_argument("--start", type=int, default=None)
    a = ap.parse_args()
    prof = PROFILES[a.profile]
    outdir = ROOT / a.profile
    outdir.mkdir(parents=True, exist_ok=True)
    state_p = outdir / "_state.json"
    stats_p = outdir / "_stats.jsonl"
    state = json.loads(state_p.read_text()) if state_p.exists() else {}
    start = a.start if a.start is not None else int(state.get("next", 0))

    import pyarrow.parquet as pq
    import zstandard as zstd
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.repo_info(prof["repo"], repo_type="dataset")
    rx = re.compile(prof["pattern"])
    files = sorted(s.rfilename for s in info.siblings if rx.search(s.rfilename))
    print(f"[{a.profile}] {prof['label']} {prof['repo']}：匹配 {len(files)} 个文件，"
          f"从第 {start} 个开始，最多 {a.max_files} 个，磁盘下限 {a.floor_gb} GB", flush=True)
    if not files:
        print(f"[{a.profile}] ✗ 没有匹配的文件 —— 检查 pattern：{prof['pattern']}", flush=True)
        return 2

    cs = zstd.ZstdCompressor(level=10)
    for i in range(start, min(start + a.max_files, len(files))):
        f = files[i]
        if free_gb() < a.floor_gb:
            msg = f"磁盘只剩 {free_gb():.1f} GB < {a.floor_gb} GB ⇒ 停（训练在写 checkpoint）"
            print(f"[{a.profile}] {msg}", flush=True)
            (outdir / "_STOP_DISK").write_text(msg, encoding="utf-8")
            return 0
        t0 = time.time()
        try:
            #: ⭐ 走**带停滞看门狗**的下载：hf-mirror 会 302 到 xethub，
            #:    单个较大的文件会卡死在 **115,343,360 字节 = 110 MiB**（实测三次，
            #:    字节数完全一样）。`hf_hub_download` 自带的重试对"读得极慢/完全不动"
            #:    不触发 ⇒ 表现是整条链无声地卡在那里，后面的源全被堵住。
            p = download_guarded(prof["repo"], f, CACHE)
            if p is None:
                print(f"[{a.profile}] {f} 放弃（停滞或被 kill）⇒ 跳下一个", flush=True)
                continue
        except Exception as e:                                    # noqa: BLE001
            print(f"[{a.profile}] {f} 下载失败：{type(e).__name__}: {str(e)[:70]}", flush=True)
            time.sleep(20)
            continue
        docs: list[str] = []
        seen = 0
        scores: list[float] = []
        try:
            fields = prof.get("fields") or [prof["text"]]
            xf = TEXT_TRANSFORMS.get(prof.get("transform", ""), join_fields)
            keys: set[str] = set()
            for o in iter_rows(p):
                if isinstance(o, list):
                    #: ⚠️ **裸数组**行：LCCC 的 jsonl 每行就是 `["你 去 那儿…", "道歉 ！ ！…"]`，
                    #:    不是 `{"dialog": [...]}`。老代码 `if not isinstance(o, dict): continue`
                    #:    把整片**全扔了**，而且扔得毫无声息 —— `seen=0`、`docs=[]`、
                    #:    没有异常、没有警告，只有一个 9 字节的空 zst 和一张说"0 token"的统计。
                    #:    这是这一轮最贵的一个坑：它长得跟"这个源没数据"一模一样。
                    t = _flat(o)
                    if prof.get("transform") == "unspace_cjk":
                        t = unspace_cjk(t)
                    keys.add("<裸数组>")
                elif isinstance(o, dict):
                    keys.update(o.keys())
                    t = xf(o, fields)
                else:
                    continue
                seen += 1
                if keep(t, a.profile):
                    docs.append(t)
                    if prof.get("score"):
                        try:
                            scores.append(float(o[prof["score"]]))
                        except (KeyError, TypeError, ValueError):
                            pass
            if seen == 0:
                #: ⭐ 这条是最该有的告警：**一行都没读到**和**读到了但全被过滤**
                #:    是两种完全不同的故障，而它们的产物长得一样（空 zst）。
                #:    LCCC 那次就是栽在这里：格式是裸数组，`seen` 从头到尾是 0，
                #:    日志里却只有一行"0 token"，看着像"这个源本来就没数据"。
                print(f"[{a.profile}] ✗ {f} **一行都没读到**（seen=0）—— 格式没认出来，"
                      f"不是数据的问题。先看文件头的真实结构再改 iter_rows",
                      flush=True)
            elif not docs:
                print(f"[{a.profile}] ⚠️ {f} 读到 {seen} 行但一条都没留 —— 要的字段 {fields}，"
                      f"实际字段 {sorted(keys)[:10]}（也可能是 min_chars={MIN_CHARS_BY_PROFILE.get(a.profile, MIN_CHARS)} "
                      f"卡太严）", flush=True)
        except Exception as e:                                     # noqa: BLE001
            print(f"[{a.profile}] {f} 解析失败：{type(e).__name__}: {str(e)[:70]}", flush=True)

        outp = outdir / f"part-{i:05d}.txt.zst"
        blob = ("\n\n".join(docs)).encode("utf-8")
        with outp.open("wb") as fh:
            fh.write(cs.compress(blob))
        #: ⚠️ 就是这里上一版崩的：`CACHE / "datasets--" + REPO...` ⇒ PosixPath + str
        shutil.rmtree(CACHE / ("datasets--" + prof["repo"].replace("/", "--")), ignore_errors=True)
        try:
            pathlib.Path(p).unlink()
        except OSError:
            pass
        rec = dict(profile=a.profile, file=f, seen=seen, kept=len(docs),
                   keep_pct=round(len(docs) / max(1, seen) * 100, 1),
                   text_mb=round(len(blob) / 2 ** 20, 1),
                   zst_mb=round(outp.stat().st_size / 2 ** 20, 1),
                   est_tokens_M=round(len(blob) / 1.4798 / 1e6, 1),
                   mean_score=round(sum(scores) / len(scores), 3) if scores else None,
                   sec=round(time.time() - t0, 1), free_gb=round(free_gb(), 1))
        with stats_p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        state_p.write_text(json.dumps({"next": i + 1}), encoding="utf-8")
        print(f"[{a.profile}] {f}  {len(docs):,}/{seen:,}({rec['keep_pct']}%)  "
              f"→ zst {rec['zst_mb']} MB ≈{rec['est_tokens_M']}M tokens  "
              f"{rec['sec']}s  盘剩 {rec['free_gb']} GB", flush=True)
    print(f"[{a.profile}] 本轮跑完（下一片从 {min(start + a.max_files, len(files))} 开始）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
