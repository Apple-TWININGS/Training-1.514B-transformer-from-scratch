"""``data/sources.py`` — 语料来源登记表与获取器

这套东西存在的唯一理由：**让「这篇论文的主实验能不能被别人复现」变成一个代码问题，
而不是靠人记得。**

两条判据，含义不同，不要混用
----------------------------
==================  ==========================================  ==========================
判据                 含义                                        决定什么
==================  ==========================================  ==========================
``obtainable``       第三方能否用**同一脚本 + 固定 commit/URL**   **能否进主语料**
                     拿到**同一份内容**
``redistributable``  我们能否直接再发布文本本身                    能否把语料打包上传
==================  ==========================================  ==========================

**主语料只要求 obtainable，不要求 redistributable** —— 拿不到的内容不能当主语料，
但拿得到却不许再发布的内容（如公开 GitHub 上的课程资料）可以用，只要发布
「获取脚本 + commit pin」而不是文本本身。

反之，私有内容（自有专栏、课程平台派生、商业书籍、本地扫描件）**obtainable=False**，
一律只能进 ``panel``：用于域切片分析，不作为任何 headline 结论的数据基础。

分层
----
``main``   可进预训练主语料（要求 obtainable=True）
``panel``  仅作辅助域 / 评测域（不满足 obtainable）

用法::

    from data.sources import get, documents, REGISTRY

    spec = get("gutendex-zh")
    for text in documents("gutendex-zh", limit=50):
        ...

    # 强制检查：把不可获取的来源丢进 main 会直接报错
    assert_main_tier(["gutendex-zh", "wikisource-zh"])          # OK
    assert_main_tier(["bilibili-column"])                        # raises

依赖：本模块的抓取器会惰性导入所需库，缺失时给出明确安装提示；
登记表与分层检查**不依赖任何第三方库**，可离线测试。
"""

from __future__ import annotations

import html as htmlmod
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

__all__ = [
    "SourceSpec",
    "REGISTRY",
    "TierError",
    "assert_main_tier",
    "documents",
    "get",
    "main_sources",
    "panel_sources",
    "summarize",
]

UA = {
    "User-Agent": "dsh-corpus/0.1 (academic research; respectful crawl)",
    "Accept": "*/*",
}


class TierError(RuntimeError):
    """把不可获取的来源放进主语料时抛出。"""


@dataclass
class SourceSpec:
    key: str
    name: str
    license: str
    obtainable: bool
    redistributable: bool
    note: str = ""
    homepage: str = ""
    requires: str = ""          # 额外依赖或凭据
    fetcher: Callable | None = field(default=None, repr=False)

    @property
    def tier(self) -> str:
        return "main" if self.obtainable else "panel"


# ---------------------------------------------------------------------------
# 登记表
# ---------------------------------------------------------------------------
REGISTRY: dict[str, SourceSpec] = {}


def _register(spec: SourceSpec) -> SourceSpec:
    REGISTRY[spec.key] = spec
    return spec


# ===== 可获取：可进主语料 =====
_register(
    SourceSpec(
        key="gutendex-zh",
        name="Project Gutenberg 中文公版书",
        license="Public Domain（Gutenberg 条款）",
        obtainable=True,
        redistributable=True,
        note="444 部中文公版书；含古典名著、诗词集。书名/作者可枚举，适合做「名著」域。",
        homepage="https://www.gutenberg.org/",
        fetcher=lambda **kw: gutendex_zh(**kw),
    )
)

_register(
    SourceSpec(
        key="wikisource-zh",
        name="维基文库（中文）",
        license="CC BY-SA 4.0 / 公版",
        obtainable=True,
        redistributable=True,
        note="四库全书等古籍与现代公版文献；有 MediaWiki API，可按分类批量导出。",
        homepage="https://zh.wikisource.org/",
        fetcher=lambda **kw: wikisource_category(**kw),
    )
)

_register(
    SourceSpec(
        key="d2l-zh",
        name="动手学深度学习（中文版）",
        license="CC BY-SA 4.0",
        obtainable=True,
        redistributable=True,
        note="质量高、术语规范的中文 ML/DL 教材；开源仓库可直接拉取。"
             "适合做「机器学习/深度学习」域。",
        homepage="https://github.com/d2l-ai/d2l-zh",
        fetcher=lambda **kw: d2l_zh(**kw),
    )
)

_register(
    SourceSpec(
        key="thu-course-repo",
        name="清华计算机系课程公开仓库（REKCARC-TSC-UHT）",
        license="逐文件不同 —— 不可整体再发布",
        obtainable=True,
        redistributable=False,
        note="公开 GitHub 仓库，含贵系课程笔记/作业/资料。"
             "**obtainable 但不可再分发**：论文发布获取脚本 + commit pin，不发布文本。",
        homepage="https://github.com/PKUanonym/REKCARC-TSC-UHT",
        fetcher=lambda **kw: github_repo_text("PKUanonym/REKCARC-TSC-UHT", **kw),
    )
)

_register(
    SourceSpec(
        key="openstax",
        name="OpenStax 开放教科书",
        license="CC BY 4.0",
        obtainable=True,
        redistributable=True,
        note="**英文**物理/天文等开放教科书。中文学术语料不足时可作为跨语言对照，"
             "但不要混入中文主语料，否则污染语言统计。",
        homepage="https://openstax.org/",
        requires="英文内容",
    )
)

_register(
    SourceSpec(
        key="wikipedia-zh-dump",
        name="中文维基百科（HF 全量 dump，流式）",
        license="CC BY-SA 4.0",
        obtainable=True,
        redistributable=True,
        note="经 ``datasets`` 流式读取 ``wikimedia/wikipedia`` 的 zh 全量 dump。"
             "**建批量语料请用这个，不要用 wikipedia-zh（API 逐页抓）** —— "
             "API 路径受速率限制（实测 429），dump 可以持续吞吐。"
             "现代汉语说明文，体裁统一，适合做 pilot 与主语料。",
        homepage="https://huggingface.co/datasets/wikimedia/wikipedia",
        requires="datasets（pip install datasets）",
        fetcher=lambda **kw: hf_stream(**kw),
    )
)

_register(
    SourceSpec(
        key="mnbvc",
        name="MNBVC 中文多域语料（法律/金融/政务/代码/书籍/维基/新闻/论文/数学）",
        license="数据集卡片声明 MIT（底层文本为混合来源，见 note）",
        obtainable=True,
        # ⚠️ **不标可再分发**：数据集卡片声明 MIT，但它聚合的是抓取来的混合来源
        # （判决文书、公司年报、GitHub 代码、新闻……）。«聚合体声明 MIT» 不等于
        # 底层每一篇都可再分发。我们只从 HF 取用、不自行转发 —— 这既诚实也更安全。
        redistributable=False,
        note="**中文多域语料里少见的按域分目录的一份**，本机实测六个目标域全覆盖："
             "``law/ finance(co_ann_report)/ gov/ code/ book/ wiki/ news/ "
             "academic_paper(arxiv)/ math/``，另有 medical/patent/qa/forum 等。"
             "好处之一是本地已带**去重与质量标注**（文件级 `是否重复文件`、"
             "段落级 `是否重复`/`是否跨文件重复`/`md5`、`低质量段落数`），"
             "用它自己的标注比自己重做去重可靠。"
             "**注意网关**：本机实测 zh.wikisource.org / zh.wikipedia.org / github.com "
             "全部不通，只有 hf-mirror.com 可达 —— 所以登记表里那些走 MediaWiki API "
             "或 clone GitHub 的来源在这儿都拿不到，MNBVC 是唯一可行的多域路径。",
        homepage="https://huggingface.co/datasets/liwu/MNBVC",
        requires="网络可达 hf-mirror.com；抽取见 data/mnbvc.py（两步：先下切片，再抽文本）",
        # 抽取是离线两步走（下载与解析分离），因此不挂 fetcher。
        # 直接调用会得到一句明确的 NotImplementedError，指向 data/mnbvc.py。
        fetcher=None,
    )
)

_register(
    SourceSpec(
        key="china-textbook-2021",
        name="教育部审定中小学教科书 PDF 合集（RainPPR/china-textbook-2021-hf）",
        # ⚠️ 版权归各出版机构（人民教育出版社等）。上游仓库**没有**给出开放许可，
        # README 原话是「仅供个人学习、研究使用，请勿用于商业用途」。
        license="课本版权归各出版机构所有 —— 无开放许可，不可再发布",
        obtainable=True,
        # 判据见本模块开头：主语料只要求 obtainable。拿得到 ≠ 能转发。
        redistributable=False,
        note="小学/初中/高中 × 全学科 × 多出版社的**带真文本层** PDF（无需 OCR）。"
             "本机实测：全库 1250 本 / 26.5 GB；按「优先统编版/人教版」挑出的 "
             "173 本 / 3.12 GB 覆盖 11 个学科。抽文本见 ``data/k12.py``（两步："
             "``extract`` PDF→逐页 jsonl，``build`` → ``corpus/k12-mix``）。"
             "域价值：中文散文 + 英文单词 + 数学公式/希腊字母 + 阿拉伯数字**同篇混排**，"
             "是 wiki（纯中文散文）与代码（ASCII 为主）都不覆盖的第三种文本。"
             "⚠️ 与 C-Eval / CMMLU 的重叠必须机械校验 —— 教材是考题的近亲来源，"
             "构建时已做 12 字片段过滤，见 research/results/k12-*.json。",
        homepage="https://huggingface.co/datasets/RainPPR/china-textbook-2021-hf",
        requires="网络可达 hf-mirror.com；pymupdf（抽文本）；抽取见 data/k12.py",
        fetcher=None,
    )
)

_register(
    SourceSpec(
        key="wikipedia-zh",
        name="中文维基百科（搜索式，MediaWiki API）",
        license="CC BY-SA 4.0",
        obtainable=True,
        redistributable=True,
        note="按关键词搜索抓取，适合**定向取样**（如某个领域的一批条目）；"
             "批量建语料请改用 wikipedia-zh-dump。"
             "**默认用搜索而非分类**：实测中文维基分类结构不可靠（Category:物理学 返回"
             "「植物賦能種植」，Category:机器学习 返回围棋软件）；搜索命中数才反映真实规模。",
        homepage="https://zh.wikipedia.org/",
        fetcher=lambda query=None, **kw: mediawiki_search(
            api="https://zh.wikipedia.org/w/api.php",
            query=query or "化学",
            **kw,
        ),
    )
)

# ----- 维基文库：分类结构明确，适合按分类整批导出 -----
_WS = "https://zh.wikisource.org/w/api.php"

_register(
    SourceSpec(
        key="wikisource-history",
        name="维基文库：二十四史 + 资治通鉴",
        license="公版",
        obtainable=True,
        redistributable=True,
        note="**本批里质量最高、规模最大的中文语料之一**。文言史书，生僻字密度高，"
             "是本项目「字符组合性」假设的理想极端域。\n"
             "  • 资治通鑑：Category:資治通鑑 的 294 条**就是各卷正文**，直接可用 → "
             "documents('wikisource-history', category='Category:資治通鑑')\n"
             "  • 二十四史：Category:二十四史 的 24 条**只是目录页**，正文在各分卷子页 → "
             "用 wikisource_prefix(prefix='魏書/') 之类的子页遍历\n"
             "  • 已实测可用前缀：魏書/、史記/、漢書/、明史/",
        homepage="https://zh.wikisource.org/wiki/二十四史",
        fetcher=lambda category=None, **kw: mediawiki_category(
            api=_WS, category=category or "Category:資治通鑑", **kw
        ),
    )
)

_register(
    SourceSpec(
        key="wikisource-poetry",
        name="维基文库：诗词曲（公版「歌词」）",
        license="公版",
        obtainable=True,
        redistributable=True,
        note="诗经、乐府、唐诗、宋词、元曲本质就是歌词，且**全部公版**，"
             "是现代歌词的合法替代。实测：全唐詩 428 条、古詩 465 条、宋詞 177 条、元曲 11 条。"
             "⚠️ 现代歌词**受著作权保护，不可用** —— 见 modern-lyrics 条目。",
        homepage="https://zh.wikisource.org/wiki/全唐詩",
        fetcher=lambda category=None, **kw: mediawiki_category(
            api=_WS, category=category or "Category:全唐詩", **kw
        ),
    )
)

_register(
    SourceSpec(
        key="wikisource-art",
        name="维基文库：历代画论（美术）",
        license="公版",
        obtainable=True,
        redistributable=True,
        note="古畫品錄、圖畫見聞誌、四友齋畫論等，实测 Category:畫論 有 18 条。"
             "规模小但体裁独特（评论性文言），可作美术域的理论文本；"
             "广度需靠 wikipedia-zh 的绘画条目补。",
        homepage="https://zh.wikisource.org/wiki/Category:畫論",
        fetcher=lambda category=None, **kw: mediawiki_category(
            api=_WS, category=category or "Category:畫論", **kw
        ),
    )
)

_register(
    SourceSpec(
        key="wikisource-law",
        name="维基文库：中国法律法规（简体）",
        license="不受著作权保护（《著作权法》第五条）",
        obtainable=True,
        redistributable=True,
        note="法律、法规及具有立法/行政/司法性质的文件**不受著作权保护**，可自由使用与分发。"
             "实测维基文库有简体全文（民法典、刑法、宪法等）。"
             "域价值高：极端正式、术语复用率极高，与小说/口语形成强对照。",
        homepage="https://zh.wikisource.org/wiki/中华人民共和国民法典",
        fetcher=lambda query=None, **kw: mediawiki_search(
            api=_WS, query=query or "中华人民共和国法律", **kw
        ),
    )
)

_register(
    SourceSpec(
        key="arxiv",
        name="arXiv 摘要（物理 / 天文 / 量化）",
        license="arXiv 非独占许可（元数据可自由使用）",
        obtainable=False,
        redistributable=False,
        note="⛔ **目前不可用**：arXiv API 对本机网络一律返回 HTTP 406（UA / Accept 怎么改都被拒）。"
             "且摘要为**英文**，混入中文语料会污染语言统计。"
             "物理/天文中文域请改用 wikipedia-zh。",
        homepage="https://arxiv.org/",
        fetcher=lambda **kw: arxiv_abstracts(**kw),
    )
)

_register(
    SourceSpec(
        key="ctext",
        name="中国哲学书电子化计划（ctext.org）",
        license="公版古籍",
        obtainable=True,
        redistributable=True,
        note="古典中文主力来源。",
        homepage="https://ctext.org/tools/api",
        requires="API key（需在 ctext.org 注册申请）",
    )
)

# ===== 不可获取：只能作辅助域 =====
_register(
    SourceSpec(
        key="bilibili-column",
        name="B 站专栏（自有账号 9759209）",
        license="作者自有著作权",
        obtainable=False,
        redistributable=False,
        note="⚠️ **署名：夜神月GSK（本仓库作者）。这批学习笔记是作者的原创写作。**"
             "别人无法保证获取同一份（可能被删改），**不能作主语料**；"
             "可作「现代技术随笔」域，发布时只给统计与派生任务项，不发布原文。"
             "实测（2026-09-22）**13 篇、合计约 540,733 字** —— 相比 pilot 语料的"
             "3000 万字只有 1/55，**规模上做不了训练臂，只能作评测域**。"
             "其中算法/LeetCode 4 篇 194,483 字、金融数学/量化 2 篇 72,052 字，"
             "属中英混排 + 代码 + 公式，是分词效应最该显现的评测域。",
        homepage="https://space.bilibili.com/9759209/upload/opus",
        fetcher=lambda **kw: bilibili_articles(**kw),
    )
)

_register(
    SourceSpec(
        key="xuetangx-notes",
        name="学堂在线派生笔记",
        license="派生自平台课程内容 —— 不可再分发",
        obtainable=False,
        redistributable=False,
        note="此前已确认：可用于本地实验，不得再分发；不能作主语料。",
    )
)

_register(
    SourceSpec(
        key="local-pdf-html",
        name="本地 PDF / HTML / 文档（桌面资料）",
        license="混杂 —— 需逐项核查",
        obtainable=False,
        redistributable=False,
        note="真题、课程笔记、扫描件等。**obtainable=False**（他人拿不到），"
             "只能作辅助域；扫描件还需 OCR。",
        requires="pypdf / pymupdf / beautifulsoup4",
        fetcher=lambda **kw: local_text_files(**kw),
    )
)

_register(
    SourceSpec(
        key="commercial-books",
        name="商业出版物（量化书籍等）",
        license="专有版权",
        obtainable=False,
        redistributable=False,
        note="⚠️ 最需要谨慎的一类。既不可获取也不可分发；"
             "即便仅本地训练并发表结论也属法律灰区，建议改用公版或自有材料。",
    )
)

_register(
    SourceSpec(
        key="modern-lyrics",
        name="现代歌词（音乐平台）",
        license="专有版权（词作者，通常保护至死后 50 年）",
        obtainable=False,
        redistributable=False,
        note="⛔ **不要用**。歌词是受保护的原创作品；批量抓取音乐平台还违反其服务条款。"
             "若确实需要「歌词」这一语言域，请用 wikisource-poetry（诗词曲，公版）——"
             "诗经、乐府、宋词本质就是歌词，语言价值更高且零风险。",
    )
)

_register(
    SourceSpec(
        key="gov-law-db",
        name="国家法律法规数据库 / 政府公文",
        license="不受著作权保护（同 wikisource-law）",
        obtainable=False,
        redistributable=True,
        note="法律文本本身无版权，**但**：flk.npc.gov.cn 与前端的接口未逆向成功"
             "（GET 返回 SPA 外壳、POST 一律 405），gov.cn 搜索参数亦需再调。"
             "因此当前标记 obtainable=False —— 拿不到就不算可复现。"
             "需要时可先跑通接口再改此标记；在此之前请用 wikisource-law。",
        homepage="https://flk.npc.gov.cn/",
        requires="接口逆向（待做）",
    )
)


# ---------------------------------------------------------------------------
# 分层检查
# ---------------------------------------------------------------------------
def get(key: str) -> SourceSpec:
    if key not in REGISTRY:
        raise KeyError(f"未知来源 {key!r}；可用: {sorted(REGISTRY)}")
    return REGISTRY[key]


def assert_main_tier(keys: list[str]) -> None:
    """确认这些来源可以进主语料。不可获取的一律拒绝。"""
    bad = [k for k in keys if not get(k).obtainable]
    if bad:
        detail = "\n".join(f"  - {k}（{get(k).name}）：{get(k).note}" for k in bad)
        raise TierError(
            "以下来源不能进主语料（obtainable=False，第三方无法复现）:\n"
            f"{detail}\n"
            "把它们放到 panel 层做域切片分析；主语料请用公版/开源来源。"
        )


def main_sources() -> list[str]:
    return sorted(k for k, s in REGISTRY.items() if s.obtainable)


def panel_sources() -> list[str]:
    return sorted(k for k, s in REGISTRY.items() if not s.obtainable)


def summarize() -> str:
    lines = [
        f"{'key':<22}{'obtainable':>11}{'redistrib':>10}  名称",
        "-" * 84,
    ]
    for key in sorted(REGISTRY):
        s = REGISTRY[key]
        lines.append(
            f"{key:<22}{'✓' if s.obtainable else '✗':>11}"
            f"{'✓' if s.redistributable else '✗':>10}  {s.name}"
        )
    lines += [
        "-" * 84,
        f"主语料候选 {len(main_sources())} 个；辅助域 {len(panel_sources())} 个",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 抓取器
# ---------------------------------------------------------------------------
def _get(url: str, timeout: int = 30, retries: int = 4) -> bytes:
    """带退避重试的 GET。

    429（Too Many Requests）要特殊对待：退避时间必须显著长于普通网络抖动，
    否则会越试越被限流 —— 实测不控制速率时维基媒体会直接开始 429。
    """
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 429:
                wait = 10.0 * (attempt + 1)
                print(f"[sources] 被限流(429)，等待 {wait:.0f}s 后重试…")
                time.sleep(wait)
            elif e.code in (500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
            else:
                break
        except Exception as e:
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"获取失败 {url}: {last}")


def gutendex_zh(limit: int | None = None, min_chars: int = 1000) -> Iterator[str]:
    """Project Gutenberg 中文公版书（经 Gutendex 目录）。

    分页拉取目录 → 取每本书的纯文本 URL → 下载。**公版，可再分发。**
    """
    url = "https://gutendex.com/books?languages=zh"
    got = 0
    while url:
        data = json.loads(_get(url))
        for book in data.get("results", []):
            formats = book.get("formats", {})
            text_url = None
            for mime in (
                "text/plain; charset=utf-8",
                "text/plain; charset=us-ascii",
                "text/plain",
            ):
                if mime in formats:
                    text_url = formats[mime]
                    break
            if not text_url:
                continue
            try:
                raw = _get(text_url).decode("utf-8", "ignore")
            except Exception:
                continue
            text = _strip_gutenberg_boilerplate(raw)
            if len(text) < min_chars:
                continue
            yield text
            got += 1
            if limit and got >= limit:
                return
        url = data.get("next")


_GUTENBERG_START = re.compile(
    r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.IGNORECASE | re.DOTALL
)
_GUTENBERG_END = re.compile(
    r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG.*", re.IGNORECASE | re.DOTALL
)


def _strip_gutenberg_boilerplate(text: str) -> str:
    """去掉 Gutenberg 的法律声明头尾 —— 它们不是正文，会污染语料统计。"""
    m = _GUTENBERG_START.search(text)
    if m:
        text = text[m.end() :]
    m = _GUTENBERG_END.search(text)
    if m:
        text = text[: m.start()]
    return text.strip()


def _mediawiki_extracts(api: str, titles: list[str], pause: float = 0.5) -> Iterator[str]:
    """批量取条目正文（MediaWiki ``prop=extracts``）。"""
    for i in range(0, len(titles), 20):
        batch = titles[i : i + 20]
        params = {
            "action": "query",
            "prop": "extracts",
            "explaintext": "1",
            "titles": "|".join(batch),
            "format": "json",
        }
        pages = json.loads(_get(f"{api}?{urllib.parse.urlencode(params)}"))
        for page in pages.get("query", {}).get("pages", {}).values():
            text = (page.get("extract") or "").strip()
            if text:
                yield text
        time.sleep(pause)


def mediawiki_search(
    api: str = "https://zh.wikipedia.org/w/api.php",
    query: str = "化學",
    limit: int | None = None,
    namespace: int = 0,
) -> Iterator[str]:
    """按**搜索**抓条目正文。

    ⚠️ 为什么默认用搜索而不是分类：实测中文维基的分类结构很不可靠 ——
    ``Category:物理学`` 返回的第一条是「植物賦能種植」，``Category:机器学习``
    返回的是围棋软件。搜索命中数才反映真实规模（化学 47,823 / 中国历史 139,843）。
    分类适合**结构明确**的目标（二十四史 24 条、資治通鑑 294 卷）。
    """
    sroffset = 0
    got = 0
    while True:
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": "50",
            "sroffset": str(sroffset),
            "srnamespace": str(namespace),
            "format": "json",
        }
        data = json.loads(_get(f"{api}?{urllib.parse.urlencode(params)}"))
        hits = data.get("query", {}).get("search", [])
        if not hits:
            return
        for text in _mediawiki_extracts(api, [h["title"] for h in hits]):
            yield text
            got += 1
            if limit and got >= limit:
                return
        if "continue" not in data:
            return
        sroffset = data["continue"]["sroffset"]
        time.sleep(1.0)


def mediawiki_prefix(
    api: str = "https://zh.wikisource.org/w/api.php",
    prefix: str = "魏書/",
    limit: int | None = None,
) -> Iterator[str]:
    """按标题前缀抓取子页面正文（``list=allpages`` + ``apprefix``）。

    ⚠️ 为什么需要这个：维基文库上大部头古籍的**主页面只是目录**，正文在各分卷子页。
    实测 ``Category:二十四史`` 的 24 条是目录页（返回「卷一　魏書一　武帝紀 卷二…」），
    直接抓只能得到目录；正文在 ``魏書/卷一`` 这类子页。
    对照：``Category:資治通鑑`` 的 294 条本身就是各卷，可直接用 ``mediawiki_category``。

    用法::

        list(mediawiki_prefix(prefix="魏書/"))
        list(mediawiki_prefix(prefix="史記/"))
    """
    apcontinue = None
    got = 0
    while True:
        params = {
            "action": "query",
            "list": "allpages",
            "apprefix": prefix,
            "apnamespace": "0",
            "aplimit": "50",
            "format": "json",
        }
        if apcontinue:
            params["apcontinue"] = apcontinue
        data = json.loads(_get(f"{api}?{urllib.parse.urlencode(params)}"))
        pages = data.get("query", {}).get("allpages", [])
        if not pages:
            return
        for text in _mediawiki_extracts(api, [p["title"] for p in pages]):
            yield text
            got += 1
            if limit and got >= limit:
                return
        apcontinue = data.get("continue", {}).get("apcontinue")
        if not apcontinue:
            return
        time.sleep(1.0)


def wikisource_category(
    category: str = "Category:四庫全書",
    limit: int | None = None,
    api: str = "https://zh.wikisource.org/w/api.php",
) -> Iterator[str]:
    """维基文库按分类导出正文（公版古籍）。"""
    return mediawiki_category(api=api, category=category, limit=limit)


def mediawiki_category(
    api: str = "https://zh.wikipedia.org/w/api.php",
    category: str = "Category:物理学",
    limit: int | None = None,
) -> Iterator[str]:
    """按分类导出 MediaWiki 站点条目正文（维基百科 / 维基文库通用）。

    走 ``categorymembers`` 翻页 + 批量 ``extracts``。适合**结构明确**的分类，
    例如 ``Category:二十四史``(24)、``Category:資治通鑑``(294)、
    ``Category:全唐詩``(428)。
    """
    cmcontinue = None
    got = 0
    while True:
        params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category,
            "cmlimit": "50",
            "cmtype": "page",
            "format": "json",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        data = json.loads(_get(f"{api}?{urllib.parse.urlencode(params)}"))
        members = data.get("query", {}).get("categorymembers", [])
        if not members:
            return
        for text in _mediawiki_extracts(api, [m["title"] for m in members]):
            yield text
            got += 1
            if limit and got >= limit:
                return
        cmcontinue = data.get("continue", {}).get("cmcontinue")
        if not cmcontinue:
            return
        time.sleep(1.0)


def d2l_zh(repo: str = "d2l-ai/d2l-zh", branch: str = "master") -> Iterator[str]:
    """《动手学深度学习》中文版（CC BY-SA 4.0）。

    从 GitHub 拉取仓库文件树 → 取 ``.md`` 正文。
    先出章节正文（``chapter_*/``），再出根目录的说明文件 —— 否则取前几篇只会
    拿到 README，量级会严重低估。
    """
    api = f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1"
    tree = json.loads(_get(api)).get("tree", [])

    def rank(path: str) -> tuple[int, str]:
        return (0 if path.startswith("chapter") else 1, path)

    paths = sorted(
        (i["path"] for i in tree if i.get("path", "").endswith(".md")),
        key=rank,
    )
    for path in paths:
        raw = f"https://raw.githubusercontent.com/{repo}/{branch}/{urllib.parse.quote(path)}"
        try:
            text = _get(raw).decode("utf-8", "ignore")
        except Exception:
            continue
        if len(text) > 500:
            yield text


def github_repo_text(
    repo: str,
    branch: str = "master",
    exts: tuple[str, ...] = (".md", ".txt"),
    max_files: int | None = None,
) -> Iterator[str]:
    """拉取公开 GitHub 仓库中的文本文件。

    用于 ``thu-course-repo`` 这类**obtainable 但不可再分发**的来源：
    论文里发布的是「仓库名 + commit pin + 本脚本」，不是文本本身。
    """
    api = f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1"
    tree = json.loads(_get(api)).get("tree", [])
    n = 0
    for item in tree:
        path = item.get("path", "")
        if not path.endswith(exts) or item.get("size", 0) < 2000:
            continue
        raw = f"https://raw.githubusercontent.com/{repo}/{branch}/{urllib.parse.quote(path)}"
        try:
            text = _get(raw).decode("utf-8", "ignore")
        except Exception:
            continue
        yield text
        n += 1
        if max_files and n >= max_files:
            return


def arxiv_abstracts(
    query: str = "cat:astro-ph.GA",
    max_results: int = 200,
    batch: int = 100,
) -> Iterator[str]:
    """arXiv 摘要（术语密集的物理/天文/量化域）。

    注意：arXiv 对匿名抓取较敏感，务必设 ``User-Agent``、控制速率、走官方 API。
    """
    start = 0
    while start < max_results:
        n = min(batch, max_results - start)
        url = (
            "http://export.arxiv.org/api/query?"
            + urllib.parse.urlencode(
                {"search_query": query, "start": start, "max_results": n}
            )
        )
        body = _get(url).decode("utf-8", "ignore")
        entries = re.findall(r"<entry>(.*?)</entry>", body, re.DOTALL)
        if not entries:
            return
        for e in entries:
            title = re.search(r"<title>(.*?)</title>", e, re.DOTALL)
            summ = re.search(r"<summary>(.*?)</summary>", e, re.DOTALL)
            if summ:
                parts = []
                if title:
                    parts.append(re.sub(r"\s+", " ", title.group(1)).strip())
                parts.append(re.sub(r"\s+", " ", summ.group(1)).strip())
                yield "\n".join(parts)
        start += n
        time.sleep(3)  # arXiv 礼仪：不要打太快


def bilibili_articles(mid: int = 9759209, max_pages: int = 50) -> Iterator[str]:
    """抓取 B 站专栏正文（自有账号）。

    ⚠️ 生成的内容 **obtainable=False**：他人无法保证拿到同一份，因此
    **不能进主语料**，只能作辅助域。发布时只给统计与派生任务项。

    说明：旧版 ``x/space/article`` 接口目前免签名可用；``x/polymer/.../dynamic``
    需要 wbi 签名与 Cookie，未采用。
    """
    for pn in range(1, max_pages + 1):
        url = (
            "https://api.bilibili.com/x/space/article?"
            + urllib.parse.urlencode({"mid": mid, "pn": pn, "ps": 30, "sort": "publish_time"})
        )
        try:
            data = json.loads(_get(url))
        except Exception:
            return
        if data.get("code") != 0:
            return
        arts = (data.get("data") or {}).get("articles") or []
        if not arts:
            return
        for a in arts:
            cvid = a.get("id")
            if not cvid:
                continue
            try:
                detail = json.loads(
                    _get(f"https://api.bilibili.com/x/article/view?id={cvid}")
                )
            except Exception:
                continue
            if detail.get("code") != 0:
                continue
            content = ((detail.get("data") or {}).get("content") or "")
            text = _html_to_text(content)
            if len(text) > 200:
                yield text
        time.sleep(1.0)


# ---------------------------------------------------------------------------
# 本地文件抽取
# ---------------------------------------------------------------------------
def hf_stream(
    dataset: str = "wikimedia/wikipedia",
    config: str | None = "20231101.zh",
    text_field: str = "text",
    limit: int | None = None,
) -> Iterator[str]:
    """从 HuggingFace 数据集**流式**读取文档（需要 ``datasets``）。

    比走 MediaWiki API 逐页抓快几个数量级，适合批量建语料：
    API 路径受速率限制（实测会 429），而 HF 的 parquet 分片可以持续吞吐。

    Args:
        dataset: 形如 ``wikimedia/wikipedia``
        config: 形如 ``20231101.zh``
        text_field: 正文字段名
        limit: 最多读多少篇文章
    """
    try:
        from datasets import load_dataset
    except ImportError as e:  # pragma: no cover
        raise SystemExit("需要 datasets：pip install datasets") from e

    ds = load_dataset(dataset, config, split="train", streaming=True)
    for i, row in enumerate(ds):
        value = row.get(text_field)
        if isinstance(value, str) and value.strip():
            yield value
            if limit and i + 1 >= limit:
                return


def _html_to_text(raw: str) -> str:
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(raw, "lxml")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return re.sub(r"\n{3,}", "\n\n", soup.get_text("\n")).strip()
    except ImportError:
        raw = re.sub(r"(?is)<(script|style|nav|footer|header)[^>]*>.*?</\1>", " ", raw)
        raw = re.sub(r"<[^>]+>", "\n", raw)
        return re.sub(r"\n{3,}", "\n\n", htmlmod.unescape(raw)).strip()


def _pdf_to_text(path: Path) -> str:
    """PDF → 文本。优先 PyMuPDF，回退 pypdf。

    注意：**扫描件抽不出文本**（得到空串）。此时应报出来而不是当空文档丢掉，
    否则会静默少掉一大批语料。
    """
    try:
        import pymupdf  # type: ignore

        with pymupdf.open(path) as doc:
            return "\n".join(page.get_text() for page in doc)
    except ImportError:
        pass
    try:
        from pypdf import PdfReader  # type: ignore

        return "\n".join((pg.extract_text() or "") for pg in PdfReader(str(path)).pages)
    except ImportError as e:
        raise SystemExit("需要 PDF 库：pip install pymupdf（或 pypdf）") from e


def _docx_to_text(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8", "replace")
    xml = re.sub(r"</w:p>", "\n", xml)
    return htmlmod.unescape(re.sub(r"<[^>]+>", "", xml))


def local_text_files(
    root: str | Path,
    exts: tuple[str, ...] = (".txt", ".md", ".html", ".htm", ".pdf", ".docx"),
    skip_dirs: tuple[str, ...] = (
        "node_modules", ".venv", "venv", ".git", "__pycache__",
        "site-packages", "profile", "release", "dist", ".pytest_cache",
    ),
    report_empty: bool = True,
) -> Iterator[str]:
    """遍历本地目录抽取文本。

    ⚠️ 生成内容 **obtainable=False** —— 只能作辅助域，不能进主语料。
    """
    base = Path(root)
    empty: list[str] = []
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.suffix.lower() not in exts:
            continue
        try:
            if path.suffix.lower() == ".pdf":
                text = _pdf_to_text(path)
            elif path.suffix.lower() == ".docx":
                text = _docx_to_text(path)
            elif path.suffix.lower() in (".html", ".htm"):
                text = _html_to_text(path.read_text(encoding="utf-8", errors="ignore"))
            else:
                text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if not text.strip():
            empty.append(str(path))
            continue
        yield text
    if empty and report_empty:
        print(
            f"[sources] 注意：{len(empty)} 个文件抽不出文本，多为扫描件，需要 OCR。"
            f"例如：{empty[:3]}"
        )


def documents(key: str, **kwargs) -> Iterator[str]:
    """按登记表键取文档流。"""
    spec = get(key)
    if spec.fetcher is None:
        raise NotImplementedError(
            f"来源 {key!r}（{spec.name}）未实现抓取器。"
            f"{('说明: ' + spec.requires) if spec.requires else ''}\n"
            f"若为本地材料，请用 local_text_files(path)；"
            f"若为商业出版物，建议改用公版替代来源。"
        )
    return spec.fetcher(**kwargs)


if __name__ == "__main__":
    print(summarize())
