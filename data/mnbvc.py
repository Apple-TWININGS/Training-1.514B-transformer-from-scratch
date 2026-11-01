"""``data/mnbvc.py`` —— 把 MNBVC 的域切片抽成可训练语料。

为什么单独有个模块
------------------
MNBVC 是**按域分目录**的中文语料（law / co_ann_report / gov / code / book /
wiki / news / academic_paper / math …），正好覆盖我们要的域。但它的每个域
**schema 都不一样**，抽取不是一行代码的事：

============  ==========================================================
家族          结构
============  ==========================================================
段落列表      ``record["段落"]`` 是 ``[{"内容": ..., "是否重复": ..., "md5": ...}, ...]``
             （book / news / wiki）
纯文本        ``record["text"]`` 直接是字符串（code / gov / academic_paper）
嵌套 JSON     ``record["text"]`` 是**一段 JSON 字符串**，里面才是段落列表（co_ann_report）
顶层正文      ``record["详情"]`` 直接是字符串（law：分卷名 / 案件id / 详情）
论坛楼层      ``record["主题"]`` + ``record["回复"][].回复``（math：主题 + 各楼回复）
============  ==========================================================

后两族是**补上的**：它们不匹配前三族时 `extract_text` 返回空串，而 ``build`` 的表现
是**静默跳过整个域** —— 实测 law 8,698 条、math 7,885 条全都这样丢掉，合计 44.5M 字符。
新增分支放在既有三条路径**之后**，且这两个键在既有 7 域里命中 0 次，所以既有行为不变。

好处是：这份语料**自带去重与质量标注**，用它自己的标注比自己重做去重可靠得多：

- 文件级 ``是否重复文件``
- 段落级 ``是否重复`` / ``是否跨文件重复`` / ``md5``
- ``低质量段落数`` / ``段落数``

用法::

    # 1) 先下切片（见仓库外的取数脚本，或 HF 网页手动下）
    # 2) 再抽文本并建语料
    python -m data.mnbvc build --src /root/autodl-tmp/corpus-md \\
        --out corpus/md-mix --target-tokens 3e8
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import sys
from collections import Counter
from typing import Iterable, Iterator
from console_utf8 import enable_utf8_output

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

#: 每个域的「文档」如何切分。默认一条 MNBVC 记录就是一个文档。
PARAGRAPH_KEYS = ("段落",)
TEXT_KEYS = ("text",)
#: 第三、四族：正文在别的顶层键上。law 的在 ``详情``（字符串），
#: math 的在 ``主题`` + ``回复[].回复``。⚠️ 这两族没有段落级 md5，
#: 所以它们**不参与** ``md5_seen`` 跨域去重（数据集里就没给这个字段）。
ALT_TEXT_KEYS = ("详情",)
REPLY_LIST_KEYS = ("回复",)
TOPIC_KEYS = ("主题",)


def _paragraph_list(record: dict) -> list[dict] | None:
    """取段落列表：兼容「本身就是列表」与「text 里嵌了一段 JSON」两种。"""
    for k in PARAGRAPH_KEYS:
        v = record.get(k)
        if isinstance(v, list):
            return v
    for k in TEXT_KEYS:
        v = record.get(k)
        if isinstance(v, str) and v.lstrip()[:1] == "[":
            try:
                parsed = json.loads(v)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                return parsed
    return None


def _alt_text(record: dict) -> str:
    """第三、四族：``详情``（law）与 ``主题`` + ``回复[].回复``（math）。

    实测：law 的 ``详情`` 8,698/8,698 条都是 ``str``；math 的 ``回复``
    7,885/7,885 条都是 list，共 77,268 个楼层，每个楼层是
    ``{楼ID, 回复, 扩展字段}``。math 的正文是 BBCode，**原样保留**不解析 ——
    解析它属于另一件事，而且会改变 tokenizer 看到的字节。
    """
    for k in ALT_TEXT_KEYS:
        v = record.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    for k in REPLY_LIST_KEYS:
        reps = record.get(k)
        if not isinstance(reps, list):
            continue
        parts: list[str] = []
        for tk in TOPIC_KEYS:            # 主题是这一篇的标题，与楼层同属一个文档
            t = record.get(tk)
            if isinstance(t, str) and t.strip():
                parts.append(t.strip())
        for rep in reps:
            if isinstance(rep, dict):
                body = rep.get("回复")
                if isinstance(body, str) and body.strip():
                    parts.append(body.strip())
        if parts:
            return "\n\n".join(parts)
    return ""


def extract_text(record: dict, *, drop_dup_paragraphs: bool = True,
                 md5_seen: set[str] | None = None) -> str:
    """从一条 MNBVC 记录里取出正文。取不出来返回空串。

    Args:
        record: jsonl 的一行解析出来的对象
        drop_dup_paragraphs: 是否丢弃带重复标记的段落
        md5_seen: 跨记录/跨域的去重集合（用数据集自带的段落 md5）。
            传同一个集合给所有域，就能做**跨域**去重 —— 而跨域重复是真实存在的
            （同一篇新闻可能同时进 news 与 wiki）。
    """
    # 文件级去重标注
    if record.get("是否重复文件") is True:
        return ""

    paras = _paragraph_list(record)
    if paras is not None:
        out: list[str] = []
        for p in paras:
            if not isinstance(p, dict):
                continue
            if drop_dup_paragraphs and (p.get("是否重复") or p.get("是否跨文件重复")):
                continue
            content = p.get("内容")
            if not isinstance(content, str) or not content.strip():
                continue
            if md5_seen is not None:
                h = p.get("md5")
                if isinstance(h, str):
                    if h in md5_seen:
                        continue
                    md5_seen.add(h)
            out.append(content.strip())
        return "\n\n".join(out)

    # 纯文本家族（如 code）：整条记录的 text 就是一个文档
    for k in TEXT_KEYS:
        v = record.get(k)
        if isinstance(v, str) and v.strip():
            if md5_seen is not None:
                h = record.get("md5")
                if isinstance(h, str):
                    if h in md5_seen:
                        return ""
                    md5_seen.add(h)
            return v

    # ⚠️ 只有前三族都取不出来时才试这两族。既有 7 域在 `详情`/`回复`/`主题`
    #    上命中 0 次，所以这条路径**不会改变**它们任何一条记录的产出。
    return _alt_text(record)


def iter_documents(
    root: str | pathlib.Path,
    *,
    domains: Iterable[str] | None = None,
    min_chars: int = 200,
    max_docs: int | None = None,
    per_domain_chars: int | None = None,
    cross_domain_dedup: bool = True,
    progress_every: int = 20000,
) -> Iterator[str]:
    """遍历域切片目录，产出文档。``root/<域>/*.jsonl.gz``。

    Args:
        per_domain_chars: **每个域最多贡献多少字符**。

            ⚠️ 这个参数不是可选的优化，是必需品。实测各域的文档长度差两个数量级：
            ``finance``（公司年报）平均 **141,030 字符/篇**，而 ``wiki`` 只有
            **1,287** —— 相差 110 倍。若按「篇数」混合，finance 会直接淹没其余域，
            语料看起来是「多域」的，实际上几乎是单一域。

            按字符配额才能得到真正均衡的多域语料。
    """
    root = pathlib.Path(root)
    domain_dirs = [p for p in sorted(root.iterdir()) if p.is_dir()]
    if domains:
        want = set(domains)
        domain_dirs = [p for p in domain_dirs if p.name in want]

    md5_seen: set[str] = set() if cross_domain_dedup else None
    stats: Counter = Counter()
    n_out = 0
    for dom in domain_dirs:
        files = sorted(dom.glob("*.jsonl.gz"))
        if not files:
            print(f"[mnbvc] {dom.name}: 没有 .jsonl.gz，跳过", file=sys.stderr)
            continue
        print(f"[mnbvc] {dom.name}: {len(files)} 个文件"
              + (f"，配额 {per_domain_chars:,} 字符" if per_domain_chars else ""),
              file=sys.stderr)
        dom_chars = 0
        for f in files:
            if per_domain_chars and dom_chars >= per_domain_chars:
                break
            try:
                fh = gzip.open(f, "rt", encoding="utf-8", errors="replace")
            except OSError as e:
                print(f"[mnbvc]   打不开 {f.name}: {e}", file=sys.stderr)
                continue
            with fh:
                for line in fh:
                    if per_domain_chars and dom_chars >= per_domain_chars:
                        break
                    stats["records"] += 1
                    if stats["records"] % progress_every == 0:
                        print(f"[mnbvc]   已读 {stats['records']:,} 条，"
                              f"产出 {n_out:,} 篇", file=sys.stderr)
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        stats["bad_json"] += 1
                        continue
                    text = extract_text(rec, md5_seen=md5_seen)
                    if not text:
                        stats["empty"] += 1
                        continue
                    if len(text) < min_chars:
                        stats["too_short"] += 1
                        continue
                    stats[f"kept:{dom.name}"] += 1
                    stats[f"chars:{dom.name}"] += len(text)
                    n_out += 1
                    dom_chars += len(text)
                    yield text
                    if max_docs and n_out >= max_docs:
                        print(f"[mnbvc] 达到 max_docs={max_docs}，停止。统计: {dict(stats)}",
                              file=sys.stderr)
                        return
        if per_domain_chars:
            print(f"[mnbvc]   {dom.name} 贡献 {dom_chars:,} 字符 "
                  f"（{stats[f'kept:{dom.name}']:,} 篇）", file=sys.stderr)
    print(f"[mnbvc] 完成。统计: {dict(stats)}", file=sys.stderr)


def main() -> None:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="MNBVC 域切片 → 可训练语料")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="抽取文本并建语料（含 manifest）")
    b.add_argument("--src", required=True, help="域切片目录，如 /root/autodl-tmp/corpus-md")
    b.add_argument("--out", required=True, help="输出语料目录")
    b.add_argument("--target-tokens", default="3e8",
                   help="目标 token 数（按 1 token ≈ 1 汉字估算）")
    b.add_argument("--val-frac", type=float, default=0.02)
    b.add_argument("--min-chars", type=int, default=200)
    b.add_argument("--shard-chars", default="3e7")
    b.add_argument("--domains", default=None, help="只取这些域，逗号分隔")
    b.add_argument("--max-docs", type=int, default=None)
    b.add_argument("--per-domain-chars", default=None,
                   help="每个域最多贡献多少字符（强烈建议设，否则 finance 会淹没其余域 —— "
                        "它的文档平均 141k 字符，而 wiki 只有 1.3k）")
    b.add_argument("--no-cross-domain-dedup", action="store_true")

    a = sub.add_parser("inspect", help="只看 schema 与产出量，不建语料")
    a.add_argument("--src", required=True)
    a.add_argument("--domains", default=None)
    a.add_argument("--max-docs", type=int, default=2000)

    args = p.parse_args()

    if args.cmd == "inspect":
        doms = [d.strip() for d in args.domains.split(",")] if args.domains else None
        n = 0
        total = 0
        for doc in iter_documents(args.src, domains=doms, max_docs=args.max_docs,
                                  progress_every=500):
            n += 1
            total += len(doc)
        print(f"\n产出 {n:,} 篇，共 {total:,} 字符，平均 {total/max(n,1):.0f} 字符/篇")
        return

    from data.pipeline import CorpusSpec, stage_sample

    doms = [d.strip() for d in args.domains.split(",")] if args.domains else None
    spec = CorpusSpec(
        source="liwu/MNBVC",
        target_tokens=int(float(args.target_tokens)),
        val_frac=args.val_frac,
        min_chars=args.min_chars,
        shard_chars=int(float(args.shard_chars)),
        dedup=True,
        sources=["mnbvc"],   # 走登记表校验：obtainable 必须为真
        tier="main",
    )
    print(f"层级 : {spec.tier}")
    print(f"规格 : {spec}")
    print(f"corpus_version = {spec.version()}")
    manifest = stage_sample(
        iter_documents(
            args.src, domains=doms, min_chars=args.min_chars,
            max_docs=args.max_docs,
            per_domain_chars=(int(float(args.per_domain_chars))
                              if args.per_domain_chars else None),
            cross_domain_dedup=not args.no_cross_domain_dedup,
        ),
        args.out, spec, progress_every=0,
    )
    print()
    print(json.dumps(manifest.stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
