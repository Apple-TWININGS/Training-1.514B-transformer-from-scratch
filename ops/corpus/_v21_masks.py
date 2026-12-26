#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 35 个 profile 的 100% 质量扫描结果，合成 v21 的「配额 + 掩码」，并出对账表。

为什么是掩码而不是删数据
------------------------
见 `docs/v21-配额与掩码-30B.md`：v21 是**视图**，不是新目录。物理拷贝 30B token = 60 GB，
002 只剩 63 GB 空，拷一份就把盘吃满，而且 v20 是唯一底本，删了就没法复现淘汰结论。
所以只落两份东西：
    <HOME>/v21/v21_quota.json                   每个 profile 取多少 token
    <HOME>/v21/masks/<profile>/keep.npy         逐篇 bool（True=留）
训练端按 quota 抽片、按 mask 跳篇，源分片一个字节都不动。

`keep.npy` 的口径
-----------------
与 `_quality_score.py` 完全一致：每篇一个 bool，顺序 = 该 profile 分片按文件名排序后、
再按 EOS 切篇的顺序。所以训练端读第 i 篇时只要查 `keep[i]`。
本脚本额外把 `scores.npy` 一起复制过去，方便以后换阈值重算，不用再扫一遍。

用法
----
    python ops/corpus/_v21_masks.py --root <HOME>/qfull --out <HOME>/v21            # 全量
    python ops/corpus/_v21_masks.py --root <HOME>/qfull --out <HOME>/v21 --partial  # 缺的跳过并报出来
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil

#: v21 配额（token）。数字与 docs/v21-配额与掩码-30B.md 一一对应，改这里要同步改文档。
#: 2026-10-30 第二版：按 002 上 manifest 的**实测** train_tokens 重算（v20 = 33.03B）。
QUOTA = {
    "zh_web": 12_800_000_000,       # 中文网页（池 14.82B）：质量分 ≥0.947 + 分类器排序取头部
    "code": 9_900_000_000,          # 代码（池 11.51B）：8-gram 去重后按语言配平
    "math": 2_600_000_000,          # 数学+arxiv（池 3.48B）
    "zh_pro": 690_000_000,          # 中文专业文本：法规/政府/财经/医学（池 0.73B）
    "zh_misc": 480_000_000,         # 中文资讯：文学/影视/科技（池 0.51B）
    "wiki": 394_000_000,            # 百科（池 0.40B）
    "novel": 400_000_000,           # 小说（全留）
    "dialog": 214_000_000,          # 对话/QA（池 0.22B）
    "en_other": 740_000_000,        # 英文其它（池 0.75B）
    "books_zh": 96_000_000,         # 中文书籍：md_book + public_domain + 新抓公版书
    "books_en": 1_580_000_000,      # Gutenberg 按 LOC 配额挑（新数据）
    "phil": 76_000_000,             # 逻辑/哲学（新数据）
    "stem_text": 45_000_000,        # 化学/物理教材 LibreTexts（新数据）
}
#: 每个 profile 归到哪个配额桶。⚠️ 未映射会被算进 unmapped 并在输出里报警。
BUCKET_OF = {
    # 中文网页
    "skypile_worker": "zh_web", "skypile_019": "zh_web", "zh_extra": "zh_web",
    "news": "zh_web", "md_news": "zh_web", "forum": "zh_web", "ic2_news": "zh_web",
    "za__": "zh_web", "zn__": "zh_web",
    # 代码
    "code_sc": "code", "code_plus": "code", "md_code": "code", "cpp_plus_dd": "code",
    "jihu_java": "code", "my_code": "code",
    # 数学
    "math_web": "math", "math_web2": "math", "math_plus": "math", "math2": "math",
    "math_numina": "math", "arxiv_ml": "math", "add_1027": "math",
    "math_metaqa": "math", "md_math": "math", "math_instruct": "math",
    "math_gaokao_stem": "math", "math_gaokao_human": "math", "math_gaokao_en": "math",
    # 中文专业文本
    "md_law": "zh_pro", "md_gov": "zh_pro", "md_finance": "zh_pro",
    "med": "zh_pro", "med2": "zh_pro", "my_docs": "zh_pro",
    "ml_zh": "zh_pro", "ml_doc_zh": "zh_pro",
    # 中文资讯
    "ic2_lit": "zh_misc", "ic2_film": "zh_misc", "ic2_tech": "zh_misc",
    # 百科 / 小说 / 对话 / 英文 / 中文书
    "wiki_zh": "wiki", "md_wiki": "wiki", "wiki2": "wiki",
    "novel": "novel",
    "qa": "dialog", "dialogue": "dialog",
    "en_dedup": "en_other", "ml_en": "en_other", "en_plus3": "en_other",
    "camel_astro": "en_other", "cosmopedia": "en_other",
    "md_book": "books_zh", "public_domain": "books_zh",
}
#: 质量阈值：C+D 一起削（用户 m03277 批准）。0.947 是 1% 抽样里的 p10。
THRESH = 0.947


def bucket(name: str) -> str | None:
    if name in BUCKET_OF:
        return BUCKET_OF[name]
    for k, v in BUCKET_OF.items():
        if k.endswith("__") and name.startswith(k):
            return v
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="合成 v21 配额 + 逐篇掩码")
    ap.add_argument("--root", default="<HOME>/qfull")
    ap.add_argument("--out", default="<HOME>/v21")
    ap.add_argument("--partial", action="store_true", help="缺 report 的 profile 跳过而不是报错")
    args = ap.parse_args()

    root = pathlib.Path(args.root)
    out = pathlib.Path(args.out)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    per: dict[str, dict] = {}
    missing: list[str] = []
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        rep = d / "report.json"
        if not rep.is_file():
            missing.append(d.name)
            continue
        r = json.loads(rep.read_text(encoding="utf-8"))
        name = d.name
        b = bucket(name)
        rec = {
            "docs": r.get("docs", 0),
            "tokens_scored": r.get("tokens_scored", 0),
            "buckets": r.get("buckets", {}),
            "bucket": b,
            "kept_tokens": None,
        }
        # 估算保留 token：按桶内 A+B 占比缩放（100% 扫描时分档是逐篇的，等价精确）
        bk = r.get("buckets", {})
        tot_docs = max(1, sum(bk.values()) if bk else 1)
        keep_frac = (bk.get("A", 0) + bk.get("B", 0)) / tot_docs
        rec["kept_tokens"] = int(r.get("tokens_scored", 0) * keep_frac)
        rec["keep_frac"] = round(keep_frac, 4)

        dst = out / "masks" / name
        dst.mkdir(parents=True, exist_ok=True)
        for fn in ("keep.npy", "scores.npy"):
            src = d / fn
            if src.is_file():
                shutil.copy2(src, dst / fn)
        rec["mask"] = str(dst / "keep.npy")
        per[name] = rec

    # 没被质量闸扫过的 profile（代码/数学/百科/小说…）按「全留」计入对账
    v20 = pathlib.Path("<CKPT_DIR>/corpus-v20/manifest.json")
    if v20.is_file():
        man = json.loads(v20.read_text(encoding="utf-8"))
        for name, info in man.get("profiles", {}).items():
            if name in per:
                per[name]["masked"] = True
                per[name]["v20_tokens"] = info.get("train_tokens", 0)
                continue
            per[name] = {
                "bucket": bucket(name), "masked": False, "mask": None,
                "v20_tokens": info.get("train_tokens", 0),
                "kept_tokens": info.get("train_tokens", 0),
                "keep_frac": 1.0, "docs": None, "tokens_scored": None, "buckets": None,
            }

    if missing and not args.partial:
        print(f"⚠️ 还有 {len(missing)} 个 profile 没跑完：{missing}")
        print("   加 --partial 可以先用已完成的合成")

    by_bucket: dict[str, dict] = {}
    for name, rec in per.items():
        b = rec["bucket"] or "unmapped"
        agg = by_bucket.setdefault(b, {"profiles": 0, "kept_tokens": 0, "quota": QUOTA.get(b, 0)})
        agg["profiles"] += 1
        agg["kept_tokens"] += rec["kept_tokens"] or 0

    total_keep = sum(v["kept_tokens"] for v in by_bucket.values())
    total_quota = sum(v["quota"] for v in by_bucket.values())
    summary = {
        "when": __import__("time").strftime("%Y-%m-%dT%H:%M:%S"),
        "thresh": THRESH,
        "profiles_done": len(per),
        "profiles_missing": missing,
        "by_bucket": by_bucket,
        "kept_tokens_from_v20": total_keep,
        "quota_total_tokens": total_quota,
        "note": "kept_tokens 是「质量闸之后还剩多少」；配额大于 kept 就全要，小于则按分类器排序取头部",
    }
    (out / "v21_quota.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    (out / "v21_profiles.json").write_text(json.dumps(per, ensure_ascii=False, indent=2),
                                           encoding="utf-8")

    print(f"profile {len(per)} 个完成 · 缺 {len(missing)}")
    print(f"{'桶':<12}{'profile':>8}{'质量闸后 token':>18}{'配额':>18}{'够不够':>8}")
    for b in sorted(by_bucket, key=lambda x: -by_bucket[x]["kept_tokens"]):
        v = by_bucket[b]
        enough = "够" if v["kept_tokens"] >= v["quota"] else f"缺 {(v['quota']-v['kept_tokens'])/1e9:.2f}B"
        print(f"{b:<12}{v['profiles']:>8}{v['kept_tokens']:>18,}{v['quota']:>18,}{enough:>8}")
    print(f"{'合计':<12}{len(per):>8}{total_keep:>18,}{total_quota:>18,}")
    print(f"产物：{out}/v21_quota.json · {out}/v21_profiles.json · masks/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
