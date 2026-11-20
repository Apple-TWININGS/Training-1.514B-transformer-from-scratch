# -*- coding: utf-8 -*-
"""娱乐风格臂数据入库：清洗 + 去重 + 过滤 + 训练集（2026-11-20）

输入（两种都支持）：
  · JSONL: {"theme": "...", "genre": "monologue|dialogue", "prompt": "...", "answer": "..."}
  · TXT  : 每篇之间用一行 `---` 分隔；首行可用 `#主题 / #体裁` 标注

过滤规则：
  · 正文 400–6000 字
  · 必须含第一人称或对话标记（“我”/“他说”/“：“”）
  · 排除工作类词汇（公司/合同/招标/合规/镍/冶炼/制度/审计/风控）——这个臂只做娱乐
  · 与已有样本 8-gram 相似度 >0.6 的丢弃（去重）

输出：
  docs/sft/novel_style/nvl_train.jsonl （prompt/answer）
  docs/sft/novel_style/nvl_reject.jsonl（被丢弃的 + 原因，便于你复核）

用法：
  python ops/sft/_ingest_novel.py --src <文件> --out docs/sft/novel_style/nvl_train.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random
import re

#: 只排除「我们工作场景」的实词；公司/税/合同 这类通用词在段子里恰恰是笑点，不能排
WORK_WORDS = ("镍", "冶炼", "RKEF", "AOD", "招标", "供应商准入", "审计底稿",
              "风控合规部", "象屿", "OSS")
#: 品牌/竞品名：风格数据里出现会把名字带进小模型，统一过滤
BRAND_WORDS = ("DeepSeek", "DS", "ChatGPT", "GPT", "Claude", "Qwen", "通义", "文心", "Kimi")
#: 品牌脱敏：不删样本，把名字换成中性词（内部种子常带品牌）
SCRUB = {
    "DeepSeek": "某大模型公司", "deepseek": "某大模型公司", "DS": "某大模型公司",
    "ChatGPT": "某聊天助手", "GPT-4": "某模型", "Qwen": "某开源模型", "通义": "某开源模型",
    "Kimi": "某助手", "文心": "某助手",
    "英伟达": "某显卡公司", "NVIDIA": "某显卡公司", "nvidia": "某显卡公司",
    "老黄": "那位穿皮衣的老板", "黄仁勋": "那位穿皮衣的老板",
    "H100": "某型号加速卡", "A100": "某型号加速卡", "B200": "某型号加速卡",
}

CJK = re.compile(r"[\u4e00-\u9fff]")


def read_any(p: pathlib.Path) -> list[dict]:
    txt = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".jsonl":
        return [json.loads(l) for l in txt.splitlines() if l.strip()]
    items, buf = [], []
    for line in txt.splitlines():
        if line.strip() == "---":
            if buf:
                items.append({"raw": "\n".join(buf).strip()})
                buf = []
        else:
            buf.append(line)
    if buf:
        items.append({"raw": "\n".join(buf).strip()})
    return items


def shingles(s: str, n: int = 8) -> set[str]:
    s = re.sub(r"\s+", "", s)
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reject", default="docs/sft/novel_style/nvl_reject.jsonl")
    ap.add_argument("--min-len", type=int, default=400)
    ap.add_argument("--max-len", type=int, default=6000)
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    items = read_any(src)
    kept, rejected, seen = [], [], []

    for it in items:
        ans = (it.get("answer") or it.get("raw") or "").strip()
        for _k, _v in SCRUB.items():
            ans = ans.replace(_k, _v)
        if not ans:
            continue
        n = len(ans)
        reason = ""
        if n < a.min_len:
            reason = f"太短({n})"
        elif n > a.max_len:
            reason = f"太长({n})"
        elif not CJK.search(ans):
            reason = "非中文"
        elif not ("我" in ans or "：“" in ans or "：" in ans):
            reason = "缺第一人称/对话"
        else:
            hit = [w for w in WORK_WORDS if w in ans]
            if hit:
                reason = "工作类词汇:" + ",".join(hit[:3])
        if reason:
            rejected.append({"reason": reason, "theme": it.get("theme"), "answer": ans[:120]})
            continue
        sig = shingles(ans)
        dup = False
        for s0 in seen:
            inter = len(sig & s0)
            if inter / max(1, len(sig | s0)) > 0.6:
                dup = True
                break
        if dup:
            rejected.append({"reason": "重复", "theme": it.get("theme"), "answer": ans[:120]})
            continue
        seen.append(sig)
        prompt = it.get("prompt") or (f"用「{it.get('genre', 'monologue')}」体裁，写一个关于" +
                                      f"{it.get('theme') or '随机主题'}的故事，第一人称，结尾要有反转。")
        kept.append({"prompt": prompt, "answer": ans, "theme": it.get("theme"),
                     "genre": it.get("genre", ""), "chars": n})

    random.Random(20261120).shuffle(kept)
    for path, rows in ((pathlib.Path(a.out), kept), (pathlib.Path(a.reject), rejected)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"入库 {len(kept)} 条 · 丢弃 {len(rejected)} 条 → {a.out}")
    if kept:
        import statistics
        print(f"  平均 {statistics.mean(r['chars'] for r in kept):.0f} 字 · "
              f"体裁分布 " + str({k: sum(1 for r in kept if r['genre'] == k) for k in ('monologue', 'dialogue')}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
