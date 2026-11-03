"""审计合规语料 → 抽取式 QA（答案=原文，零 API 成本）。

输入：`D:\\_work\\audit_dedup\\<目录>\\*.txt`（版本感知去重后的 4,204 篇）
输出：jsonl，tag 按目录（内部审计 / 合规管理 / 招投标 / 律所案件 …）

切块策略
--------
审计报告/制度文档都是长文，不能整篇当答案。按「小节标题」切：
  1. 优先认 `一、二、`、`（一）`、`第N章`、`第N条`、`1.1` 这类编号开头
  2. 没有编号的，按空行切段，再把相邻段合到 300–2000 字
  3. 太短（<150 字）丢，太长（>2500 字）截

问题怎么造
----------
用「目录名 + 小节标题」拼，例如：
  「内部审计」里的小节「二、审计发现」→「在内部审计中，『二、审计发现』具体写了什么？」
答案 = 该节原文。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re

HEAD = re.compile(
    r"^\s*(?:[一二三四五六七八九十]+\s*[、.]|"
    r"[（(]\s*[一二三四五六七八九十\d]+\s*[)）]|"
    r"第\s*[一二三四五六七八九十百\d]+\s*[章节条款部分]|"
    r"\d+(?:\.\d+)+\s|\d+\s*[、.])")
MIN_SEC, MAX_SEC = 150, 2500

TAG_MAP = {
    "内部审计": "audit_internal", "内部控制": "audit_control",
    "环保案件": "audit_env", "合规管理": "audit_compliance", "履职评价": "audit_duty",
    "招投标": "tender", "律所": "lawfirm", "GML CASE": "case_gml",
    "案件-法院": "case_court", "土地框架合同": "contract_land",
    "天然气合同梳理": "contract_gas",
}


def split_sections(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    secs, title, buf = [], "（开篇）", []
    for ln in lines:
        s = ln.strip()
        if s and HEAD.match(s) and len(s) <= 50:
            if buf:
                secs.append((title, "\n".join(buf).strip()))
            title, buf = s, []
        else:
            buf.append(ln)
    if buf:
        secs.append((title, "\n".join(buf).strip()))
    #: 没有编号标题的长文：按空行切段再合并
    if len(secs) == 1 and len(secs[0][1]) > 6000:
        paras = [p.strip() for p in re.split(r"\n\s*\n", secs[0][1]) if p.strip()]
        merged, cur = [], []
        for p in paras:
            cur.append(p)
            if len("\n".join(cur)) >= 800:
                merged.append(("、".join([]) or "（正文节选）", "\n".join(cur)))
                cur = []
        if cur:
            merged.append(("（正文节选）", "\n".join(cur)))
        return merged
    return secs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\_work\audit_dedup")
    ap.add_argument("--out", default=r"docs\sft\buckets_final4\sft_audit_qa.jsonl")
    ap.add_argument("--max-per-dir", type=int, default=6000)
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    n_total = 0
    per_dir: dict[str, int] = {}
    with open(out, "w", encoding="utf-8") as fh:
        for sub in sorted([d for d in src.iterdir() if d.is_dir()]):
            base_name = sub.name.replace("_legacy", "")
            tag = TAG_MAP.get(base_name, "audit_other")
            legacy = sub.name.endswith("_legacy")
            got = 0
            for f in sorted(sub.glob("*.txt")):
                if got >= a.max_per_dir:
                    break
                try:
                    text = f.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                for title, body in split_sections(text):
                    body = re.sub(r"\n{3,}", "\n\n", body).strip()
                    if not (MIN_SEC <= len(body) <= MAX_SEC):
                        continue
                    key = hashlib.md5((base_name + title + body[:120]).encode()).hexdigest()
                    if key in seen:
                        continue
                    seen.add(key)
                    doc = f.stem[:40]
                    prompt = (f"在「{base_name}」的《{doc}》里，"
                              f"「{title[:40]}」这部分具体写了什么？请完整说明。")
                    fh.write(json.dumps({
                        "prompt": prompt,
                        "answer": body,
                        "source": f"oss:{base_name}",
                        "tag": tag + ("_legacy" if legacy else ""),
                        "reason": "公司内部审计/合规文档原文（抽节，未改写）",
                    }, ensure_ascii=False) + "\n")
                    got += 1
                    n_total += 1
            per_dir[sub.name] = got
            print(f"  {sub.name:22s} {got:6d} 条", flush=True)

    lens = []
    for line in open(out, encoding="utf-8"):
        lens.append(len(json.loads(line)["answer"]))
    lens.sort()
    p = lambda q: lens[min(len(lens) - 1, int(q * len(lens)))] if lens else 0
    print(f"\n合计 {n_total:,} 条 · 答案 p10 {p(.1)} / p50 {p(.5)} / p90 {p(.9)} 字")
    print(f"→ {out} ({out.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
