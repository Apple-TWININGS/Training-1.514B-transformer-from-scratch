#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""事实探针评测：`docs/bench/fact_probe_120.jsonl` → 每题贪心生成 → 判分 → acc。

口径
----
· 模型加载/生成**完全复用** `ops/eval/_eval610.py`（与 `_board610_run.py` 同一条路径：
  `ev.build(ckpt)` + `ev.gen(model, tok, "问：{q}\\n答：", max_new)`），贪心 + 3-gram 去复读。
· 判分按任务书：**生成文本里包含标准答案即算对**。做了三处稳健化：
  1. 去空白、ASCII 小写；
  2. 常见繁体→简体字符映射（语料简繁混排，答案两种字形都可能出现）；
  3. 纯 ASCII 答案（数字/缩写）走「词边界」匹配，避免 "5" 命中 "15"。
  `accept` 里的任一变体命中即算对。
· 输出 JSON（含 by_dim / by_type / 逐题记录） + 同名 .jsonl。

用法
----
    python ops/eval/_fact_probe.py --ckpt /root/autodl-tmp/ckpt_v7_full/latest.pt \
        --probe docs/bench/fact_probe_120.jsonl --out /root/autodl-tmp/eval/fact_base.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import re
import sys
import time

import torch

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def _load_ev():
    """与 _board610_run.py 完全相同的复用方式（延迟到真正评测时再 import，
    这样 --dry-run 在没装 /root/repo 依赖的机器上也能校验探针）。"""
    spec = importlib.util.spec_from_file_location("ev610", REPO / "ops/eval/_eval610.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

#: 常用繁体 → 简体（只影响判分，不改生成）
T2S = str.maketrans({
    "東": "东", "樂": "乐", "麗": "丽", "維": "维", "薩": "萨", "滙": "汇", "匯": "汇",
    "廣": "广", "後": "后", "過": "过", "學": "学", "證": "证", "繒": "缯", "書": "书",
    "國": "国", "會": "会", "島": "岛", "灣": "湾", "歐": "欧", "陽": "阳", "陳": "陈",
    "劉": "刘", "張": "张", "吳": "吴", "車": "车", "門": "门", "馬": "马", "鳥": "鸟",
    "魚": "鱼", "龍": "龙", "鳳": "凤", "華": "华", "萬": "万", "與": "与", "為": "为",
    "於": "于", "這": "这", "個": "个", "們": "们", "來": "来", "時": "时", "說": "说",
    "對": "对", "開": "开", "關": "关", "實": "实", "現": "现", "發": "发", "經": "经",
    "濟": "济", "業": "业", "專": "专", "區": "区", "號": "号", "軍": "军", "農": "农",
    "醫": "医", "藥": "药", "術": "术", "藝": "艺", "節": "节", "氣": "气", "體": "体",
    "場": "场", "點": "点", "線": "线", "級": "级", "組": "组", "織": "织", "統": "统",
    "認": "认", "識": "识", "標": "标", "準": "准", "確": "确", "際": "际", "應": "应",
    "該": "该", "還": "还", "無": "无", "處": "处", "務": "务", "動": "动", "員": "员",
    "產": "产", "進": "进", "頭": "头", "長": "长", "間": "间", "問": "问", "題": "题",
    "內": "内", "兩": "两", "邊": "边", "遠": "远", "運": "运", "輸": "输", "鐵": "铁",
    "銀": "银", "錢": "钱", "貴": "贵", "買": "买", "賣": "卖", "價": "价", "貨": "货",
    "質": "质", "歲": "岁", "歷": "历", "曆": "历", "據": "据", "當": "当", "黨": "党",
    "鄧": "邓", "趙": "赵", "孫": "孙", "許": "许", "鄭": "郑", "謝": "谢", "蕭": "萧",
    "蘇": "苏", "蔣": "蒋", "盧": "卢", "葉": "叶", "鍾": "钟", "鐘": "钟", "週": "周",
    "寫": "写", "讀": "读", "聽": "听", "語": "语", "詞": "词", "詩": "诗", "畫": "画",
    "劇": "剧", "戲": "戏", "紅": "红", "綠": "绿", "藍": "蓝", "黃": "黄", "圍": "围",
    "園": "园", "陽": "阳", "陰": "阴", "雙": "双", "單": "单", "條": "条", "歲": "岁",
    "盡": "尽", "準": "准", "範": "范", "圍": "围", "寶": "宝", "豐": "丰", "臺": "台",
    "灣": "湾", "瀋": "沈", "魯": "鲁", "齊": "齐", "晉": "晋", "漢": "汉", "隋": "隋",
    "滅": "灭", "戰": "战", "爭": "争", "勝": "胜", "敗": "败", "殺": "杀", "廢": "废",
    "興": "兴", "榮": "荣", "樂": "乐", "獨": "独", "門": "门", "閉": "闭", "問": "问",
    "聞": "闻", "閒": "闲", "間": "间", "總": "总", "結": "结", "給": "给", "細": "细",
    "經": "经", "絕": "绝", "統": "统", "絲": "丝", "緊": "紧", "網": "网", "維": "维",
    "緒": "绪", "編": "编", "練": "练", "縮": "缩", "繼": "继", "續": "续", "纜": "缆",
})


def norm(s: str) -> str:
    s = (s or "").translate(T2S)
    s = re.sub(r"\s+", "", s)
    return s.lower()


def _match(ans: str, alt: str) -> bool:
    a, b = norm(ans), norm(alt)
    if not b:
        return False
    if re.fullmatch(r"[0-9a-z\.\+\-\^%]+", b):
        #: 纯 ASCII 数字/缩写：要求词边界，防止 "5" 命中 "15"
        return re.search(r"(?<![0-9a-z])" + re.escape(b) + r"(?![0-9a-z])", a) is not None
    return b in a


def score(ans: str, item: dict) -> bool:
    alts = item.get("accept") or [item["answer"]]
    return any(_match(ans, x) for x in alts)


def load_probe(path: pathlib.Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="冒烟：只跑前 N 题")
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--dry-run", action="store_true", help="不加载模型，只校验探针")
    a = ap.parse_args()

    probe_path = pathlib.Path(a.probe)
    items = load_probe(probe_path)
    if a.limit:
        items = items[:a.limit]
    n_fact = sum(1 for r in items if r.get("dim") == "fact")
    print(f"探针 {probe_path} · {len(items)} 题（fact {n_fact} / knowledge {len(items)-n_fact}）",
          flush=True)
    if a.dry_run:
        for r in items[:5]:
            print(" ", r["id"], r["dim"], r["q"][:40], "→", r["answer"])
        return 0

    ev = _load_ev()
    tok = __import__("tokenizers").Tokenizer.from_file(ev.TOK)
    t0 = time.time()
    model = ev.build(a.ckpt)
    print(f"模型 {pathlib.Path(a.ckpt).name} · "
          f"{sum(p.numel() for p in model.parameters())/1e6:.0f}M · 加载 {time.time()-t0:.0f}s",
          flush=True)

    recs = []
    t0 = time.time()
    for i, it in enumerate(items, 1):
        max_new = int(it.get("max_tok") or a.max_new)
        txt = ev.gen(model, tok, f"问：{it['q']}\n答：", max_new=max_new)
        ok = score(txt, it)
        recs.append({"id": it["id"], "dim": it.get("dim"), "type": it.get("type"),
                     "q": it["q"], "answer": it["answer"], "text": txt, "ok": ok,
                     "cls": it.get("cls")})
        if i % 20 == 0:
            acc = sum(r["ok"] for r in recs) / i
            print(f"  {i}/{len(items)} · acc {acc:.1%} · {i/(time.time()-t0):.2f} 题/s",
                  flush=True)

    def agg(rows, key):
        out = {}
        for r in rows:
            k = r.get(key) or "?"
            d = out.setdefault(k, {"n": 0, "ok": 0})
            d["n"] += 1
            d["ok"] += 1 if r["ok"] else 0
        for d in out.values():
            d["acc"] = d["ok"] / max(1, d["n"])
        return out

    ok = sum(r["ok"] for r in recs)
    summary = {
        "ckpt": str(a.ckpt), "probe": str(probe_path),
        "n": len(recs), "ok": ok, "acc": ok / max(1, len(recs)), "secs": round(time.time() - t0, 1),
        "by_dim": agg(recs, "dim"), "by_type": agg(recs, "type"), "by_cls": agg(recs, "cls"),
        "items": recs,
    }
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    with out.with_suffix(".jsonl").open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("\n=== 事实探针 ===")
    for k, d in summary["by_dim"].items():
        print(f"  {k:<10}{d['ok']:>4}/{d['n']:<4}{d['acc']:>7.1%}")
    if "type" in summary["by_type"] and len(summary["by_type"]) > 1:
        print("  按类型：" + " · ".join(
            f"{k} {d['ok']}/{d['n']}" for k, d in summary["by_type"].items()))
    print(f"  合计      {ok}/{len(recs)} = {ok/max(1,len(recs)):.1%}  → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
