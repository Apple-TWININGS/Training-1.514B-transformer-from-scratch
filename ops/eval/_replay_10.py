r"""抽 10 条历史问答，用同一臂、贪婪解码复跑，看现在还能不能复现（证据）。

为什么能复现
------------
历史截图里绝大多数是 **temp=0（贪婪）**，贪婪解码是确定性的：同一份权重 + 同一段提示词，
逐字一致。所以"能不能复现"等价于"现在的权重/提示词构造是否和历史那次相同"。
如果现在对不上，原因只可能是这三者之一：
  ① 权重换过（同一 arm 键指向不同文件）；
  ② 提示词构造变了（人设前缀/模板/双「问：」）；
  ③ 上限或停止规则变了（我们刚把 M500L/N336 的上限从 48 提到 256）。

做法
----
从 `docs/evidence-20261030/shen_qa.json`（86 条逐字提取）里挑 10 条长回答（≥50 token），
按记录里的 arm 原样复跑，算字符级相似度（difflib），落成证据 md。

用法
----
    python ops/eval/_replay_10.py --dry     # 只看挑了哪 10 条
    python ops/eval/_replay_10.py           # 真跑
"""
from __future__ import annotations

import argparse
import difflib
import json
import pathlib
import time
import urllib.error
import urllib.request

SRC = pathlib.Path("docs/evidence-20261030/shen_qa.json")
OUT = pathlib.Path("docs/evidence-20261030")
URL = "http://127.0.0.1:8765/chat/stream"


def norm_prompt(p: str) -> str:
    """把截图里显示的题面还原成"用户真的敲进去的那句话"。

    * 去掉行首的 `问：`（页面卡片自己会加）；
    * 去掉尾巴的 `[模板：…]`（那是卡片的标签，不是题面）。
    """
    s = p.strip()
    if s.startswith("问："):
        s = s[2:]
    s = s.replace("   [模板：问/答]", "").replace("   [模板：续写]", "")
    s = s.replace(" [模板：问/答]", "").replace(" [模板：续写]", "")
    return s.strip()


def call(model: str, prompt: str, temp: float = 0.0, n: int = 256,
         no_persona: bool = False, url: str = URL) -> dict:
    body = {"model": model, "prompt": prompt, "n": n, "no_repeat": 3,
            "rep_penalty": 1.15, "tpl": "qa", "temp": temp,
            "top_p": 0.9, "top_k": 40, "history": []}
    if no_persona:
        body["no_persona"] = True
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    text, meta, err = "", {}, ""
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                o = json.loads(raw)
                if o.get("t") == "d":
                    text += o.get("v") or ""
                elif o.get("t") == "end":
                    text = o.get("text") or text
                    meta = o.get("meta") or {}
                elif o.get("t") == "err":
                    err = str(o.get("error"))
    except urllib.error.HTTPError as e:
        err = f"HTTP {e.code}: {e.read(200).decode('utf-8', 'replace')}"
    return {"text": text, "error": err, "wall_s": round(time.time() - t0, 1),
            "n_tokens": meta.get("n_tokens"), "stop_why": meta.get("stop_why"),
            "decode_s": meta.get("decode_s"), "model": meta.get("model")}


def page_arms() -> set[str]:
    """页面 MODELS 里真实存在的臂键（解析 `webchat.py`，避免发到不存在的臂拿 400）。"""
    import re
    s = pathlib.Path("ops/chat/webchat.py").read_text(encoding="utf-8")
    i = s.find("MODELS = {")
    return set(re.findall(r'^\s{4}"([^"]+)":', s[i:], re.M)) - {"cont", "eos"}


def pick(recs: list[dict], k: int = 10) -> list[dict]:
    arms = page_arms()
    long_ones = [r for r in recs
                 if (r["tokens"] or 0) >= 50 and r["arm"] in arms]
    long_ones.sort(key=lambda r: -(r["tokens"] or 0))
    # 按 token 降序均匀取，保证覆盖不同臂与不同长度
    step = max(1, len(long_ones) // k)
    return long_ones[::step][:k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=URL, help="页面地址（worker 版在 8766）")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--no-persona", action="store_true",
                    help="不注入人设前缀（历史截图很可能就是这样跑的）")
    args = ap.parse_args()

    recs = json.loads(SRC.read_text(encoding="utf-8"))
    picks = pick(recs, args.k)
    print(f"候选 {len([r for r in recs if (r['tokens'] or 0) >= 50])} 条（≥50 token），挑 {len(picks)} 条")
    for i, r in enumerate(picks, 1):
        print(f"  {i:2d}. {r['arm']:<14} {r['tokens']:>4} token  {r['file'][:26]:28} "
              f"{norm_prompt(r['prompt'])[:34]!r}")
    if args.dry:
        return 0

    rows = []
    for i, r in enumerate(picks, 1):
        prompt = norm_prompt(r["prompt"])
        got = call(r["arm"], prompt, no_persona=args.no_persona, url=args.url)
        sim = difflib.SequenceMatcher(None, r["answer"], got["text"]).ratio() if got["text"] else 0.0
        rows.append({"no": i, "file": r["file"], "arm": r["arm"],
                     "prompt": prompt, "old_answer": r["answer"], "old_tokens": r["tokens"],
                     "new_answer": got["text"], "new_tokens": got["n_tokens"],
                     "new_stop": got["stop_why"], "sim": round(sim, 3),
                     "error": got["error"], "wall_s": got["wall_s"]})
        flag = "同" if sim > 0.98 else ("近似" if sim > 0.6 else "不同")
        print(f"  [{i}/{len(picks)}] {r['arm']:<14} 旧 {r['tokens']:>3} → 新 {got['n_tokens']} "
              f"sim={sim:.2f} {flag}  {(got['text'] or got['error'])[:40]!r}", flush=True)

    data = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "url": URL,
            "note": "temp=0 贪婪复跑；sim = difflib 字符级相似度", "rows": rows}
    (OUT / "replay10.json").write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    lines = ["# 历史问答能否复现：抽 10 条贪婪复跑（2026-10-30）", "",
             f"页面 `{URL}`，`temp=0`（贪婪，确定性），n=256；相似度 = difflib 字符级。", "",
             "| # | 臂 | 旧 token | 新 token | 相似度 | 旧答案 | 新答案 |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        old = (r["old_answer"] or "").replace("\n", " ").replace("|", "\\|")[:60]
        new = (r["new_answer"] or r["error"]).replace("\n", " ").replace("|", "\\|")[:60]
        lines.append(f"| {r['no']} | {r['arm']} | {r['old_tokens']} | {r['new_tokens']} | "
                     f"{r['sim']:.2f} | {old} | {new} |")
    same = sum(1 for r in rows if r["sim"] > 0.98)
    near = sum(1 for r in rows if 0.6 < r["sim"] <= 0.98)
    lines += ["", "## 汇总", "",
              f"* 逐字一致（sim>0.98）：**{same}/{len(rows)}**",
              f"* 近似（0.6–0.98）：{near}/{len(rows)}",
              f"* 明显不同：{len(rows) - same - near}/{len(rows)}", ""]
    (OUT / "replay10.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"产物：{OUT}/replay10.json · {OUT}/replay10.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
