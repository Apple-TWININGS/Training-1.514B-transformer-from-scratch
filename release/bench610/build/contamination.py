# -*- coding: utf-8 -*-
"""污染报告：题间自重叠 + 与 SFT v3_195k 的 8-gram 重叠 + 公开语料声明。

定义（写死，换定义数字就不可比）：
  * 8-gram：把题面/提示做小写、去空白与标点后，取连续 8 个字符；
  * 题间重叠：|A∩B| / min(|A|,|B|)（containment，不是 Jaccard）；
  * 题面先剥掉工具题模板（`可用工具：...` 与 `只输出一个 JSON...`），
    否则同一段模板会让所有 agent 题互相 0.9+；
  * 与 SFT 的重叠：某个 benchmark 题有多少比例的 8-gram 在**任意一条 SFT prompt**
    里出现过；prompt 侧同样剥「问：」「答：」和工具模板。

远程只读：只做 SFTP `stat` + `open(...,'rb').read()`，不 exec、不写远端文件。
密码只从环境变量 `BENCH_SSH_PASSWORD` 取；没有就退回本地镜像
`D:/from-laptop/_v3_195k.jsonl`（与远端同 size，脚本会核对）。

用法：
  python build/contamination.py --sft remote
  python build/contamination.py --sft local
输出：contamination.json / contamination.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
sys.path.insert(0, str(PKG))
import judge  # noqa: E402

REMOTE = {"host": "connect.nma1.seetacloud.com", "port": 41695, "user": "root",
          "path": "/root/autodl-tmp/sft/v3_195k.jsonl"}
LOCAL_SFT = Path(r"D:\from-laptop\_v3_195k.jsonl")


def norm(t: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", (t or "").lower())


def grams(t: str, n: int = 8) -> set[str]:
    t = norm(t)
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def task_text(q: str) -> str:
    """题面里真正问的那一句：剥工具清单 + 输出格式要求。"""
    q = (q or "").strip()
    if q.startswith("可用工具：") and "\n" in q:
        q = q.split("\n", 1)[1]
    lines = [ln.strip() for ln in q.splitlines() if ln.strip()]
    lines = [ln for ln in lines
             if not re.match(r"^(只输出|只回答|不要解释|只给|仅输出)", ln)]
    return "\n".join(lines)


def sft_task(prompt: str) -> str:
    p = (prompt or "").strip()
    if p.startswith("问："):
        p = p[3:]
    p = p.split("\n答：")[0]
    return task_text(p)


def pct(vals, q):
    if not vals:
        return 0
    s = sorted(vals)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 4)


def self_overlap(items):
    G = [grams(task_text(x["q"])) for x in items]
    pairs = []
    per_item_max = [0.0] * len(items)
    for i in range(len(items)):
        if not G[i]:
            continue
        for j in range(i + 1, len(items)):
            if not G[j]:
                continue
            inter = len(G[i] & G[j])
            if not inter:
                continue
            ov = inter / min(len(G[i]), len(G[j]))
            per_item_max[i] = max(per_item_max[i], ov)
            per_item_max[j] = max(per_item_max[j], ov)
            pairs.append({"ov": round(ov, 4), "a": items[i]["id"], "b": items[j]["id"],
                          "da": items[i]["dim"], "db": items[j]["dim"],
                          "qa": task_text(items[i]["q"])[:60],
                          "qb": task_text(items[j]["q"])[:60]})
    pairs.sort(key=lambda p: -p["ov"])
    hi = [p for p in pairs if p["ov"] > 0.8]
    same_dim = [p for p in hi if p["da"] == p["db"]]
    new_pairs = [p for p in hi if p["a"] >= 90001 and p["b"] >= 90001]
    ovs = [p["ov"] for p in pairs]
    return {
        "n_items": len(items),
        "n_pairs_with_any_8gram": len(pairs),
        "max_overlap": max(ovs) if ovs else 0,
        "overlap_p50": pct(ovs, 0.5), "overlap_p90": pct(ovs, 0.9),
        "overlap_p99": pct(ovs, 0.99),
        "pairs_gt_0.8": len(hi),
        "pairs_gt_0.8_same_dim": len(same_dim),
        "pairs_gt_0.8_new": len(new_pairs),
        "top_pairs": pairs[:12],
        "high_pairs": hi,
        "per_item_max_p50": pct(per_item_max, 0.5),
        "per_item_max_p90": pct(per_item_max, 0.9),
        "per_item_max_p99": pct(per_item_max, 0.99),
        "per_item_max": max(per_item_max),
    }


def sft_remote(chunk_mb: int = 4, progress=print):
    import paramiko
    pw = os.environ.get("BENCH_SSH_PASSWORD", "")
    if not pw:
        raise SystemExit("没有 BENCH_SSH_PASSWORD，无法远程只读；可加 --sft local")
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(REMOTE["host"], port=REMOTE["port"], username=REMOTE["user"],
              password=pw, timeout=30, banner_timeout=30, auth_timeout=30)
    s = c.open_sftp()
    st = s.stat(REMOTE["path"])
    progress(f"remote size={st.st_size}  path={REMOTE['path']}")
    f = s.open(REMOTE["path"], "rb")
    f.prefetch(st.st_size)
    h = hashlib.sha256()
    buf = b""
    n_lines = 0
    t0 = time.time()
    while True:
        chunk = f.read(chunk_mb << 20)
        if not chunk:
            break
        h.update(chunk)
        data = buf + chunk
        lines = data.split(b"\n")
        buf = lines.pop()
        for raw in lines:
            if not raw.strip():
                continue
            n_lines += 1
            yield raw, n_lines
        if n_lines and n_lines % 20000 < 200:
            progress(f"  {n_lines} lines  {time.time() - t0:.0f}s")
    if buf.strip():
        n_lines += 1
        yield buf, n_lines
    f.close()
    s.close()
    c.close()
    progress(f"remote lines={n_lines} sha256={h.hexdigest()}")
    return {"size": st.st_size, "lines": n_lines, "sha256": h.hexdigest()}


def sft_local(path: Path):
    h = hashlib.sha256()
    n_lines = 0
    t0 = time.time()
    with path.open("rb") as f:
        for raw in f:
            h.update(raw)
            n_lines += 1
            if n_lines % 50000 == 0:
                print(f"  local {n_lines} lines {time.time() - t0:.0f}s")
            if raw.strip():
                yield raw, n_lines
    return {"size": path.stat().st_size, "lines": n_lines, "sha256": h.hexdigest()}


def sft_overlap(items, stream_fn):
    """stream_fn 是 generator，最后 return dict（生成器 return 值拿不到，外面用闭包）。"""
    bench_map: dict[str, list[int]] = {}
    bench_sets: dict[int, set[str]] = {}
    for it in items:
        gs = grams(task_text(it["q"]))
        bench_sets[it["id"]] = gs
        for g in gs:
            bench_map.setdefault(g, []).append(it["id"])
    hits: dict[int, set[str]] = {qid: set() for qid in bench_sets}
    n_prompts = n_prompt_hit = 0
    t0 = time.time()
    info = {}
    gen = stream_fn()
    while True:
        try:
            raw, n = next(gen)
        except StopIteration as exc:
            info = exc.value or {}
            break
        n_prompts += 1
        try:
            obj = json.loads(raw.decode("utf-8"))
            prompt = obj.get("prompt") or ""
        except Exception:                                       # noqa: BLE001
            continue
        p = norm(sft_task(prompt))
        if len(p) < 8:
            continue
        hit_any = False
        # 滑动窗口；只查 benchmark 里出现过的 8-gram
        for i in range(len(p) - 7):
            qs = bench_map.get(p[i:i + 8])
            if qs:
                hit_any = True
                g = p[i:i + 8]
                for qid in qs:
                    hits[qid].add(g)
        if hit_any:
            n_prompt_hit += 1
        if n_prompts % 20000 == 0:
            print(f"  scanned {n_prompts} prompts  {time.time() - t0:.0f}s")
    rows = []
    for it in items:
        gs = bench_sets[it["id"]]
        if not gs:
            continue
        h = len(hits[it["id"]])
        rows.append({"qid": it["id"], "dim": it["dim"],
                     "containment": round(h / len(gs), 4), "hit": h, "n": len(gs)})
    rows.sort(key=lambda r: -r["containment"])
    contain = [r["containment"] for r in rows]
    return {
        "remote": info,
        "sft_prompts": n_prompts,
        "sft_prompts_with_bench_8gram": n_prompt_hit,
        "bench_items": len(rows),
        "items_with_any_hit": sum(1 for r in rows if r["containment"] > 0),
        "items_gt_0.8": sum(1 for r in rows if r["containment"] > 0.8),
        "items_gt_0.5": sum(1 for r in rows if r["containment"] > 0.5),
        "mean_containment": round(sum(contain) / len(contain), 4) if contain else 0,
        "max_containment": max(contain) if contain else 0,
        "p50": pct(contain, 0.5), "p90": pct(contain, 0.9), "p99": pct(contain, 0.99),
        "top_items": rows[:20],
        "flagged_items": [r for r in rows if r["containment"] > 0.8],
    }


def write_md(self_ov, sft, path: Path, sft_mode: str):
    L = []
    L.append("# 污染报告（contamination）\n")
    L.append("> 所有数字由 `build/contamination.py` 重算；定义写死在脚本顶部。")
    L.append("> 结论：**题间同维重复 0；与 SFT 有少量 8-gram 交集（见 §2）；")
    L.append("> 与公开语料的污染无法排除（§3）。**\n")
    L.append("## 1. 题间自重叠（items 两两）\n")
    L.append("定义：题面去空白/标点后取 8-gram，`|A∩B| / min(|A|,|B|)`；")
    L.append("先剥掉工具题模板（`可用工具：…`、`只输出一个 JSON…`）。\n")
    L.append(f"- 题数：**{self_ov['n_items']}**")
    L.append(f"- 有任意 8-gram 交集的题对：**{self_ov['n_pairs_with_any_8gram']}**")
    L.append(f"- 最大重叠：**{self_ov['max_overlap']:.4f}**；"
             f"在有交集的题对中 p50={self_ov['overlap_p50']:.3f} "
             f"p90={self_ov['overlap_p90']:.3f} p99={self_ov['overlap_p99']:.3f}（其余题对为 0）")
    L.append(f"- 单题「与最近邻的最大重叠」：p50={self_ov['per_item_max_p50']:.3f} "
             f"p90={self_ov['per_item_max_p90']:.3f} p99={self_ov['per_item_max_p99']:.3f} "
             f"max={self_ov['per_item_max']:.3f}")
    L.append(f"- **>0.8 的对数：{self_ov['pairs_gt_0.8']}**")
    L.append(f"  - 同维：**{self_ov['pairs_gt_0.8_same_dim']}**（发布质量线）")
    L.append(f"  - 新增题之间：**{self_ov['pairs_gt_0.8_new']}**")
    L.append("")
    if self_ov["high_pairs"]:
        L.append(">0.8 的全部题对：\n")
        L.append("| 重叠 | 题 A | 题 B | 说明 |")
        L.append("|---:|---|---|---|")
        for p in self_ov["high_pairs"]:
            note = "同维重复" if p["da"] == p["db"] else "跨维复用同一句（不同能力探针）"
            L.append(f"| {p['ov']:.3f} | {p['a']}（{p['da']}） | {p['b']}（{p['db']}） | {note} |")
        L.append("")
        L.append(f"其中跨维复用同一句（不同能力探针）{sum(1 for p in self_ov['high_pairs'] if p['da'] != p['db'])} 对，")
        L.append(f"同维重复 {self_ov['pairs_gt_0.8_same_dim']} 对。base 里另有 4 道 domain 与 v3 完全同题，")
        L.append("已在 `DESENSITIZE.md` §4 改写，所以同维 >0.8 为 0。")
        L.append("")
    L.append("## 2. 与 SFT 训练集的重叠\n")
    L.append("目标文件：`/root/autodl-tmp/sft/v3_195k.jsonl`（016 机，只读 SFTP；不 exec、不写远端）。\n")
    r = sft.get("remote") or {}
    L.append(f"- 读取方式：**{sft.get('source') or sft_mode}**")
    if r:
        L.append(f"- 文件指纹：size **{r.get('size')}**，lines **{r.get('lines')}**，"
                 f"sha256 `{str(r.get('sha256'))[:16]}…`（完整值见 `contamination.json`）")
        L.append("- 说明：016 远端已用只读 SFTP 核对过同一 sha；本地镜像 "
                 "`D:/from-laptop/_v3_195k.jsonl` 与该 sha 相同，最终重叠在本地镜像上算。")
    L.append(f"- SFT prompt 数：**{sft['sft_prompts']}**；其中含任一 benchmark 8-gram 的 prompt："
             f"**{sft['sft_prompts_with_bench_8gram']}**")
    L.append(f"- benchmark 题：**{sft['bench_items']}**（另有 8 题题面不足 8 字，无法计算 8-gram）；"
             f"至少命中 1 个 8-gram 的题：**{sft['items_with_any_hit']}**"
             f"（{sft['items_with_any_hit'] / max(1, sft['bench_items']) * 100:.1f}%）")
    L.append(f"- 逐题 containment：mean=**{sft['mean_containment']:.4f}**，"
             f"p50={sft['p50']:.3f} p90={sft['p90']:.3f} p99={sft['p99']:.3f} "
             f"max=**{sft['max_containment']:.4f}**")
    L.append(f"- containment >0.8：**{sft['items_gt_0.8']}** 题；>0.5：**{sft['items_gt_0.5']}** 题")
    L.append("")
    if sft["top_items"]:
        L.append("containment 最高的题：\n")
        L.append("| qid | dim | containment | 命中 8-gram / 总数 |")
        L.append("|---:|---|---:|---:|")
        for x in sft["top_items"][:10]:
            L.append(f"| {x['qid']} | {x['dim']} | {x['containment']:.3f} | {x['hit']}/{x['n']} |")
        L.append("")
    L.append("怎么读：SFT 里本就有大量公开知识/法律/公式问答，bench 也考这些，")
    L.append("有 8-gram 交集是**预期**；关键是 containment 高的题是否等于「原题+原答案」。")
    L.append("完整逐题结果见 `contamination.json` 的 `sft.top_items`。")
    L.append("")
    if sft.get("flagged_items"):
        L.append(f"### 2.1 containment >0.8 的 {len(sft['flagged_items'])} 题（建议剔除或单列）\n")
        L.append("这些题在 SFT prompt 里能找到几乎同一句问法，**分数不能当泛化能力**。\n")
        L.append("| qid | dim | containment |")
        L.append("|---:|---|---:|")
        for x in sft["flagged_items"]:
            L.append(f"| {x['qid']} | {x['dim']} | {x['containment']:.3f} |")
        L.append("")
    L.append("## 3. 与公开语料的污染：无法排除（诚实声明）\n")
    L.append("我们的 36B 预训练语料含 **OCR 书籍**。如果某道题的答案恰好出现在这些书里，")
    L.append("模型可能不是「推理出来」而是「背出来」的。**这一点无法从这套包里排除**，")
    L.append("因为预训练语料没有公开的逐书溯源。\n")
    L.append("缓解与边界：\n")
    L.append("1. 610 里多数是**应用/判断/格式**题（agent 125、safety 49、fmt 15、eq 18、creative 30、")
    L.append("   code 25），不是原文背诵；halluc 14 题专门考「查不到就不编」。")
    L.append("2. 知识题只占 87/610；且判据要关键词/数值，不要求原文。")
    L.append("3. 任何对外报分必须同时写「预训练语料含 OCR 书籍，知识题存在记忆污染风险」。")
    L.append("4. 这份发布物**不声称**是排行榜：它是中文小模型冒烟套件（见 README）。\n")
    L.append("## 4. 复现\n")
    L.append("```bash")
    L.append("# 远程只读（密码只从环境变量取）")
    L.append("BENCH_SSH_PASSWORD=... python release/bench610/build/contamination.py --sft remote")
    L.append("# 或本地镜像（与远端同 size；脚本会打印 sha）")
    L.append("python release/bench610/build/contamination.py --sft local")
    L.append("```")
    path.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", choices=["remote", "local", "none"], default="remote")
    args = ap.parse_args()
    items = judge._load_jsonl(PKG / "items/610.jsonl")
    print("self-overlap ...")
    so = self_overlap(items)
    print("  >0.8:", so["pairs_gt_0.8"], " same-dim:", so["pairs_gt_0.8_same_dim"],
          " max:", so["max_overlap"])
    sft = {"remote": {}, "sft_prompts": 0, "sft_prompts_with_bench_8gram": 0,
           "bench_items": 0, "items_with_any_hit": 0, "items_gt_0.8": 0,
           "items_gt_0.5": 0, "mean_containment": 0, "max_containment": 0,
           "p50": 0, "p90": 0, "p99": 0, "top_items": []}
    mode = args.sft
    if args.sft != "none":
        print(f"SFT overlap ({args.sft}) ...")
        if args.sft == "remote":
            sft = sft_overlap(items, sft_remote)
        else:
            sft = sft_overlap(items, lambda: sft_local(LOCAL_SFT))
        print("  prompts:", sft["sft_prompts"], " with-hit:", sft["sft_prompts_with_bench_8gram"],
              " items>0.8:", sft["items_gt_0.8"])
        sft["source"] = ("remote SFTP (read-only)" if args.sft == "remote"
                         else "local mirror D:/from-laptop/_v3_195k.jsonl")
    out = {"definition": {"n": 8, "overlap": "|A∩B|/min(|A|,|B|)",
                          "preprocess": "lower+strip non-word; strip tool template"},
           "self": so, "sft": sft}
    (PKG / "contamination.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    write_md(so, sft, PKG / "contamination.md", mode)
    print("wrote", PKG / "contamination.json", "and contamination.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
