"""最终重建：cloze 用 '填空：' 前缀（与已有批次对齐 ⇒ 自动去重）。
断言改为区分「真错误」与「已知合法例外」。"""
import json
import pathlib
import sys
from collections import Counter

# GBK 控制台打不出 ⇒/✅ 会崩在最后一行汇总上，看起来像合并失败，其实是编码。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

G = pathlib.Path(r"D:\My Works\小模型语料\gen")
OUT = pathlib.Path(r"D:\My Works\小模型语料\out\sft-cont-data.json")
CLEAN = pathlib.Path(r"D:\My Works\小模型语料\out\sft-cont-data.v1-1439.json")
REPO = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
sys.path.insert(0, str(REPO))

base = json.loads(CLEAN.read_text(encoding="utf-8"))["sft"]
seen = {(x["prompt"], x["answer"]) for x in base}
added, skipped = [], 0
for f in sorted(G.glob("*.txt")):
    tag = f.stem.split("_")[0]
    cloze = (tag == "cloze")           # ★ 完形题用 '填空：' 前缀
    # ⚠️ 2026-10-10 新增两条通道。原因（实测）：续写类题面最短 78 字、平均 244 字、
    # **短题面 0 条** —— 用户在网页上打一句短话点「续写」时，输入完全在分布之外，
    # 模型只能退回问答题腔（截图里那句「我没有这个信息」就是这么来的）。
    #
    # `creal_*` 与 `cont_*` **走同一个模板但必须是不同的 tag**：
    # 模板相同（都是 `短句\n续写：`），但过采样倍率不同 —— 见 _make_oversample.py。
    # 合成一个 tag 就没法分别给倍率了。
    cont = (tag in ("cont", "creal"))  # cont_*/creal_* → `短句\n续写：`
    raw = (tag == "raw")               # raw_*.txt  → `短文本\n`（网页「原样」模板）
    n0 = len(added)
    for ln in f.read_text(encoding="utf-8").split("\n"):
        ln = ln.strip()
        if not ln or ln.count("｜") != 1:
            continue
        q, a = (s.strip() for s in ln.split("｜", 1))
        if a.startswith("答："):
            a = a[2:]
        if not a:
            continue
        if cloze:
            prompt = "填空：" + q + "\n答："
        elif cont:
            prompt = q + "\n续写："
        elif raw:
            prompt = q + "\n"
        else:
            if q.startswith("问："):
                q = q[2:]
            prompt = "问：" + q + "\n答："
        if (prompt, a) in seen:
            skipped += 1
            continue
        seen.add((prompt, a))
        added.append({"prompt": prompt, "answer": a, "kind": "continuation",
                      "subject": "note", "source": f"corpus:{tag}"})
    print(f"  {f.name:<18} 新增 {len(added)-n0:>4}")

merged = base + added
OUT.write_text(json.dumps({"sft": merged}, ensure_ascii=False, indent=1),
               encoding="utf-8", newline="\n")
print(f"\n跳过重复 {skipped}；新增 {len(added)} ⇒ 最终 {len(merged)} 条")

raw = OUT.read_bytes()
sft = json.loads(raw.decode("utf-8"))["sft"]
# 题面允许的结尾：问答/续写/接下来，加上旧续写数据的裸换行，以及 raw_ 通道的裸换行
ENDS = ("\n答：", "\n续写：", "\n接下来：", "\n")
keys_bad = bad_end = 0
kinds, subs, badch = Counter(), Counter(), Counter()
empty = same = dups = 0
s2 = set()
for x in sft:
    kinds[x["kind"]] += 1; subs[x["subject"]] += 1
    p, a = x["prompt"], x["answer"]
    if set(x) != {"prompt", "answer", "kind", "source", "subject"}: keys_bad += 1
    if not p.strip() or not a.strip(): empty += 1
    if p == a: same += 1
    if not p.endswith(ENDS): bad_end += 1
    if (p, a) in s2: dups += 1
    s2.add((p, a))
    for c in ("\u3000", "饦", "\ue000"):
        if c in p or c in a: badch[c] += 1
# 真错误：answer 以 '答：' 或 '填空：' 开头（'问：' 开头是菜谱批的已知合法例外）
真错 = [x for x in sft if x["answer"].startswith(("答：", "填空："))]
已知 = [x for x in sft if x["answer"].startswith("问：")]

print(f"\n{len(raw):,} 字节  BOM={raw[:3]==b'\xef\xbb\xbf'}  CR={raw.count(bytes([13]))}")
print(f"键异常 {keys_bad}   kind={dict(kinds)}   subject={dict(subs)}")
print(f"空 {empty}   prompt==answer {same}   重复对 {dups}   违禁 {dict(badch) if badch else 0}")
print(f"prompt 结尾异常 {bad_end}")
print(f"★ 真错误（answer 以 答：/填空： 开头）: {len(真错)}")
print(f"  已知合法例外（菜谱批的问答行当答案）: {len(已知)}  来源 {dict(Counter(x['source'] for x in 已知))}")
print("批次:", dict(Counter(x["source"] for x in sft).most_common(14)))
pl = [len(x["prompt"]) for x in sft]; al = [len(x["answer"]) for x in sft]
print(f"prompt {min(pl)}/{max(pl)}/均{sum(pl)/len(pl):.1f}   answer {min(al)}/{max(al)}/均{sum(al)/len(al):.1f}")

import torch  # noqa: E402
from research.sample import resolve_tokenizer  # noqa: E402
ck = pathlib.Path(r"D:\my_projects\_eos_evidence\sft-eos\sft-cont-eos.pt")
b = resolve_tokenizer(dict(torch.load(ck, map_location="cpu", weights_only=True).get("meta") or {}))
bad = sum(1 for x in sft for s in (x["prompt"], x["answer"]) if b.decode(b.encode(s)) != s)
print(f"分词器往返失败: {bad} / {2*len(sft)}")
ok = not (keys_bad or empty or same or dups or badch or bad or 真错 or bad_end)
print("\n结论: " + ("✅ 最终全套复核通过" if ok else "❌ 仍有真错误"))
