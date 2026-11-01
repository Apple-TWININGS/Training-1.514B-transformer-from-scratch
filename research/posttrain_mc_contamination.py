#!/usr/bin/env python
"""直接判「mc 题面有没有进过训练」—— 不看声明，去语料里搜。

做法：每条评测题的 ``prefix``（挖空前的那段原文，均长 169 字）取两把**原文针**
（中段 60 字与 24 字），在几个流里逐块解码后搜索：

  * wiki-330m **val**   —— 题面若真出自 val，这根针必须**全部命中**（自证来源）
  * wiki-330m **train** —— 基座预训练用的就是它
  * wiki train 前 2M token —— SFT / DPO 的偏好对正是从这段挖的
  * md-mix **train**    —— CPT 的语料（另一份、8 域）

两把针一起看是为了分开「真的不在」与「在、但规范化不同」：
60 字不中而 24 字中 ⇒ 是格式差异；两把都不中 ⇒ 该流里没有这段文本。

⭐ 命中的条目会被**剔除后重算** mc_acc（读 ``mc-probe`` 的逐条命中），
因为「有 4% 的题在训练集里」这件事只有算过才知道它改不改结论。
"""
import json
import pathlib
import sys

sys.path.insert(0, ".")
from console_utf8 import enable_utf8_output                      # noqa: E402
from data.pipeline import TokenizedCorpus                        # noqa: E402
from data.tokenizers import load_bundle                          # noqa: E402

ITEMS = "research/results/pilot-l-cloze-val.json"
PROBE = "research/results/posttrain-mc-probe.json"
OUT = "research/results/posttrain-mc-contamination.json"
CHUNK = 4_000_000
OVERLAP = 256
SFT_DPO_TOKENS = 2_000_000


def needles_of(prefix: str) -> tuple[str, str]:
    """从原文中段取 60 字与 24 字两把针（中段比开头更独特：开头是条目名，会重复）。"""
    mid = len(prefix) // 2
    return prefix[mid:mid + 60], prefix[mid:mid + 24]


def scan_stream(corpus: str, name: str, split: str, needles: list[str],
                limit: int | None = None) -> list[bool]:
    """逐块解码后搜索。分块是为了不在内存里放一整个 3 亿 token 的字符串。"""
    tc = TokenizedCorpus(corpus, name)
    ids = tc.load_dtype(split)
    bundle = load_bundle(tc.dir / "tokenizer")
    n = int(ids.numel())
    if limit is not None:
        n = min(n, limit)
    hits = [False] * len(needles)
    pos = 0
    while pos < n:
        end = min(n, pos + CHUNK)
        txt = bundle.decode(ids[pos:end].tolist())
        for i, nd in enumerate(needles):
            if not hits[i] and nd and nd in txt:
                hits[i] = True
        if all(hits) or end >= n:
            break
        pos = end - OVERLAP
    del ids
    return hits


def clean_recheck(leak: set[int], n_items: int, probe_path: str) -> dict:
    """剔除泄漏条目后重算每一档的 mc_acc，并做配对 McNemar。"""
    from research.posttrain_mc import mcnemar_p, wilson_ci

    probe = json.loads(pathlib.Path(probe_path).read_text(encoding="utf-8"))["stages"]
    keep = [i for i in range(n_items) if i not in leak]
    stages = [s for s in ("base", "cpt", "sft", "dpo") if s in probe]
    out: dict = {"n_items": n_items, "n_leaked": len(leak), "n_keep": len(keep),
                 "leaked_index": sorted(leak), "stages": {}}
    for s in stages:
        h = probe[s]["hits"]
        kept = [h[i] for i in keep]
        acc = sum(kept) / max(1, len(kept))
        lo, hi = wilson_ci(sum(kept), len(kept))
        out["stages"][s] = {"acc_all": sum(h) / len(h), "acc_clean": acc,
                            "ci95_clean": [lo, hi]}
    out["pairs_clean"] = {}
    for i, x in enumerate(stages):
        for y in stages[i + 1:]:
            a = [probe[x]["hits"][j] for j in keep]
            b = [probe[y]["hits"][j] for j in keep]
            out["pairs_clean"][f"{x}-{y}"] = {
                "delta": sum(b) / len(b) - sum(a) / len(a), "p": mcnemar_p(a, b)}
    order = sorted(stages, key=lambda s: -out["stages"][s]["acc_clean"])
    out["order_clean"] = order
    out["order_all"] = sorted(stages, key=lambda s: -out["stages"][s]["acc_all"])
    return out


def main() -> int:
    enable_utf8_output()
    items = json.loads(pathlib.Path(ITEMS).read_text(encoding="utf-8"))["cloze"]
    longs = [needles_of(i["prefix"])[0] for i in items]
    shorts = [needles_of(i["prefix"])[1] for i in items]
    print(f"题面 {len(items)} 条；针长 60 / 24 字", flush=True)

    md_dirs = sorted(pathlib.Path("corpus/md-mix").glob("tokenized-*"))
    md_name = next((d.name for d in md_dirs
                    if (d / "char-of-wiki330m" / "tokenizer" / "tokenizer.json").is_file()),
                   None)
    print("md-mix 产物:", md_name, flush=True)

    targets = [
        ("corpus/wiki-330m", "char-pad32000", "val", None, "wiki val（题面应出自这里）"),
        ("corpus/wiki-330m", "char-pad32000", "train", None, "wiki train（预训练）"),
        ("corpus/wiki-330m", "char-pad32000", "train", SFT_DPO_TOKENS,
         "wiki train 前 2M token（SFT/DPO 偏好对来源）"),
    ]
    if md_name:
        targets.append(("corpus/md-mix", "char-of-wiki330m", "train", None,
                        "md-mix train（CPT 语料）"))

    res: dict = {}
    hits_long: dict[str, list[bool]] = {}
    for corpus, name, split, limit, label in targets:
        print(f"\n=== {label}  [{corpus}/{name}/{split}"
              f"{'' if limit is None else f' 前 {limit:,} token'}] ===", flush=True)
        try:
            hl = scan_stream(corpus, name, split, longs, limit)
            hs = scan_stream(corpus, name, split, shorts, limit)
        except Exception as e:
            print(f"  跳过：{type(e).__name__}: {e}", flush=True)
            res[label] = {"error": f"{type(e).__name__}: {e}"}
            continue
        hits_long[label] = hl
        res[label] = {"long_hits": sum(hl), "short_hits": sum(hs), "n": len(items),
                      "long_index": [i for i, v in enumerate(hl) if v],
                      "short_index": [i for i, v in enumerate(hs) if v]}
        print(f"  60 字针命中 {sum(hl)}/{len(items)}   24 字针命中 {sum(hs)}/{len(items)}",
              flush=True)
        if any(hl):
            print(f"  60 字针命中的题号: {[i for i, v in enumerate(hl) if v]}", flush=True)

    train_labels = [k for k in hits_long if not k.startswith("wiki val")]
    leak60 = {i for k in train_labels for i, v in enumerate(hits_long[k]) if v}
    leak24 = {i for k in train_labels for i in res[k].get("short_index", [])}
    print(f"\n训练流里 60 字针命中并集 = {len(leak60)} 条 {sorted(leak60)}", flush=True)
    print(f"训练流里 24 字针命中并集 = {len(leak24)} 条 {sorted(leak24)}", flush=True)

    clean_strict = clean_loose = None
    if pathlib.Path(PROBE).is_file():
        clean_strict = clean_recheck(leak60, len(items), PROBE)
        clean_loose = clean_recheck(leak24, len(items), PROBE)
        for tag, r in (("clean_recheck_strict", clean_strict),
                       ("clean_recheck_loose", clean_loose)):
            print(f"\n=== 剔除泄漏后重算（{tag}）：剔除 {r['n_leaked']} 条，"
                  f"剩 {r['n_keep']} 条 ===", flush=True)
            for s, d in r["stages"].items():
                print(f"  {s:5} 全 100 条 {d['acc_all']:.2f} → 干净集 {d['acc_clean']:.2f}",
                      flush=True)
            print("  次序（干净集）:", " > ".join(r["order_clean"]), flush=True)
            for k, v in r["pairs_clean"].items():
                print(f"    {k}: Δ={v['delta']:+.3f} p={v['p']:.4f}", flush=True)
    else:
        print(f"⚠️ 找不到 {PROBE} —— 只报泄漏条目，不做重算", flush=True)

    op = pathlib.Path(OUT)
    op.write_text(json.dumps(
        {"items": ITEMS, "n_items": len(items), "result": res,
         "leak_strict_index": sorted(leak60), "leak_loose_index": sorted(leak24),
         "clean_recheck_strict": clean_strict, "clean_recheck_loose": clean_loose},
        ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"\n→ {op}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
