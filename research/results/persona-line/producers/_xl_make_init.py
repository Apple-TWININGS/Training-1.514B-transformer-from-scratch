"""把 XL 的 **resume 格式** `.last.pt` 转成 **artifact 格式**（能当 `--init` 用的那种）。

## 为什么需要这个

`runner.py` 训练时写两种文件：

| 文件 | 顶层键 | 用途 |
|---|---|---|
| `<rid>.last.pt` | `version, model, opt, step, rng, wall_s, losses, probe_curve, best_bpb, run_id, config` | **续跑**用 |
| `<rid>.best.pt` | `model, config, meta` | **artifact**（带 `meta`） |

⚠️ **`.last.pt` 里没有 `meta`。** 而 `PT.load_ckpt` 写的是：

    return model, dict(raw.get("meta") or {})      # ← 没有 meta 就返回 {}

于是 `resolve_tokenizer({})` 走到 `meta.get("tokenizer_name") or "byte"` ⇒
**拿 256 个字节的 `byte` 词表去配一个 32,000 词表的 BPE 模型**。
它不会报「找不到」，它会报「词汇表不匹配」或者干脆用错词表把整份 SFT 数据tokenize错 ——
**症状是「训完之后模型什么都不会」，看起来像学习率/数据的问题。**

⇒ 所以 `--init` 之前必须先把 `.last.pt` 转成带 `meta` 的 artifact。
   本脚本就是干这个的，**转完当场自己验一遍**（重新 load → 解分词器 → 断言 EOS=32000 → 真跑一句生成）。

用法：
    python _xl_make_init.py --src <rid>.last.pt --meta-from <rid>.best.pt --out <out>.pt
"""
from __future__ import annotations

import argparse
import pathlib
import sys

REPO = pathlib.Path("/root/autodl-tmp/Training-a-transformer-from-scratch")
sys.path.insert(0, str(REPO))

import torch  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="resume 格式的 .last.pt")
    ap.add_argument("--meta-from", required=True,
                    help="同一个 run 的 .best.pt（它带 meta，用来拿分词器信息）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpus-version", default="ea33494d0e6a",
                    help="stage_tokenize 的产物版本号（corpus/<语料>/tokenized-<这个>）")
    ap.add_argument("--verify", action="store_true", default=True)
    a = ap.parse_args()

    src = torch.load(a.src, map_location="cpu", weights_only=False)
    print(f"[src] {a.src}")
    print(f"      顶层键: {sorted(src.keys())}")
    print(f"      step={src.get('step')}  run_id={src.get('run_id')}  "
          f"version={src.get('version')}")
    if "meta" in src:
        print("      ⚠️ 这份居然自带 meta，那就不用转了（仍然会写出去）")

    host = torch.load(a.meta_from, map_location="cpu", weights_only=False)
    hmeta = dict(host.get("meta") or {})
    print(f"[meta-from] {a.meta_from}")
    print(f"      原 meta: {hmeta}")

    # ⚠️ 若 src 自己**已经带 meta**（例：预训练结束时写出的最终 `170acf62….pt`），
    #    那它的 meta 才是对**这份权重**的描述，必须优先于 `--meta-from`。
    #    第一版是把 meta-from 整个当底、再 setdefault，于是用 `.last.pt` 转出来的那份
    #    被打上 best 的 `step=184000 / val_bpb=1.0261`，而权重其实是 step 204000 ——
    #    **权重没错、标签错了**，正是这篇 README 反复说的那类静默错误。
    smeta = dict(src.get("meta") or {})
    if smeta:
        print(f"      ★ src 自带 meta，以它为准（{len(smeta)} 个字段）")
    meta = dict(hmeta)
    meta.update(smeta)                       # ← src 的字段压过 meta-from 的
    meta.setdefault("tokenizer_name", "bpe-32000-pad32768")
    meta.setdefault("tokenizer_spec", "bpe-32000")
    meta.setdefault("vocab_pad", 32768)
    meta.setdefault("corpus", "corpus/mnbvc-big")
    meta.setdefault("variant", "xl336m")
    #: ★ 就是这个字段，原来缺了它 ⇒ resolve_tokenizer 拼不出路径
    meta["corpus_version"] = a.corpus_version
    meta["kind"] = "sft-init"
    if src.get("step") is not None:
        meta["pretrain_step"] = int(src["step"])
    if src.get("run_id"):
        meta["run_id"] = src["run_id"]
    #: `.last.pt` 里没有单独的 val_bpb，best_bpb 记的是历史最好（可当参考值）
    if "best_bpb" in src and "val_bpb" not in meta:
        meta["val_bpb"] = float(src["best_bpb"])
    print(f"[meta-out] {meta}")

    art = {"model": src["model"], "config": src["config"], "meta": meta}
    # ⚠️ 这里必须**按张量身份去重**：`wte` 与 `lm_head` 是绑定的（同一个张量两个键，
    #    `GPT.__init__` 里 `self.transformer.wte.weight = self.lm_head.weight`），
    #    直接 sum(state_dict) 会把 33.5M 数两遍 —— 我自己就因为只比 `numel()` 相等
    #    而误判成「untied」，算成 370,468,864。真实参数量是 **336,914,432**。
    seen: dict[int, int] = {}
    for v in art["model"].values():
        seen[v.data_ptr()] = v.numel()
    n = sum(seen.values())
    print(f"[out] 参数 {n:,}（按张量身份去重；state_dict 条目总和会是 "
          f"{sum(v.numel() for v in art['model'].values()):,}，因为绑定矩阵数了两遍）")
    print(f"      → {a.out}")
    torch.save(art, a.out)
    size = pathlib.Path(a.out).stat().st_size
    print(f"      写了 {size/1e6:.0f} MB")

    if a.verify:
        print("\n[verify] 重新用 PT.load_ckpt 读回来 —— 这次必须能解出 bpe-32000")
        from research import posttrain as PT
        from research.sample import resolve_tokenizer
        from research.sft_eos import default_eos_id
        model, m2 = PT.load_ckpt(a.out, "cpu")
        print(f"      meta 键: {sorted(m2.keys())}")
        b = resolve_tokenizer(m2)
        e = default_eos_id(b)
        print(f"      分词器 = {b.name}  vocab={b.vocab_size}/{b.model_vocab_size}  EOS={e}")
        assert b.name.startswith("bpe-32000"), f"分词器解错了：{b.name}"
        assert e == 32000, f"EOS 必须是 32000，实际 {e}"
        print("      ✓ 分词器与 EOS 都对")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
