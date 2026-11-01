"""用**已有的**分词器产物切另一份语料（继续预训练的前置步骤）。

为什么必须有这个工具
--------------------
继续预训练 = 拿一个训好的 checkpoint 去喂**新语料**。而 checkpoint 与它的分词器是
**绑死的**：权重里的嵌入表按某个 id 空间训练，换个分词器就等于把每个 token 的语义
重新洗一遍。

``stage_tokenize`` **只会重新训练**分词器（它按语料建词表），所以对「把 md-mix 喂给
一个用 wiki-330m 词表训出来的模型」这件事它帮不上忙 —— 它会造出一个**新的** char
词表（md-mix 的字符集与 wiki 不同），id 空间与 checkpoint 对不上。

⚠️ 这个错误**不会报错**：id 都在范围内、张量形状也对，训练照跑，只是每个 token
   都是错的。损失会停在「随便猜」附近（≈ log V），而人第一反应是「学习率不对」。

做法：读已有的分词器产物 → 用它 ``encode`` 新语料的每个分片 → 落盘 ``.bin`` + 写一条
manifest 登记（名字带来源，如 ``char-of-wiki330m``），于是 ``TokenizedCorpus`` 能直接读。

``--batch-chars N`` 是**可选的加速档**（默认 0 = 逐分片单次 ``encode``，行为与以前逐位相同）：
把分片切成 N 字符的小片走 ``encode_batch``，HF 的 Rust 侧会按 batch 并行。在 16 逻辑核
**且机器空闲**时复测：``char`` family 单次 **0.47–0.68 → 批量 1.77–2.29 Mchar/s**
（**×3.4–4.2**），两边 id 逐位相同。⚠️ 早先一次量到 ×6.93，那是在别的 CPU 作业同时
跑的时候 —— 单线程 ``encode`` 被抢得更狠，比值被**高估**；引用请用复测值。
⚠️ 切片会改变边界上下文，所以开启时**默认抽 4 个分片 + 最后一个分片做逐位校验**，
不一致直接抛错 —— 不然产出的是一份「id 空间没错、内容被边界切坏」的语料，而它不会报错。
挑「最后一个分片」是刻意的：它通常不满一个批次，而批处理最常错在那里。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from data.pipeline import MANIFEST_NAME, iter_shards  # noqa: E402
from data.tokenizers import load_bundle  # noqa: E402

#: ``encode_batch`` 每批最多放多少个小片（限制一次性驻留的 Encoding 对象数）。
SUB_BATCH = 256


def _verify_plan(n_shards: int, k: int, seed: int = 0) -> list[int]:
    """要逐位校验的分片下标：固定 ``seed`` 抽 ``k`` 个 **+ 必定含最后一个**。

    ⚠️ 最后那个分片通常不满一个批次（``len % batch_chars != 0``），而批处理最常
    错在那里。实测 5B 字符的语料只有 167 个分片，抽查 5 个 = 3%；一次边界错
    就污染整份产物，而它事后几乎发现不了 —— 所以抽查是保险，不是装饰。
    """
    rnd = random.Random(seed)
    idx = set(rnd.sample(range(n_shards), min(k, n_shards)))
    idx.add(n_shards - 1)
    return sorted(idx)


def _encode_long(bundle, text: str, batch_chars: int) -> list[int]:
    """切成 ``batch_chars`` 字符的小片，分批 ``encode_batch`` 后首尾相接。"""
    pieces = [text[i:i + batch_chars] for i in range(0, len(text), batch_chars)]
    out: list[int] = []
    for i in range(0, len(pieces), SUB_BATCH):
        for ids in bundle.encode_batch(pieces[i:i + SUB_BATCH]):
            out.extend(ids)
    return out


def retokenize(corpus_dir, tokenizer_dir, name, *, force: bool = False,
               batch_chars: int = 0, verify_batch: bool = True,
               verify_shards: int = 4) -> dict:
    """用 ``tokenizer_dir`` 的分词器切 ``corpus_dir`` 的全部原始分片。

    Args:
        corpus_dir: 目标语料（要有 ``manifest.json`` 与 ``raw/``）
        tokenizer_dir: **已有**的分词器产物目录（内含 ``tokenizer.json``）
        name: 登记名。**必须带来源**（如 ``char-of-wiki330m``）—— 与语料自带的分词器
            同名会让两次实验的产物互相覆盖，而它们代表完全不同的 id 空间。
        force: 已存在时是否重切
        batch_chars: >0 时走 ``encode_batch`` 加速档（见模块 docstring 的实测数）
        verify_batch: 开启加速档时是否做逐位一致性校验
        verify_shards: 除最后一个分片外，另外随机抽查几个分片

    Returns:
        manifest 里的那一条记录
    """
    root = pathlib.Path(corpus_dir)
    manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    entry0 = manifest["tokenized"].get(name)
    if entry0 and not force:
        raise FileExistsError(f"{name} 已登记在 {root/MANIFEST_NAME} 里（force=True 覆盖）")

    bundle = load_bundle(tokenizer_dir)
    out_dir = root / f"tokenized-{manifest['corpus_version']}" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ⚠️ 分词器产物必须**跟着 id 流一起落盘**。
    #    少了它，`TokenizedCorpus.byte_lengths()`（BPB 的分母）会在加载时报
    #    「No such file or directory」—— 而报错位置在字节表，看起来像语料产物坏了。
    #    它同时是自证材料：这份 id 流是**哪个**分词器切的，产物自己说得清。
    tok_out = out_dir / "tokenizer"
    tok_out.mkdir(parents=True, exist_ok=True)
    import shutil

    for f in sorted(pathlib.Path(tokenizer_dir).iterdir()):
        if f.is_file():
            shutil.copy2(f, tok_out / f.name)

    dtype = np.uint16 if bundle.model_vocab_size <= np.iinfo(np.uint16).max else np.uint32
    n_shards = len(manifest["raw_shards"])
    verify_idx = (set(_verify_plan(n_shards, verify_shards))
                  if (batch_chars and batch_chars > 0 and verify_batch) else set())
    checked: list[str] = []
    shards = []
    for si, (chunk, info) in enumerate(_iter_shards_with_info(root, manifest)):
        if batch_chars and batch_chars > 0:
            ids_list = _encode_long(bundle, chunk, batch_chars)
            if si in verify_idx:
                if ids_list != bundle.encode(chunk):
                    raise RuntimeError(
                        f"batch 编码与单次 encode 不一致（分片 {info['name']}）："
                        "切片的边界改变了结果，不能产物化。改用 batch_chars=0。")
                checked.append(info["name"])
                print(f"  ✓ 逐位校验通过 {info['name']}"
                      f"（{len(chunk):,} 字符，末批 {len(chunk) % batch_chars:,} 字符）",
                      flush=True)
            ids = np.asarray(ids_list, dtype=dtype)
        else:
            ids = np.asarray(bundle.encode(chunk), dtype=dtype)
        bin_name = info["name"].replace(".txt", f".{np.dtype(dtype).name}.bin")
        ids.tofile(out_dir / bin_name)
        shards.append({"split": info["split"], "name": bin_name,
                       "tokens": int(ids.size),
                       "bytes": len(chunk.encode("utf-8")), "chars": len(chunk)})
        print(f"  {info['name']:<18} {ids.size:>13,} tokens  "
              f"({shards[-1]['bytes'] / max(ids.size, 1):.2f} B/token)", flush=True)

    entry = {
        "tokenizer": name,
        "family": getattr(bundle, "family", "?"),
        "vocab_size": bundle.vocab_size,
        "dtype": np.dtype(dtype).name,
        "meta": {"family": getattr(bundle, "family", "?"), "name": name,
                 "vocab_size": bundle.vocab_size, "vocab_pad": bundle.model_vocab_size,
                 "vocab_source": "reused",
                 "encode_batch_chars": batch_chars,
                 "encode_batch_verified_shards": checked,
                 "trained_on": f"复用 {tokenizer_dir} 的分词器；本语料未参与训练分词器",
                 "special_tokens": list(getattr(bundle.meta, "special_tokens", []))},
        "shards": shards,
        "totals": {
            "tokens": sum(s["tokens"] for s in shards),
            "bytes": sum(s["bytes"] for s in shards),
            "train_tokens": sum(s["tokens"] for s in shards if s["split"] == "train"),
            "val_tokens": sum(s["tokens"] for s in shards if s["split"] == "val"),
            "train_bytes": sum(s["bytes"] for s in shards if s["split"] == "train"),
            "val_bytes": sum(s["bytes"] for s in shards if s["split"] == "val"),
        },
        "elapsed_s": 0.0,
        "reused_tokenizer_from": str(tokenizer_dir),
    }

    from data.pipeline import update_manifest_entry

    update_manifest_entry(root, name, entry)
    print(f"  已登记 {name} → {out_dir}")
    return entry


def _iter_shards_with_info(root, manifest):
    """``iter_shards`` 只给文本，这里连 manifest 里那条信息一起给（要用它的名字/切分）。"""
    for info in manifest["raw_shards"]:
        yield (root / "raw" / info["name"]).read_text(encoding="utf-8"), info


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="用已有分词器切另一份语料（继续预训练前置）")
    p.add_argument("--corpus", required=True)
    p.add_argument("--tokenizer-dir", required=True)
    p.add_argument("--name", required=True, help="登记名，**必须带来源**，如 char-of-wiki330m")
    p.add_argument("--force", action="store_true")
    p.add_argument("--batch-chars", type=int, default=0,
                   help=">0 时切片走 encode_batch（实测 ×3.4–4.2，见模块 docstring）")
    p.add_argument("--verify-shards", type=int, default=4,
                   help="除最后一个分片外另抽查几个分片做逐位校验")
    p.add_argument("--no-verify-batch", action="store_true",
                   help="跳过逐位一致性校验（**不建议**，校验是加速档的安全带）")
    args = p.parse_args()
    retokenize(args.corpus, args.tokenizer_dir, args.name, force=args.force,
               batch_chars=args.batch_chars, verify_batch=not args.no_verify_batch,
               verify_shards=args.verify_shards)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
