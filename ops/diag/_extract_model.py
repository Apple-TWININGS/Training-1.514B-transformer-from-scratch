# -*- coding: utf-8 -*-
"""从 latest.pt 抽出模型部分，存成约 6 GB 的 model-only 存档。

优化器状态（Adam 的 m/v，约 12 GB）不保存 —— 这份只用于发布 / 评测 / 出报告，
**不能续训**；要续训请用 latest.pt。

自描述：除 model 外还写入 arch / vocab / step / tokens_seen / wrappers_stripped
        （合计几百字节），拿到这一个文件就能重建模型、对上分词器、写清出处。

键名前缀：训练时模型被 DDP 和 torch.compile 各包了一层，state_dict 的键长这样 ——
            module._orig_mod.tok_emb.weight
        默认原样保留（与 latest.pt 完全一致，评测脚本照旧能用）；
        加 --strip 才去掉这两层包装，得到 tok_emb.weight，适合对外发布。

用法：
    python <HOME>/_extract_model.py <src.pt> <dst.pt>
    python <HOME>/_extract_model.py --strip <src.pt> <dst.pt>   # 剥掉 module./_orig_mod.

显存：完全不碰。map_location="cpu" + mmap=True，页按需读入；
      实测 18.2 GB 的 latest.pt 峰值 RSS ≈ 0.5 GB、6 秒出头。
体积：1,513,627,776 × 4 B = 6.05 GB。tie=True 时 tok_emb / lm_head 是同一块张量，
      torch.save 按 storage 去重，不会翻倍。

退出码：0 成功 / 1 没有 model 键 / 2 参数不对 / 3 磁盘余量不足（都不留 .tmp）。
"""
import pathlib
import shutil
import sys

import torch

#: 落盘前要求的最低余量 = 预计写入字节数 × 该倍数
MARGIN = 1.5

#: 训练包装层加的前缀，按「长的优先」剥
WRAPPERS = ("module.", "_orig_mod.")


def strip_one(key: str) -> str:
    """反复剥掉 module. / _orig_mod.，直到不能再剥。"""
    while True:
        for p in WRAPPERS:
            if key.startswith(p):
                key = key[len(p):]
                break
        else:
            return key


def strip_keys(sd: dict) -> tuple[dict, int]:
    """返回 (剥好的 state_dict, 改了几个键名)。键名冲突直接抛错。"""
    out: dict = {}
    changed = 0
    for k, v in sd.items():
        nk = strip_one(k)
        if nk in out:
            raise KeyError(f"剥离前缀后键名冲突：{nk}（来自 {k}）")
        if nk != k:
            changed += 1
        out[nk] = v
    return out, changed


def main() -> int:
    do_strip = "--strip" in sys.argv
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(pos) < 2:
        print(__doc__, flush=True)
        return 2
    src, dst = pathlib.Path(pos[0]), pathlib.Path(pos[1])

    #: 先看盘再接活，宁可跳过也不写半截
    est = src.stat().st_size / 3.0
    need = int(est * MARGIN)
    free = shutil.disk_usage(str(dst.parent)).free
    if free < need:
        print(f"  ERR 磁盘余量不足：free={free/1e9:.1f}G need={need/1e9:.1f}G", flush=True)
        return 3

    ck = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
    step = ck.get("step", -1)
    model = ck.get("model") or ck.get("model_state") or {}
    if not model:
        print(f"  ERR 没有 model 键，keys={list(ck.keys())[:8]}", flush=True)
        return 1

    note = "model-only archive, optimizer omitted"
    if do_strip:
        try:
            model, changed = strip_keys(model)
        except KeyError as exc:
            print(f"  ERR {exc}", flush=True)
            return 1
        print(f"  strip: 剥掉包装前缀 {changed}/{len(model)} 个键", flush=True)
        note += ", ddp+compile wrappers stripped"

    tmp = dst.with_suffix(".tmp")
    torch.save({"model": model,
                "arch": ck.get("arch"),          #: d / n_layer / n_head / n_kv / hidden / max_seq
                "vocab": ck.get("vocab"),        #: 65536
                "step": step,
                "tokens_seen": ck.get("tokens_seen"),
                "wrappers_stripped": do_strip,
                "note": note},
               tmp)
    tmp.replace(dst)
    print(f"  OK step={step} {dst.stat().st_size / 1e9:.2f} GB -> {dst.name}"
          f" · 余量 {shutil.disk_usage(str(dst.parent)).free/1e9:.1f}G", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
