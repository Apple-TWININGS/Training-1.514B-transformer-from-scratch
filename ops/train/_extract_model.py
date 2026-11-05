# -*- coding: utf-8 -*-
"""从 latest.pt 抽出模型部分，存成约 6 GB 的 model-only 存档。

优化器状态（Adam 的 m/v，约 12 GB）不保存 —— 这份只用于发布 / 评测 / 出报告，
**不能续训**；要续训请用 latest.pt。

自描述：除 model 外还写入 arch / vocab / step / tokens_seen（合计几百字节），
        拿到这一个文件就能重建模型、对上分词器、写清出处，不需要再翻配置。

显存：完全不碰。map_location="cpu" + mmap=True，页按需读入；
      实测 18.2 GB 的 latest.pt 峰值 RSS ≈ 0.5 GB、秒回。
体积：1,513,627,776 × 4 B = 6.05 GB。tie=True 时 tok_emb / lm_head 是同一块张量，
      torch.save 按 storage 去重，不会翻倍。

用法：
    python /root/_extract_model.py <src.pt> <dst.pt>

退出码：0 成功 / 1 没有 model 键 / 3 磁盘余量不足（都不留 .tmp）。
"""
import pathlib
import shutil
import sys

import torch

#: 落盘前要求的最低余量 = 预计写入字节数 × 该倍数
MARGIN = 1.5


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, flush=True)
        return 2

    src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])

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

    tmp = dst.with_suffix(".tmp")
    torch.save({"model": model,
                "arch": ck.get("arch"),          #: d / n_layer / n_head / n_kv / hidden / max_seq
                "vocab": ck.get("vocab"),        #: 65536
                "step": step,
                "tokens_seen": ck.get("tokens_seen"),
                "note": "model-only archive, optimizer omitted"},
               tmp)
    tmp.replace(dst)
    print(f"  OK step={step} {dst.stat().st_size / 1e9:.2f} GB -> {dst.name}"
          f" · 余量 {shutil.disk_usage(str(dst.parent)).free/1e9:.1f}G", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
