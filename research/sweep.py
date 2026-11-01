"""``research/sweep.py`` —— 矩阵 × 种子批量运行器（JSONL 落盘、可续跑）。

为什么必须是幂等可续跑的
------------------------
完整实验矩阵约 132 个 run（研究方案 4.7）。手工跑不现实；而云上优先用**抢占式**
实例（便宜），实例随时会被回收。因此：

- ``run_id = sha1(配置 + seed)``；
- 已存在于 JSONL 的 ``run_id`` 自动跳过；
- 被回收后原样重跑同一条命令，从中断处继续，不重复烧钱。

用法::

    python -m research.sweep --sweep research/sweeps/smoke.yaml \\
        --out research/results/smoke.jsonl

    python -m research.sweep --sweep research/sweeps/smoke.yaml --dry-run
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from research.jsonl import append_jsonl, read_jsonl  # noqa: E402
from research.runner import (  # noqa: E402
    CUDA_INSTALL_HINT,
    DEFAULTS,
    deep_merge,
    make_run_id,
    corpus_version_of,
    run_one,
)
from console_utf8 import enable_utf8_output


def load_sweep(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        spec = yaml.safe_load(f) or {}
    if "variants" not in spec or not spec["variants"]:
        raise ValueError(f"{path}: 缺少 variants")
    if "seeds" not in spec or not spec["seeds"]:
        raise ValueError(f"{path}: 缺少 seeds")
    return spec


def expand(spec: dict) -> list[tuple[str, str, dict, int]]:
    """展开为 (run_id, 变体名, 完整配置, seed) 列表。"""
    base = deep_merge(DEFAULTS, spec.get("defaults") or {})
    out = []
    for variant in spec["variants"]:
        name = variant.get("name")
        if not name:
            raise ValueError("每个 variant 必须有 name")
        cfg = deep_merge(base, variant.get("overrides") or {})
        cfg["_variant"] = name
        for seed in spec["seeds"]:
            out.append((make_run_id(cfg, seed), name, cfg, int(seed)))
    return out


def existing_ids(path: Path) -> dict[str, str]:
    """已完成 run 的 ``{run_id: corpus_version}``（用于幂等续跑）。

    坏行一律跳过：半行往往正是**被回收的那一次**留下的，它的 run 需要重跑而不是
    被当成"已完成"。因此这里对坏行采取「当作没做过」的保守策略，
    并且**不报错** —— 续跑路径本就要容错。

    之所以要连语料的内容版本一起返回：``run_id`` 只哈希**配置里的语料路径字符串**，
    所以在同一个路径上重建出不同内容的语料时 run_id 不变。只看 id 就会
    **静默跳过**，磁盘上留下旧语料的结果而报告毫无异常。
    """
    rows, _ = read_jsonl(path)
    return {r["run_id"]: str(r.get("corpus_version") or "")
            for r in rows if isinstance(r.get("run_id"), str)}


def already_done(done: dict[str, str], rid: str, cfg: dict) -> bool:
    """这个 run 是否可以跳过。

    ⚠️ 语料版本「**记了且不一致**」才算没做过：旧结果里根本没有这个字段，
    那是**无从判断**，必须按「做过」处理 —— 否则加这个字段的那一天，
    所有历史实验都会被判成没跑过而重跑一遍，正是本项目已经踩过的那种事故
    （见 ``research/runner.py`` 的 ``_RUN_ID_EXCLUDED_TOP_LEVEL`` 说明）。
    """
    if rid not in done:
        return False
    prev = done[rid]
    if not prev:
        return True
    return prev == corpus_version_of(cfg["data"]["corpus"])


def preflight(device: str | None) -> None:
    """启动自检：把「到底在用 GPU 还是 CPU」摆在最显眼的位置。

    为什么必须显式做这件事：两者速度差约三个数量级（S 档 pilot 在 4090 上 6 分钟，
    在 CPU 上约 58 小时）。装错 torch（例如 `torch==...+cpu`）或用错设备，
    会在几个小时后才被发现 —— 那时算力和时间已经烧掉了。
    """
    print(f"[env] python {sys.version.split()[0]}  |  torch {torch.__version__}")
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        names = ", ".join(torch.cuda.get_device_name(i) for i in range(n))
        print(f"[env] CUDA 可用：{n} 张卡  [{names}]  bf16 autocast 将开启")
        if device and str(device).startswith("cpu"):
            print("[env] ⚠️ 显式指定了 CPU，但检测到 GPU —— 确认这是你要的")
    else:
        print("[env] ❌ CUDA 不可用 —— 将只用 CPU")
        if device and str(device).startswith("cuda"):
            raise SystemExit(
                f"[env] 但指定了 --device {device}。**拒绝静默回退到 CPU**：\n"
                f"      两者速度差约三个数量级。请装 CUDA 版 torch：\n"
                f"      {CUDA_INSTALL_HINT}"
            )
        print("[env] ⚠️ 若这是 GPU 机器，说明 torch 装错了（例如 requirements.lock.txt")
        print("      里的 +cpu 变体）。pilot 在 CPU 上要约 58 小时，在 GPU 上约 2 小时。")


def main() -> None:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="矩阵 × 种子批量训练（可续跑）")
    p.add_argument("--sweep", required=True, help="sweep YAML 路径")
    p.add_argument("--out", required=True, help="结果 JSONL 路径")
    p.add_argument("--limit", type=int, default=None, help="最多再跑多少个 run")
    p.add_argument("--device", default=None, help="cpu / cuda / cuda:0")
    p.add_argument(
        "--shard",
        default=None,
        metavar="I/N",
        help="只跑第 I 片（0-based，共 N 片）。多卡时每张卡跑一个分片，"
        "4 卡就用 --shard 0/4 … --shard 3/4。分片在**过滤掉已完成项之后**切分，"
        "所以各卡不会撞车；任何一卡中断后重跑同一命令即可续上。",
    )
    p.add_argument(
        "--seeds",
        default=None,
        metavar="S1,S2,...",
        help="覆盖 sweep YAML 里的 seeds，如 3,4,5,6,7。**加跑更多种子时用它，"
        "不要复制一份配置** —— 两份配置必然各自演化，而「哪一份才是真正跑过的」"
        "是查不出来的。其余字段一律以原 YAML 为准。",
    )
    p.add_argument("--dry-run", action="store_true", help="只打印计划，不训练")
    args = p.parse_args()

    preflight(args.device)

    shard_index, shard_count = 0, 1
    if args.shard:
        try:
            i_str, n_str = args.shard.split("/")
            shard_index, shard_count = int(i_str), int(n_str)
        except ValueError as e:
            raise SystemExit(f"--shard 需形如 0/4，收到 {args.shard!r}") from e
        if shard_count < 1 or not (0 <= shard_index < shard_count):
            raise SystemExit(f"--shard 下标越界: {args.shard}")

    spec = load_sweep(Path(args.sweep))
    # 判据用 `is not None` 而不是真值判断：`--seeds ""` 是**用户明确给错了**，
    # 应当报错，而不是静默回落到 YAML 的种子（那会让人以为覆盖生效了）。
    if args.seeds is not None:
        try:
            seeds = [int(s) for s in args.seeds.replace(" ", "").split(",") if s]
        except ValueError as e:
            raise SystemExit(f"--seeds 需形如 3,4,5，收到 {args.seeds!r}") from e
        if not seeds:
            raise SystemExit(f"--seeds 解析为空：{args.seeds!r}（不给该参数即用 YAML 的种子）")
        if len(set(seeds)) != len(seeds):
            raise SystemExit(f"--seeds 有重复：{seeds}")
        # 只覆盖 seeds，其余一律以 YAML 为准 —— 见 argparse 里的说明。
        spec = dict(spec, seeds=seeds)
        print(f"[sweep] seeds 已被 --seeds 覆盖为 {seeds}")
    plan = expand(spec)
    done = existing_ids(Path(args.out))

    # ⚠️ 分片必须切 **plan**，不能切 pending。
    #
    # 切 pending 的错误：`pending` 会随着**别的分片**完成而变短，于是同一个
    # `k % shard_count` 指向的 run 会漂移。单卡看不出来；多卡下任何一次重启
    # （最常见的场景：某个分片崩了）都会让两个分片同时认领同一个 run，
    # 各自跑一遍、各 append 一行 —— 输出里出现**同一个 run_id 两行**，
    # 而 `variant_mean` 会把那个 run 算两遍，均值被悄悄拉偏。
    #
    # 切 plan 则是确定性的：分片 i 永远拥有 `plan[i::n]`，重启后归属不变，
    # 已完成的由下面的 already_done 过滤掉。
    if shard_count > 1:
        mine = [it for k, it in enumerate(plan) if k % shard_count == shard_index]
    else:
        mine = plan
    todo = [it for it in mine if not already_done(done, it[0], it[2])]

    tag = f" [分片 {shard_index}/{shard_count}]" if shard_count > 1 else ""
    # ⚠️ 「已完成」必须按**整份计划**数。原先写成 ``len(plan) - len(mine) + len(todo)``，
    #    那个式子恒等于 ``len(plan)``：一个 run 都没跑的时候也会打印「已完成 12」。
    #    而这句话正是操作者判断「这轮还要不要等」的依据 —— 打印错的进度比不打印更坏。
    #    （实测：pilot-base-s 全新开跑时打印「已完成 12」。）
    done_all = sum(1 for it in plan if already_done(done, it[0], it[2]))
    print(
        f"[sweep]{tag} {spec.get('name', 'unnamed')}: 计划 {len(plan)} 个 run，"
        f"已完成 {done_all}，本分片待跑 {len(todo)}"
    )
    for rid, name, cfg, seed in todo:
        print(f"  · {name:<22} seed={seed}  run_id={rid}")

    if args.dry_run:
        return

    if args.limit is not None:
        todo = todo[: args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n_ok = 0
    failures: list[tuple[str, int, str]] = []
    for i, (rid, name, cfg, seed) in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {name} seed={seed} …", flush=True)
        t1 = time.time()
        try:
            result = run_one(cfg, seed, device=args.device, verbose=True)
        except Exception as e:  # 单个 run 失败不应毁掉整个矩阵
            print(f"  ✗ 失败: {type(e).__name__}: {e}")
            failures.append((name, seed, f"{type(e).__name__}: {e}"))
            continue
        # 原子追加：多进程（--shard）并发写同一文件时不会互相穿插。
        # 详见 research/jsonl.py —— 文本模式的默认缓冲会把超长行拆成多次 write，
        # 从而破坏 O_APPEND 的原子性。
        append_jsonl(out_path, result)
        n_ok += 1
        print(
            f"  ✓ val_bpb={result['val_bpb']:.4f}  val_ppl={result['val_ppl']:.1f}  "
            f"non_emb={result['params']['non_embedding']:,}  "
            f"{result['wall_s']:.1f}s  {result['tokens_per_s']:.0f} tok/s  "
            f"(本 run {time.time() - t1:.1f}s)"
        )

    print(f"\n[sweep] 结束，累计耗时 {time.time() - t0:.1f}s")
    print(f"[sweep] 成功 {n_ok}/{len(todo)} → {out_path}")

    # ⚠️ 失败必须改变退出码。
    # 这里原来无条件打印「完成」—— 于是**全军覆没也会显示成完成**：
    # 实测 --device cuda 触发 ValueError 后，两个 run 全挂，
    # 输出却是「[sweep] 完成，累计耗时 0.0s」，而 jsonl 根本没建。
    # 一个 8 小时的无人值守任务如果这样收场，等于白烧一整晚还以为跑完了。
    if failures:
        print(f"[sweep] ✗ {len(failures)}/{len(todo)} 个 run 失败：")
        for fname, fseed, msg in failures[:10]:
            print(f"    · {fname} seed={fseed}: {msg}")
        if len(failures) > 10:
            print(f"    … 另有 {len(failures) - 10} 个")
        if n_ok == 0:
            raise SystemExit(
                f"[sweep] **全部 {len(failures)} 个 run 都失败了** —— 这不是「完成」，"
                f"是全军覆没，{out_path} 里一条结果都没有。\n"
                f"        先修上面第一个报错再重跑。"
            )
        raise SystemExit(
            f"[sweep] 有 {len(failures)}/{len(todo)} 个 run 失败（退出码非 0）。\n"
            f"        已成功的 {n_ok} 个已落盘；重跑同一条命令会跳过它们、只补失败的。"
        )


if __name__ == "__main__":
    main()
