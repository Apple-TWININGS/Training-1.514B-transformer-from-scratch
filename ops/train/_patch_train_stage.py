"""给 _train_1b_stream.py 加 --stages 分期训练（Base → Mid → Decay）。"""
from __future__ import annotations

import ast
import pathlib

P = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\train\_train_1b_stream.py")
s = P.read_text(encoding="utf-8")

pairs = [
    #: ① 引入调度器与加权 mixin
    ("from _shard_stream import StreamingShards  # noqa: E402",
     "from _shard_stream import StreamingShards  # noqa: E402\n"
     "from _shard_stream_weight import WeightMixin  # noqa: E402\n"
     "from _stage_schedule import parse_plan  # noqa: E402"),
    #: ② 新增参数
    ('    ap.add_argument("--log", default="<HOME>/train_1b_stream.jsonl")',
     '    ap.add_argument("--log", default="<HOME>/train_1b_stream.jsonl")\n'
     '    #: 分期训练（学 MiniCPM5 的 Base→Mid→Decay）：零额外算力，只改 LR 与配比\n'
     '    ap.add_argument("--stages", default="", help="base=0.75,mid=0.18,decay=0.07")\n'
     '    ap.add_argument("--mix", default="", help="JSON：{阶段: {profile正则: 乘数}}")\n'
     '    ap.add_argument("--mid-lr", type=float, default=0.2, help="mid 阶段 LR 系数")\n'
     '    ap.add_argument("--decay-lr", type=float, default=0.2, help="decay 起点 LR 系数")'),
    #: ③ 建完 ds 立刻装加权能力 + 解析计划
    ("    ds = StreamingShards(pathlib.Path(REMOTE_ROOT), CACHE, PEER, keep=a.keep)",
     "    ds = StreamingShards(pathlib.Path(REMOTE_ROOT), CACHE, PEER, keep=a.keep)\n"
     '    ds.__class__ = type("WeightedShards", (WeightMixin, ds.__class__), {})\n'
     "    ds._init_weights()\n"
     "    plan = parse_plan(a.stages, a.mix, a.mid_lr, a.decay_lr) if a.stages.strip() else None\n"
     "    if plan:\n"
     "        say('分期计划：' + ' → '.join(\n"
     "            f'{st.name} {st.frac*100:.0f}% (lr×{st.lr_factor:g}'\n"
     "            f'{',退火到0' if st.decay_to_zero else ''})' for st in plan.stages))"),
    #: ④ 循环里按阶段算 LR，并在阶段切换时切配比 + 存 checkpoint
    ("    seen = 0\n    loss_val = float(\"nan\")\n    for step in range(1, a.steps + 1):\n"
     "        lr_scale = min(1.0, step / max(1, a.warmup))",
     "    seen = 0\n    loss_val = float(\"nan\")\n"
     "    cur_stage = None\n"
     "    for step in range(1, a.steps + 1):\n"
     "        #: 分期：阶段内进度 → LR 系数；阶段切换 → 换配比 + 存分界 checkpoint\n"
     "        if plan:\n"
     "            st, inner, sidx = plan.locate(step, a.steps)\n"
     "            if cur_stage is not st:\n"
     "                cur_stage = st\n"
     "                summary = ds.set_weights(st.mix, seed=sidx)\n"
     "                say(f'══ 进入 {st.name} 阶段（step {step}）· LR×{plan.lr_scale(st, 0.0):g}'\n"
     "                    f'{' · 配比 ' + str(ds.weight_summary()[:4]) if st.mix else ''}')\n"
     "                if rank0() and step > 1:\n"
     "                    b = out / f'stage_{sidx}_{st.name}.pt'\n"
     "                    torch.save({'model': core.state_dict(), 'arch': ARCH,\n"
     "                                'vocab': VOCAB, 'step': step, 'tokens_seen': seen}, b)\n"
     "                    say(f'   分界 ckpt → {b}')\n"
     "            lr_scale = min(1.0, step / max(1, a.warmup)) * plan.lr_scale(st, inner)\n"
     "        else:\n"
     "            lr_scale = min(1.0, step / max(1, a.warmup))"),
]

for old, new in pairs:
    if old in s:
        s = s.replace(old, new, 1)
        print(f"✅ {old.strip().splitlines()[0][:58]}")
    else:
        print(f"⚠️ 未匹配 {old.strip().splitlines()[0][:58]}")

P.write_text(s, encoding="utf-8")
ast.parse(s)
print(f"语法 OK · {len(s):,} 字节")
