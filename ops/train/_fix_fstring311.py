"""修 Python 3.11 不支持的嵌套引号 f-string（PEP 701 是 3.12 才允许）。"""
from __future__ import annotations

import pathlib

P = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\train\_train_1b_stream.py")
s = P.read_text(encoding="utf-8")

old1 = """        say('分期计划：' + ' → '.join(
            f'{st.name} {st.frac*100:.0f}% (lr×{st.lr_factor:g}'
            f'{',退火到0' if st.decay_to_zero else ''})' for st in plan.stages))"""
new1 = """        def _one(x):
            tail = ',退火到0' if x.decay_to_zero else ''
            return (f'{x.name} {x.frac*100:.0f}% (lr×{x.lr_factor:g}{tail})')
        say('分期计划：' + ' → '.join(_one(x) for x in plan.stages))"""

old2 = """                say(f'══ 进入 {st.name} 阶段（step {step}）· LR×{plan.lr_scale(st, 0.0):g}'
                    f'{' · 配比 ' + str(ds.weight_summary()[:4]) if st.mix else ''}')"""
new2 = """                mix_txt = (' · 配比 ' + str(ds.weight_summary()[:4])) if st.mix else ''
                say(f'══ 进入 {st.name} 阶段（step {step}）· '
                    f'LR×{plan.lr_scale(st, 0.0):g}{mix_txt}')"""

for old, new in ((old1, new1), (old2, new2)):
    if old in s:
        s = s.replace(old, new, 1)
        print("✅ 修好一处")
    else:
        print("⚠️ 未匹配：", old.splitlines()[0][:60])

P.write_text(s, encoding="utf-8")
print("写出", len(s), "字节")
#: 用 3.11 的口径做一次编译检查（compile 不支持 version 参数，这里退而检查是否还有
#: 同类引号嵌套：f'...{' 或 f"...{" 这种模式）
bad = [ln for ln in s.splitlines() if ("f'" in ln and "{'" in ln) or ('f"' in ln and '{"' in ln)]
print("残留可疑行：", len(bad))
for b in bad:
    print("  ", b.strip()[:100])
