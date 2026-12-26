#!/bin/bash
#: 用 002 上的 py3.11 做一次真正的语法检查（PEP 701 的嵌套引号在 3.11 会报错）
echo "== py 版本 =="
${HOME}/miniconda3/bin/python -V
echo "== _train_1b_stream.py =="
${HOME}/miniconda3/bin/python -c "import ast; ast.parse(open('${HOME}/_chk_train.py').read()); print('语法 OK')"
echo "== _stage_schedule.py =="
${HOME}/miniconda3/bin/python -c "import ast; ast.parse(open('${HOME}/_chk_stage.py').read()); print('语法 OK')"
echo "== 调度器自测 =="
cd ${HOME} && ${HOME}/miniconda3/bin/python - <<'PY'
import sys
sys.path.insert(0, "${HOME}")
from _stage_schedule import parse_plan, apply_weights

plan = parse_plan("base=0.75,mid=0.18,decay=0.07",
                  '{"mid":{"math":2.0,"code":1.5,"book":3.0},"decay":{"math":3.0,"book":5.0}}')
print("阶段：", [(s.name, round(s.frac, 3), s.lr_factor, s.decay_to_zero) for s in plan.stages])
for step in (1, 100, 750, 800, 900, 950, 1000):
    st, inner, i = plan.locate(step, 1000)
    print(f"  step {step:4d} → {st.name:6s} 进度 {inner:.2f} LR×{plan.lr_scale(st, inner):.3f}")

items = [("math_web", "a.bin", 1_000_000_000, "r"),
         ("code_sc", "b.bin", 1_000_000_000, "r"),
         ("skypile_worker", "c.bin", 8_000_000_000, "r"),
         ("book_cs", "d.bin", 100_000_000, "r")]
w = apply_weights(items, {"math": 2.0, "code": 1.5, "book": 3.0})
tot = sum(w)
print("\nmid 阶段加权后占比：")
for (p, _f, _t, _r), x in zip(items, w):
    print(f"  {p:16s} {x/tot*100:5.1f}%")
PY
