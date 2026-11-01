"""L 档种子加固臂（`pilot-l-s2`）的配置锁与可比性护栏。

这个文件守两件事，都是「不报错但结论错」的类型：

1. **`pilot-l-s2.yaml` 与 `pilot-l.yaml` 只许差一个字段**（`data.save_checkpoint_seeds`）。
   两份配置各自演化是这类项目最贵的坏习惯；而这一份之所以存在，是因为
   `run_id = sha1(配置 + seed)` 且只排除 `cost` —— 就地改 `pilot-l.yaml` 会让已入库的
   18 个 run 失去续跑判据，于是**任何人重跑 seeds 0,1,2 都会静默重跑 18 个 run ≈ 61 卡时**。
   所以差异必须被钉住：多一个字段就是 bug，不是「顺手调的」。
2. **那个差异不在训练路径上**。`save_checkpoint_seeds` 进了 `run_id`，若不实测，
   「它不影响结果」就只是读代码得到的印象 —— 而这个仓库已经被那种印象骗过。
   `save_checkpoint_ab.json` 是同配置同 seed、只换该字段、逐字段比对的产物。
"""

from __future__ import annotations

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from research.runner import DEFAULTS, deep_merge  # noqa: E402
from research.sweep import expand, load_sweep  # noqa: E402

SWEEPS = PROJECT / "research" / "sweeps"
BASE_YAML = SWEEPS / "pilot-l.yaml"
S2_YAML = SWEEPS / "pilot-l-s2.yaml"
AB_ARTIFACT = PROJECT / "research" / "results" / "save-checkpoint-ab.json"

#: 允许不同的那**一个**字段。写成常量：断言里出现两次字面量就会各自漂移。
ALLOWED_DIFF = "data.save_checkpoint_seeds"

#: 加固臂真正要跑的种子。写在这里是为了让「计划 12 个 run」这句话可被检查。
S2_SEEDS = [3, 4]


def _flat(d: dict, pre: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{pre}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def _merged(spec: dict, variant: str) -> dict:
    base = deep_merge(DEFAULTS, spec.get("defaults") or {})
    v = next(x for x in spec["variants"] if x["name"] == variant)
    return deep_merge(base, v.get("overrides") or {})


def test_s2_exists_and_is_named_after_its_file():
    spec = load_sweep(S2_YAML)
    assert spec["name"] == S2_YAML.stem, (
        "name 与文件名不一致 —— budget.py 按 name 生成成本表，错位会传导到论文"
    )


def test_s2_differs_from_pilot_l_in_exactly_one_field():
    """**核心护栏**：逐字段 diff 只允许差 `data.save_checkpoint_seeds`。"""
    a, b = load_sweep(BASE_YAML), load_sweep(S2_YAML)
    assert [v["name"] for v in a["variants"]] == [v["name"] for v in b["variants"]]
    diffs = []
    for name in [v["name"] for v in a["variants"]]:
        fa, fb = _flat(_merged(a, name)), _flat(_merged(b, name))
        for k in sorted(set(fa) | set(fb)):
            if fa.get(k, "<缺>") != fb.get(k, "<缺>"):
                diffs.append((name, k, fa.get(k, "<缺>"), fb.get(k, "<缺>")))
    keys = {k for _, k, _, _ in diffs}
    assert keys == {ALLOWED_DIFF}, (
        f"pilot-l-s2.yaml 与 pilot-l.yaml 的差异字段是 {sorted(keys)}，"
        f"只允许 {ALLOWED_DIFF}。多出来的差异会让加固臂与历史臂不可比。\n"
        f"明细：{diffs}"
    )
    assert len(diffs) == len(a["variants"]), (
        f"应是每个变体各差一处，实际 {len(diffs)} 处：{diffs}"
    )


def test_s2_saves_checkpoints_for_the_new_seeds():
    """加固臂必须给 seeds 3/4 存权重 —— 逐条预测向量没有权重就算不出来。"""
    spec = load_sweep(S2_YAML)
    saved = spec["defaults"]["data"]["save_checkpoint_seeds"]
    for s in S2_SEEDS:
        assert s in saved, f"save_checkpoint_seeds={saved} 里没有 seed {s}"


def test_s2_plan_is_twelve_runs_and_collides_with_nothing():
    """`--seeds 3,4` → 6 变体 × 2 = 12 个 run，且 run_id 与历史计划不重叠。

    重叠意味着两个名义上不同的 run 其实是同一个配置 —— 矩阵里少一格而没人看得出来。
    """
    a, b = load_sweep(BASE_YAML), load_sweep(S2_YAML)
    hist = {rid for rid, _, _, _ in expand(a)}
    plan = expand(dict(b, seeds=S2_SEEDS))
    ids = [rid for rid, _, _, _ in plan]
    assert len(plan) == 12, f"应为 12 个 run，实际 {len(plan)}"
    assert len(set(ids)) == 12, "plan 内部有重复 run_id"
    assert not (set(ids) & hist), (
        f"与历史计划撞了：{sorted(set(ids) & hist)} —— "
        f"说明配置不再只差 save_checkpoint_seeds，或种子选错了"
    )


def test_checkpoint_seeds_is_off_the_training_path():
    """A/B：同配置同 seed，只换 `save_checkpoint_seeds`，全部指标逐位相同。

    现场重跑一遍（不读产物），因为这是加固臂可比性的**前提**，不是历史记录。
    """
    from research.ab_save_checkpoint import COMPARED, run_ab

    r = run_ab(device="cpu")
    bad = [x["field"] for x in r["fields"] if not x["identical"]]
    assert r["fields_identical"], (
        f"改 save_checkpoint_seeds 竟改变了这些字段：{bad} —— "
        f"它**在训练路径上**，那样 pilot-l-s2 与 pilot-l 不可比，这 12 个 run 不能合并。"
    )
    assert len(r["fields"]) == len(COMPARED)
    assert r["checkpoint_saved_only_when_asked"], "点名了却没存（或没点名却存了）"
    assert r["probe_ran"] and r["n_probe_groups"] > 0, (
        "A/B 里探针被跳过了 —— 那这一段就没覆盖到探针路径，结论不完整"
    )


def test_ab_artifact_is_committed_and_not_stale():
    """产物必须在库里、`all_ok` 为真、且**代码指纹与当前一致**（不然它已经过期）。"""
    assert AB_ARTIFACT.is_file(), f"缺 {AB_ARTIFACT.relative_to(PROJECT)}（跑 research.ab_save_checkpoint）"
    d = json.loads(AB_ARTIFACT.read_text(encoding="utf-8"))
    assert d["all_ok"], f"产物记录的是不通过：{d}"
    assert d["fields_identical"] and d["checkpoint_saved_only_when_asked"]
    assert d["probe_ran"], "产物里探针没跑到，覆盖不全"
    from research.ab_save_checkpoint import _sha
    for rel, want in d["code_sha256"].items():
        now = _sha(PROJECT / rel)
        assert now == want, (
            f"{rel} 在 A/B 之后被改过（产物记 {want[:16]}，现在 {now[:16]}）—— "
            f"重跑 research.ab_save_checkpoint 刷新产物，别让它带着过期指纹继续当证据"
        )
