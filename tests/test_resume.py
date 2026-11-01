"""断点续跑：中断后接着跑，必须与「一次跑完」等价。

为什么这个功能是必需的
----------------------
预训练 runner 原先**只在跑完存一次盘**。实测一次已经跑到 143,000/150,000 步的
run 被 A800 余额关机打断 —— 约 ¥94 直接蒸发，一个权重都没留下。要开 24 小时以上
的长跑（XL/1B 档），没有续跑就是赌博。

这个文件守住四件事
------------------
1. 续跑**真的从中断处接着跑**，不是从头重来 ——
   ⚠️ 只断言「权重一致」是抓不住这个 bug 的：从头重跑同样步数、同一种子，
   权重也会一致。所以这里**数 `get_batch` 被调用的次数**（中断在 6、总共 12 步，
   续跑只该再调 6 次）。
2. 结果与一次跑完**逐位相同**（RNG 恢复得对）。
3. `runtime` 段**不进 run_id 哈希** —— 否则加一个 save_every 会让全部历史 run_id
   变掉，`existing_ids` 以为那些实验没跑过，于是整批重跑（本仓库改价格时踩过一次）。
4. 没有 checkpoint 时 resume 要**安静地从头跑**，而不是崩。
"""

from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import pytest  # noqa: E402
import torch  # noqa: E402

from research import runner as R  # noqa: E402
from research.runner import DEFAULTS, deep_merge  # noqa: E402


def _tiny_cfg(**over) -> dict:
    """最小可跑配置：12 步、2 层、64 维，探针关掉。

    步数刻意取 12（而不是 4）：中途要落一次盘、还要在 6 与 12 两个点评测。
    """
    base = {
        "model": {"n_layer": 2, "n_head": 2, "n_embd": 64, "block_size": 64},
        "train": {"steps": 12, "batch": 2, "warmup_steps": 2, "eval_every": 6},
        "data": {"corpus": "docs/reports/training_data.txt", "tokenizer": "char", "seq_len": 64,
                 "eval_windows": 2, "probes": False, "save_checkpoint_seeds": [0]},
    }
    return deep_merge(deep_merge(DEFAULTS, base), over)


class _Crash(RuntimeError):
    """用来在指定步模拟「进程被杀」。"""


def _params(path) -> list[torch.Tensor]:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    return [v.clone() for v in raw["model"].values()]


# ---------------------------------------------------------------- 1 + 2
def test_resume_continues_and_matches_straight_run(tmp_path, monkeypatch):
    """续跑必须**从中断处**接上，且结果与一次跑完**逐位相同**。"""
    monkeypatch.setattr(R, "CHECKPOINT_ROOT", tmp_path / "ckpt")
    ck_dir = tmp_path / "ckpt" / "runs"

    # ---- A：一次跑完 12 步 ----
    cfg = _tiny_cfg(runtime={"save_every": 6, "resume": False})
    ra = R.run_one(cfg, 0)
    pa = _params(ra["checkpoint"])
    last = ck_dir / f"{ra['run_id']}.last.pt"
    assert last.is_file(), "save_every=6 应当在 step 6 落盘一次"
    assert torch.load(last, map_location="cpu", weights_only=False)["step"] == 12

    # 清掉 last：下面要模拟「跑到一半被打断」，不是「接着一个跑完的存档」
    last.unlink()

    # ---- B1：跑到 step 6 就被杀（用 lr_at 在 step 6 抛错模拟）----
    real_lr_at = R.lr_at

    def die_at_6(step, *a, **kw):
        if step >= 6:
            raise _Crash("模拟进程被杀")
        return real_lr_at(step, *a, **kw)

    monkeypatch.setattr(R, "lr_at", die_at_6)
    with pytest.raises(_Crash):
        R.run_one(cfg, 0)
    monkeypatch.setattr(R, "lr_at", real_lr_at)
    st = torch.load(last, map_location="cpu", weights_only=False)
    assert st["step"] == 6, f"被打断时存档应是 step 6，实为 {st['step']}"

    # ---- B2：续跑。⚠️ 数 get_batch 的调用次数才是「真的接上了」的证据 ----
    calls = {"n": 0}
    real_get_batch = R.get_batch

    def counting_get_batch(*a, **kw):
        calls["n"] += 1
        return real_get_batch(*a, **kw)

    monkeypatch.setattr(R, "get_batch", counting_get_batch)
    rb = R.run_one(_tiny_cfg(runtime={"save_every": 6, "resume": True}), 0)
    monkeypatch.setattr(R, "get_batch", real_get_batch)

    assert calls["n"] == 6, (
        f"续跑只该再取 6 批数据（step 6..11），实际取了 {calls['n']} 批 —— "
        f"等于 {calls['n']} 步。取满 12 批说明它**从头重跑了**，续跑没生效。"
    )
    pb = _params(rb["checkpoint"])
    assert len(pa) == len(pb)
    for i, (x, y) in enumerate(zip(pa, pb)):
        assert torch.equal(x, y), (
            f"第 {i} 个张量与一次跑完不一致 —— RNG 没恢复对，"
            f"续跑与整跑不再等价（最大差 {(x - y).abs().max().item():.3e}）"
        )


# ---------------------------------------------------------------- 3
def test_runtime_section_does_not_change_run_id():
    """`runtime` 必须不进 run_id —— 否则加旋钮会让历史实验整批重跑。

    这是那条注释（`_RUN_ID_EXCLUDED_TOP_LEVEL`）的可执行版本：
    改价格时踩过一次，同一个坑不该以另一种形式再踩一次。
    """
    a = make_cfg = _tiny_cfg()
    b = _tiny_cfg(runtime={"save_every": 999, "resume": True})
    assert R.make_run_id(a, 0) == R.make_run_id(b, 0), (
        "runtime 段影响了 run_id：加一个 save_every 就等于把所有历史 run 标记成"
        "「没跑过」，sweep 会把它们全部重跑"
    )
    # 反过来：真正影响训练结果的东西**必须**变 run_id（否则两次不同的实验会被
    # 当成同一个 run 而互相跳过）
    c = _tiny_cfg(train={"steps": 13})
    assert R.make_run_id(a, 0) != R.make_run_id(c, 0), "steps 变了 run_id 却没变"


def test_cost_section_still_excluded():
    """顺手守住另一条已有约定：cost 也不进 run_id。"""
    assert R.make_run_id(_tiny_cfg(), 0) == R.make_run_id(
        _tiny_cfg(cost={"price_per_gpu_hour": 99.0, "assumed_tflops": 1.0}), 0)


# ---------------------------------------------------------------- 4
def test_resume_without_checkpoint_runs_from_scratch(tmp_path, monkeypatch):
    """没有存档时 resume 要**安静地从头跑**，而不是崩 —— 首次运行就是这个状态。"""
    monkeypatch.setattr(R, "CHECKPOINT_ROOT", tmp_path / "ckpt")
    res = R.run_one(_tiny_cfg(runtime={"save_every": 6, "resume": True}), 0)
    assert res["checkpoint"] is not None
    # 从头跑完 12 步 ⇒ 末次存档的 step 就该是 12
    last = tmp_path / "ckpt" / "runs" / f"{res['run_id']}.last.pt"
    assert torch.load(last, map_location="cpu", weights_only=False)["step"] == 12


def test_periodic_checkpoint_carries_what_resume_needs(tmp_path, monkeypatch):
    """存档必须带齐 model/opt/step/rng —— 少任何一样都续不上。"""
    monkeypatch.setattr(R, "CHECKPOINT_ROOT", tmp_path / "ckpt")
    res = R.run_one(_tiny_cfg(runtime={"save_every": 4, "resume": False}), 0)
    last = tmp_path / "ckpt" / "runs" / f"{res['run_id']}.last.pt"
    raw = torch.load(last, map_location="cpu", weights_only=False)
    for k in ("model", "opt", "step", "rng", "config", "run_id"):
        assert k in raw, f"存档缺 {k} —— 续跑会失败或静默从头跑"
    assert raw["rng"].get("torch") is not None, "没有 RNG 状态就恢复不出同一批数据"
    assert raw["opt"], "没有优化器状态，续跑等于换了一次新的 AdamW"
    # 优化器状态必须真的是「有动量的」——否则上面这条断言形同虚设
    st = raw["opt"]["state"]
    assert st and any("exp_avg" in v for v in st.values())


def test_save_resume_is_atomic(tmp_path):
    """落盘必须原子：被强杀时不能留下半个 checkpoint。

    半个 checkpoint 比没有更坏 —— 它看起来是可用的，恢复时会安静地加载坏权重。
    """
    p = tmp_path / "x.last.pt"
    R.save_resume(p, {"step": 1, "model": {}})
    assert p.is_file()
    assert not (tmp_path / "x.last.pt.tmp").exists(), "临时文件应当被 rename 掉"
    R.save_resume(p, {"step": 2, "model": {}})
    assert torch.load(p, map_location="cpu", weights_only=False)["step"] == 2
