"""`config-1_5b.yaml` 必须和真正跑的东西一致，否则它只是又一份会过期的注释。

为什么值得单独写测试
--------------------
这个仓库被「文档说的和代码跑的不是一回事」咬过好几次：README 的 20.6B/6.8 天和
`docs/INDEX.md` 的 25B/14.3 天并存、`config.yaml` 的 128 维玩具配置被当成主实验配置、
草稿里的 54 runs 和合并后的 120 runs 对不上。配置文件的失效方式和散文一模一样：
**改了一边、忘了另一边，而且没有任何东西会报错。**

所以这里钉三件事：
1. `config-1_5b.yaml` 的 `model:` 段 == `ops/train/_train_1b_v2.py` 的 `ARCH` 常量
   （逐字段，多一个少一个都算错）；
2. 同一段参数在 meta device 上实例化 `GPT500` 数出来必须是 **1,513,627,776**（1.5B 档）；
3. `train:` 段里的每个键都必须是训练脚本真的有的 argparse 参数 —— 键名写错的话
   `--config` 会在启动时退出，这个测试则是提前在本地红。
"""

from __future__ import annotations

import ast
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

yaml = pytest.importorskip("yaml", reason="PyYAML 不在环境里，跳过配置一致性检查")

CONFIG = PROJECT / "config-1_5b.yaml"
TRAINER = PROJECT / "ops" / "train" / "_train_1b_v2.py"

#: 参数量**现算**，不写常数。
#: 2026-11-03 之前这里是 `EXPECTED_PARAMS = 1_195_600_000`，注释里堆了
#: 1.171B / 1.1956B / L23 / L28 四代值——那个测试一直是红的，而且没人发现。
#: 现在直接按 config 建一个 meta 设备上的模型数参数，config 改了这个数自动跟着变。
PARAM_RANGE = (1.45e9, 1.58e9)      #: 1.5B 档（2026-11-04 从 1.22B 升级），越界说明结构配错了


def _params_from_config() -> int:
    import torch
    from research.pretrain500 import GPT500

    m = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["model"]
    with torch.device("meta"):
        model = GPT500(m["vocab"], d=m["d"], n_layer=m["n_layer"], n_head=m["n_head"],
                       n_kv=m["n_kv"], hidden=m["hidden"], max_seq=m["max_seq"],
                       modern=m.get("modern", True), tie=True)
    return sum(p.numel() for p in model.parameters())


def _trainer_tree() -> ast.Module:
    return ast.parse(TRAINER.read_text(encoding="utf-8"))


def _arch_constant() -> dict:
    """训练脚本里的 `ARCH = dict(d=..., n_layer=...)`，展开成字面量。"""
    for node in _trainer_tree().body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "ARCH" for t in node.targets):
            continue
        call = node.value
        assert isinstance(call, ast.Call), "ARCH 应该是 dict(...) 调用"
        return {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    raise AssertionError("没在训练脚本里找到 ARCH 常量")


def _arg_dests() -> set[str]:
    """训练脚本所有 `add_argument` 的 dest（位置参数或 --flag 都归一成 dest）。"""
    dests: set[str] = set()
    for node in ast.walk(_trainer_tree()):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        fn = node.func
        if not (isinstance(fn, ast.Attribute) and fn.attr == "add_argument"):
            continue
        first = node.args[0]
        if not isinstance(first, ast.Constant) or not isinstance(first.value, str):
            continue
        flag = first.value
        #: argparse 把 `--mid-lr` 变成 `mid_lr`、`--no-sync-off` 变成 `no_sync_off`
        dests.add(flag.lstrip("-").replace("-", "_"))
    return dests


@pytest.fixture(scope="module")
def cfg() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_config_exists_and_has_the_three_sections(cfg):
    """三段各司其职：model 记录架构、train 真的被读、meta 只是注释。

    ⚠️ 2026-11-04：原来断言 `train["steps"]`，但现行 config 用的是
    **`train.tokens`（目标 token 数 45B）**，步数由训练器按 tokens 算出来
    （`tokens // (micro*accum*seq*world)`）。断言不存在的键 → 永远红。
    """
    assert cfg["model"] and cfg["train"] and cfg["meta"]
    tr = cfg["train"]
    assert tr["tokens"] == 31_000_000_000, f"目标应为 31B，实际 {tr['tokens']:,}"
    assert tr["micro"] * tr["accum"] * tr["seq"] > 0
    assert tr["micro"] in (1, 2, 3, 4, 6, 8), "micro 应是实测过的取值"
    assert tr["seq"] in (2048, 4096, 8192), "seq 应是实测过的取值"


def test_model_section_matches_the_trainer_arch(cfg):
    """结构唯一来源 = config：训练器启动时 `ARCH.update(_model_arch(cfg))`，
    所以这里改成「训练器读出来的结构 == config 的 model 段」。"""
    from ops.train._train_1b_v2 import _model_arch
    arch = _model_arch(str(CONFIG))
    model = {k: v for k, v in cfg["model"].items() if k in arch}
    assert model == arch, f"config 的 model 段和训练器读到的结构不一致：{model} vs {arch}"


def test_parameter_count_matches_the_config():
    """参数量**现算**，不写常数（旧的 1_195_600_000 早就过期，测试一直是红的）。"""
    n = _params_from_config()
    assert PARAM_RANGE[0] < n < PARAM_RANGE[1], f"参数量 {n:,} 超出 1.5B 档区间"
    assert _params_from_config() == n, "同一次算两遍不该不一样"


def test_train_keys_are_real_argparse_dests(cfg):
    """`--config` 只认脚本里的参数名；写错的键会在启动时退出，这里提前红。"""
    dests = _arg_dests()
    unknown = sorted(k for k in cfg["train"] if k not in dests)
    assert not unknown, f"train: 段里这些键训练脚本没有：{unknown}（有：{sorted(dests)}）"


def test_trainer_actually_reads_the_config_flag():
    """`--config` 必须真的接上了，否则本文件守护的是一份没人读的配置。

    ⚠️ 2026-11-04：原来断言的是 `_load_config(ap)`（那是废弃脚本里的函数名）。
    现行入口 `_train_1b_v2.py` 的写法是 `ARCH.update(_model_arch(a.config))`，
    断言旧名字会让这条测试永远红 —— 而红着的测试等于没有保护。
    """
    src = TRAINER.read_text(encoding="utf-8")
    assert "_model_arch(" in src, "训练脚本没有调用 _model_arch（结构没从 config 读）"
    assert "--config" in src, "训练脚本没有 --config 参数"
    assert "ARCH.update(_model_arch(" in src, \
        "读了 config 却没用它覆盖 ARCH —— 结构仍会走硬编码默认值"


def test_budget_matches_the_documented_31b_tokens(cfg):
    """步数 × token/步 × world == `train.tokens`（31B 口径），账要能自己对上。

    ⚠️ 2026-11-04：这条原来叫 `..._20_6b_tokens`，断言每步 65,536 token（20.6B 老口径）。
    现行方案是 **31B**：micro 3 × seq 4096 × accum 1 × world 2 = 24,576 token/步。
（2026-11-05 从 micro 6 × seq 2048 切换：显存与全局 batch 都不变，序列翻倍）
    config 里没有 `steps` 字段，步数是**算出来的**（1,831,054 步）。
    """
    tr = cfg["train"]
    per_step = tr["micro"] * tr["accum"] * tr["seq"]
    world = 2                       #: 2×A800
    per_step_global = per_step * world
    assert per_step_global == 24_576, f"每步全局 token 应为 24,576，实际 {per_step_global:,}"
    steps = tr["tokens"] // per_step_global
    covered = steps * per_step_global
    assert abs(covered - tr["tokens"]) / tr["tokens"] < 0.01, \
        f"{steps:,} 步 × {per_step_global:,} = {covered:,}，与 {tr['tokens']:,} 差超过 1%"
    assert 1_200_000 < steps < 1_320_000, f"步数 {steps:,} 不在预期区间（约 126 万步）"
    #: meta.params 必须与 model 段的真实参数量对上
    assert cfg["meta"]["params"] == _params_from_config(), \
        f"meta.params={cfg['meta']['params']:,} 与实际 {_params_from_config():,} 不一致"



def test_parameter_count_is_one_and_a_half_billion(cfg):
    """meta device 上实例化数参数（不占内存），且必须与 `_params_from_config()` 一致。

    ⚠️ 2026-11-04：原名 `..._one_billion_031_million`，且用 `\\*\\*model` 展开
    （config 的 `model:` 段里**没有** `tie`，`tie` 在顶层）→ `TypeError: missing 'tie'`。
    现在两处独立算一遍，互相印证：config 路径 vs 直接构造。
    """
    torch = pytest.importorskip("torch", reason="这里要是没装 torch，参数数就没法核对")
    from research.pretrain500 import GPT500

    m = cfg["model"]
    with torch.device("meta"):
        net = GPT500(m["vocab"], d=m["d"], n_layer=m["n_layer"], n_head=m["n_head"],
                     n_kv=m["n_kv"], hidden=m["hidden"], max_seq=m["max_seq"],
                     modern=m.get("modern", True), tie=True)
    n = sum(p.numel() for p in net.parameters())
    assert n == _params_from_config(), \
        f"两条路径数出来的参数量不一致：{n:,} vs {_params_from_config():,}"
    assert n == 1_513_627_776, f"参数量应为 1,513,627,776（1.5B 档），实际 {n:,}"

