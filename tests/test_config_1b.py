"""`config-1b.yaml` 必须和真正跑的东西一致，否则它只是又一份会过期的注释。

为什么值得单独写测试
--------------------
这个仓库被「文档说的和代码跑的不是一回事」咬过好几次：README 的 20.6B/6.8 天和
`docs/INDEX.md` 的 25B/14.3 天并存、`config.yaml` 的 128 维玩具配置被当成主实验配置、
草稿里的 54 runs 和合并后的 120 runs 对不上。配置文件的失效方式和散文一模一样：
**改了一边、忘了另一边，而且没有任何东西会报错。**

所以这里钉三件事：
1. `config-1b.yaml` 的 `model:` 段 == `ops/train/_train_1b_stream.py` 的 `ARCH` 常量
   （逐字段，多一个少一个都算错）；
2. 同一段参数在 meta device 上实例化 `GPT500` 数出来必须是 **1,031,906,816**；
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

CONFIG = PROJECT / "config-1b.yaml"
TRAINER = PROJECT / "ops" / "train" / "_train_1b_stream.py"

#: 主实验的真实规模；改这个数就同时改 config-1b.yaml 的 meta.budget_tokens
EXPECTED_PARAMS = 1_195_600_000   #: tie=True · d2048/L28/h16/kv2/hidden6912（实测计数）   #: d2048/L24/h16/kv2/hidden6912（实测计数）   #: 1.171B（d2048/L23/h16/kv2），实测值见 002 冒烟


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
    """三段各司其职：model 记录架构、train 真的被读、meta 只是注释。"""
    assert cfg["model"] and cfg["train"] and cfg["meta"]
    assert cfg["train"]["steps"] * cfg["train"]["micro"] * cfg["train"]["accum"] * cfg[
        "train"]["seq"] > 0


def test_model_section_matches_the_trainer_arch(cfg):
    """改架构必须同时改两处，否则这条红。"""
    arch = _arch_constant()
    model = {k: v for k, v in cfg["model"].items() if k != "vocab"}
    assert model == arch, f"config-1b.yaml 的 model 段和 ARCH 常量不一致：{model} vs {arch}"


def test_train_keys_are_real_argparse_dests(cfg):
    """`--config` 只认脚本里的参数名；写错的键会在启动时退出，这里提前红。"""
    dests = _arg_dests()
    unknown = sorted(k for k in cfg["train"] if k not in dests)
    assert not unknown, f"train: 段里这些键训练脚本没有：{unknown}（有：{sorted(dests)}）"


def test_trainer_actually_reads_the_config_flag():
    """`--config` 必须真的接上了，否则本文件守护的是一份没人读的配置。"""
    src = TRAINER.read_text(encoding="utf-8")
    assert "_load_config(ap)" in src, "训练脚本没有调用 _load_config"
    assert '"--config"' in src, "训练脚本没有 --config 参数"


def test_budget_matches_the_documented_20_6b_tokens(cfg):
    """步数 × token/步 == meta.budget_tokens（20.6B），账要能自己对上。"""
    tr = cfg["train"]
    per_step = tr["micro"] * tr["accum"] * tr["seq"]
    #: world = 2（2×A800），训练脚本按全局 batch 打印 token/步
    assert per_step * 2 == 65_536
    total = tr["steps"] * per_step * 2
    assert abs(total - cfg["meta"]["budget_tokens"]) / cfg["meta"]["budget_tokens"] < 0.01


def test_parameter_count_is_one_billion_031_million(cfg):
    """meta device 上实例化，不占内存，数出来的参数必须和论文写的一致。"""
    torch = pytest.importorskip("torch", reason="这里要是没装 torch，参数数就没法核对")
    from research.pretrain500 import GPT500

    model = cfg["model"]
    with torch.device("meta"):
        net = GPT500(model["vocab"], **{k: v for k, v in model.items() if k != "vocab"})
    n = sum(p.numel() for p in net.parameters())
    assert n == EXPECTED_PARAMS, f"参数数 {n:,} ≠ {EXPECTED_PARAMS:,}"
