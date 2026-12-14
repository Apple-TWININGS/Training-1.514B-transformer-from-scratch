"""sweep YAML 的校验：结构 + **跨阶段协议不变量**。

为什么 YAML 需要被测试
----------------------
从「成本数字收敛到唯一来源」那次改动起，``research/sweeps/*.yaml`` 不再只是
「一次训练的配置」，而是**全项目事实来源**：README 与 runbook 里的成本表由它
生成。于是一个 YAML 写坏，影响的不再只是那一次训练，而是论文里所有数字。

**字节层面的编码完整性不在这个文件里** —— 它由 ``tests/test_text_encoding.py``
覆盖，且范围更大（仓库里每一个被跟踪的文本文件，不只 YAML）。

这里只管**语义层**：解析出的配置必须满足跨阶段协议不变量 —— 那些一旦被破坏，
实验结论就悄悄失效、但训练仍然会「成功跑完」的性质。

最重要的一条是 :func:`test_pilot_stages_share_the_same_protocol`：
若 ``pilot-s`` 与 ``pilot-l`` 的 ``vocab_pad`` 或分词器集合不一致，
两个规模的结果就不可比，而训练会照常跑完并产出看起来很正常的数字。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from data.tokenizers import FAMILIES, parse_spec
from research.budget import PROJECT, STAGE_FILES
from research.runner import DEFAULTS, deep_merge
from research.sweep import expand, load_sweep

# 决策实验的三个规模。它们必须共用同一套协议，否则 S/M/L 之间的差异
# 就同时包含了「规模」与「协议」两个变量，RQ4 无法回答。
PILOT_STAGES = ("pilot-s", "pilot-m", "pilot-l")

SWEEPS = sorted((PROJECT / "research" / "sweeps").glob("*.yaml"))
SWEEP_IDS = [p.name for p in SWEEPS]


def _cli_env(**extra: str) -> dict[str, str]:
    """子进程环境：**必须**显式指定 stdout 编码为 UTF-8。

    这是中文 Windows 上的一类真实故障，且症状极具误导性。子进程的 stdout
    是管道（``capture_output=True``）时，CPython 用**本地编码**而不是控制台
    编码，中文 Windows 上就是 GBK。而本仓库的 CLI 会打印 ``❌``、``⚠️``、
    ``¥`` —— GBK 编不出这些字符，于是：

        UnicodeEncodeError: 'gbk' codec can't encode character '\\u274c'

    注意坑在哪：``subprocess.run(..., encoding="utf-8")`` 只管**父进程怎么解
    读**，管不了子进程怎么编码。两者不一致时，CLI 会因为一句 print 崩掉，
    而测试报出来的却是「退出码 1」，看起来像 CLI 本身坏了。

    CI 跑在 Linux（UTF-8）上永远不会暴露这个问题，所以只能在测试侧钉死。
    """
    return {**os.environ, "PYTHONIOENCODING": "utf-8", **extra}

# 复用 tests/test_text_encoding.py 的跟踪文件枚举，避免两处各扫一遍仓库
from tests.test_text_encoding import TRACKED as _TRACKED_TEXT  # noqa: E402

REPO_YAML = [p for p in _TRACKED_TEXT if p.suffix.lower() in (".yaml", ".yml")]
REPO_YAML_IDS = [str(p.relative_to(PROJECT)) for p in REPO_YAML]


# ---------------------------------------------------------------------------
# 仓库里所有 YAML 都要能解析
# ---------------------------------------------------------------------------
def test_repo_yaml_all_parse():
    """每一份 YAML 都要能被解析 —— **包括 CI 的 workflow 文件**。

    挡的是最常见的三类手写事故：缩进错、混入 tab、用了全角冒号。
    ``.github/workflows/ci.yml`` 尤其需要这一条：GitHub 推送被阻塞期间
    它**无法在真实 runner 上验证**，所以「语法是不是 YAML」至少要在本地说清，
    否则第一次 push 换来的是一封来自 GitHub 的语法错误邮件，而不是一次运行。
    """
    assert REPO_YAML, "没扫到任何 YAML，用例失效"
    for path in REPO_YAML:
        try:
            docs = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
        except yaml.YAMLError as e:
            raise AssertionError(f"{path.relative_to(PROJECT)} 不是合法 YAML：{e}") from e
        assert docs, f"{path.relative_to(PROJECT)} 是空 YAML"
        assert all(isinstance(d, dict) for d in docs), (
            f"{path.relative_to(PROJECT)} 顶层不是映射（含多文档 YAML 的每个文档）")


def test_ci_workflow_has_the_gates_it_promises():
    """CI 里必须真的有那两道闸：文档漂移检查与测试。

    一条「CI 存在但什么都没查」的 workflow 比没有更糟 —— 徽章是绿的，
    人会因此相信把关存在。
    """
    wf = yaml.safe_load((PROJECT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    # YAML 会把裸 on: 解析成布尔 True（YAML 1.1），所以两种键都要认
    assert "jobs" in wf, "workflow 没有 jobs"
    text = (PROJECT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "research.budget --check" in text, (
        "CI 没有校验「文档里的成本表与 sweep 配置是否漂移」—— 那是本项目最要紧的一道闸"
    )
    assert "pytest" in text, "CI 没有跑测试"
    assert "PYTHONUTF8" in text, (
        "CI 没设 PYTHONUTF8：Windows runner 上中文失败信息本身会变成乱码，"
        "而那正是排查时最需要看清的东西"
    )


# ---------------------------------------------------------------------------
# 结构与语义
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("path", SWEEPS, ids=SWEEP_IDS)
def test_sweep_parses_to_mapping(path: Path):
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(spec, dict), f"{path.name} 顶层不是映射"


@pytest.mark.parametrize("path", SWEEPS, ids=SWEEP_IDS)
def test_sweep_name_matches_filename(path: Path):
    """``name`` 必须等于文件名。

    纯复制粘贴的产物：把 pilot-s.yaml 复制成 pilot-l.yaml 后忘了改 ``name``。
    后果是结论与阶段标签错位 —— 而 ``budget.py`` 正是按配置里的 ``name``
    生成成本表的，错位会一路传导到论文。
    """
    spec = load_sweep(path)
    assert spec["name"] == path.stem, (
        f"{path.name} 里的 name={spec['name']!r} 与文件名 {path.stem!r} 不一致"
    )


@pytest.mark.parametrize("path", SWEEPS, ids=SWEEP_IDS)
def test_sweep_has_the_keys_the_hardware_needs(path: Path):
    """训练真正会读到的字段必须在配置里显式给出。

    不写就会静默落到 ``runner.DEFAULTS`` 上（例如 batch=8、steps=200、
    seq_len=128）—— 那是「本机冒烟」的规模，不是 pilot 的规模。
    静默降级到默认值比报错危险得多：它会跑完，只是算的不是你以为的东西。

    ``data.tokenizer`` **故意不在这张清单里**：它按设计属于每个 variant
    （见 :func:`test_pilot_variants_declare_their_tokenizer_explicitly`），
    而不属于整个 sweep 的默认值。
    """
    spec = load_sweep(path)
    d = spec.get("defaults") or {}
    for section, keys in (
        ("model", ("n_layer", "n_head", "n_embd", "block_size")),
        ("train", ("steps", "batch", "lr", "warmup_steps")),
        ("data", ("corpus", "seq_len", "eval_windows")),
        ("cost", ("price_per_gpu_hour", "assumed_tflops")),
    ):
        got = d.get(section) or {}
        missing = [k for k in keys if got.get(k) is None]
        assert not missing, f"{path.name} 的 defaults.{section} 缺少 {missing}"


@pytest.mark.parametrize("path", SWEEPS, ids=SWEEP_IDS)
def test_sweep_numeric_fields_are_positive_ints(path: Path):
    spec = load_sweep(path)
    d = spec.get("defaults") or {}
    tr, da, mo = d.get("train") or {}, d.get("data") or {}, d.get("model") or {}

    for label, value in (
        ("train.steps", tr["steps"]),
        ("train.batch", tr["batch"]),
        ("train.grad_accum", tr.get("grad_accum", 1)),
        ("data.seq_len", da["seq_len"]),
        ("data.eval_windows", da["eval_windows"]),
        ("model.n_layer", mo["n_layer"]),
        ("model.n_head", mo["n_head"]),
        ("model.n_embd", mo["n_embd"]),
        ("model.block_size", mo["block_size"]),
    ):
        assert isinstance(value, int) and value > 0, f"{path.name}: {label}={value!r}"

    assert mo["n_embd"] % mo["n_head"] == 0, (
        f"{path.name}: n_embd={mo['n_embd']} 不能被 n_head={mo['n_head']} 整除"
    )
    assert da["seq_len"] <= mo["block_size"], (
        f"{path.name}: seq_len={da['seq_len']} 超过 block_size={mo['block_size']} "
        f"—— 位置编码会越界，训练中途才会炸"
    )


@pytest.mark.parametrize("path", SWEEPS, ids=SWEEP_IDS)
def test_seeds_are_unique_ints(path: Path):
    spec = load_sweep(path)
    seeds = spec["seeds"]
    assert all(isinstance(s, int) for s in seeds), f"{path.name}: seeds={seeds!r}"
    assert len(set(seeds)) == len(seeds), f"{path.name}: seeds 有重复 {seeds!r}"


@pytest.mark.parametrize("path", SWEEPS, ids=SWEEP_IDS)
def test_variants_are_named_and_unique(path: Path):
    spec = load_sweep(path)
    names = [v.get("name") for v in spec["variants"]]
    assert all(names), f"{path.name}: 有 variant 缺 name"
    assert len(set(names)) == len(names), f"{path.name}: variant 重名 {names!r}"


@pytest.mark.parametrize("path", SWEEPS, ids=SWEEP_IDS)
def test_every_variant_tokenizer_survives_the_real_parser(path: Path):
    """每个 variant 的分词器描述都必须能被**真正会跑的那个解析器**接受。

    用 ``data.tokenizers.parse_spec`` 而不是在这里另写一份语法校验 ——
    否则「CI 说配置合法」与「运行时真的能建出来」会变成两件事，
    而两者的分歧只会在烧掉算力之后暴露。
    """
    spec = load_sweep(path)
    base = deep_merge(DEFAULTS, spec.get("defaults") or {})
    for variant in spec["variants"]:
        cfg = deep_merge(base, variant.get("overrides") or {})
        tok = cfg["data"]["tokenizer"]
        assert tok is not None, (
            f"{path.name} / {variant.get('name')}: 解析不出分词器"
        )
        parsed = parse_spec(tok)
        assert parsed["family"] in FAMILIES, (
            f"{path.name} / {variant.get('name')}: 解析出未知 family {parsed['family']!r}"
        )


def test_pilot_variants_declare_their_tokenizer_explicitly():
    """pilot 的每个 variant 必须**显式**写出自己的分词器。

    不写不会报错 —— 它会静默落回 ``runner.DEFAULTS`` 的 ``"char"``。
    于是一个名义上的「bpe-16000」跑成了 char，而矩阵里那一格看起来一切正常。
    分词器正是本实验的自变量，绝不能有默认值兜底。
    """
    specs = _pilot_specs()
    for stage, spec in specs.items():
        for variant in spec["variants"]:
            declared = ((variant.get("overrides") or {}).get("data") or {}).get("tokenizer")
            assert declared is not None, (
                f"{stage} / {variant.get('name')}: 没有显式声明 data.tokenizer"
                f" —— 会静默回落到默认的 'char'"
            )
            assert declared == variant["name"], (
                f"{stage}: variant 名 {variant['name']!r} 与分词器 {declared!r} 不一致"
                f" —— 结果里的变体标签会指向错误的分词器"
            )


@pytest.mark.parametrize("path", SWEEPS, ids=SWEEP_IDS)
def test_run_ids_are_unique(path: Path):
    """展开后的 run_id 必须两两不同 —— 否则结果会互相覆盖。

    ``run_id = sha1(配置 + seed)``，所以重名意味着**两个名义上不同的 run
    其实是同一个配置**：矩阵里少了一格，但没人会看出来。
    """
    ids = [rid for rid, _, _, _ in expand(load_sweep(path))]
    assert len(set(ids)) == len(ids), f"{path.name}: run_id 有重复"


def test_seeds_can_be_overridden_on_the_command_line(tmp_path: Path):
    """``--seeds`` 用来加跑更多种子，**不必复制一份配置**。

    复制配置是这类项目最贵的坏习惯：两份必然各自演化，而「哪一份才是真正跑过的」
    是查不出来的。所以这个开关的存在本身值得一条测试 ——
    它要有用（真的换了种子），也要有限（只换种子，别的一律以 YAML 为准）。
    """
    out = tmp_path / "s.jsonl"
    base = [
        sys.executable, "-m", "research.sweep",
        "--sweep", str(PROJECT / "research" / "sweeps" / "pilot-smoke.yaml"),
        "--out", str(out), "--dry-run",
    ]
    proc = subprocess.run(base + ["--seeds", "7,8"], cwd=PROJECT, env=_cli_env(),
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "计划 4 个 run" in proc.stdout, (
        f"2 个变体 × 2 个新种子应为 4 个 run：\n{proc.stdout}"
    )
    assert "seed=7" in proc.stdout and "seed=8" in proc.stdout
    assert "seed=0" not in proc.stdout, "旧种子不该再出现"

    # 只换种子：语料/分词器/步数等仍应来自 YAML
    assert "pilot-smoke" in proc.stdout


def test_seeds_rejects_garbage(tmp_path: Path):
    out = tmp_path / "s.jsonl"
    base = [
        sys.executable, "-m", "research.sweep",
        "--sweep", str(PROJECT / "research" / "sweeps" / "pilot-smoke.yaml"),
        "--out", str(out), "--dry-run",
    ]
    for bad in ("a,b", "", "3,3"):
        proc = subprocess.run(base + ["--seeds", bad], cwd=PROJECT, env=_cli_env(),
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
        assert proc.returncode != 0, f"--seeds {bad!r} 应被拒绝：\n{proc.stdout}"


def test_the_documented_cli_command_actually_runs(tmp_path: Path):
    """runbook 里让人照抄的那条命令，必须真的能跑起来。

    上面所有测试走的是**函数**（``expand`` / ``load_sweep``），而 runbook 里的
    命令走的是 **argparse 入口**。两者可以不一致：改了参数名而没改文档，
    测试全绿，上机的人却在付了钱之后才发现 ``--sweep`` 拼错。

    所以这里逐字执行 runbook 那条命令的 ``--dry-run`` 版本 —— 它会把
    分词、建缓存、训练之外的全部环节都走一遍（preflight、读配置、展开矩阵、
    读已完成的 JSONL），只是不训练。
    """
    out = tmp_path / "dryrun.jsonl"
    for name in ("smoke.yaml", "pilot-smoke.yaml", "pilot-s.yaml"):
        proc = subprocess.run(
            [
                sys.executable, "-m", "research.sweep",
                "--sweep", str(PROJECT / "research" / "sweeps" / name),
                "--out", str(out),
                "--dry-run",
            ],
            cwd=PROJECT,
            env=_cli_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.returncode == 0, (
            f"`python -m research.sweep --sweep research/sweeps/{name} --dry-run` "
            f"失败（退出码 {proc.returncode}）：\n{proc.stdout}\n{proc.stderr}"
        )
        assert "计划" in proc.stdout, (
            f"{name} 的 dry-run 没有打印计划，CLI 输出变了：\n{proc.stdout}"
        )


# ---------------------------------------------------------------------------
# 跨阶段：等算力协议
# ---------------------------------------------------------------------------
def _pilot_specs() -> dict[str, dict]:
    out = {}
    for stage in PILOT_STAGES:
        fname = next((f for f in STAGE_FILES if f.startswith(stage)), None)
        assert fname, f"budget.STAGE_FILES 里没有 {stage}"
        out[stage] = load_sweep(PROJECT / "research" / "sweeps" / fname)
    return out


def test_the_three_pilot_stages_all_exist():
    missing = [
        s for s in PILOT_STAGES
        if not any(f.startswith(s) for f in STAGE_FILES)
    ]
    assert not missing, (
        f"决策实验缺阶段 {missing} —— 三段式（smoke → pilot-s → pilot-l）"
        f"是本实验的既定协议，缺 S 就没有「上机前验通链路」这一步"
    )


def test_pilot_stages_share_the_same_protocol():
    """S / M / L 必须共用同一套协议，否则「规模」不是唯一自变量。

    具体要一致的三件事：

    - ``vocab_pad``：模型侧词表补齐到同一尺寸。不一致 → 每 token 算力跨 23.4%，
      且系统性偏袒大词表分词器（这正是要测的自变量本身）；
    - 分词器集合：S 测 6 个而 L 测 4 个的话，两个规模不可比；
    - ``seeds``：随机性预算不同会让「差异」混入种子噪声。

    **训练会照常跑完**，所以这条只能靠测试来挡。
    """
    specs = _pilot_specs()

    pads = {s: (sp["defaults"]["data"].get("vocab_pad")) for s, sp in specs.items()}
    assert len(set(pads.values())) == 1, (
        f"三个 pilot 阶段的 vocab_pad 不一致：{pads} —— 等算力协议跨阶段不成立"
    )
    assert next(iter(pads.values())) is not None, (
        "pilot 阶段没有设置 vocab_pad：模型侧词表将随分词器变化，"
        "总参数与每 token 算力都不相等"
    )

    seeds = {s: tuple(sp["seeds"]) for s, sp in specs.items()}
    assert len(set(seeds.values())) == 1, f"三个 pilot 阶段的 seeds 不一致：{seeds}"

    toks = {
        s: tuple(
            ((v.get("overrides") or {}).get("data") or {}).get("tokenizer")
            for v in sp["variants"]
        )
        for s, sp in specs.items()
    }
    assert len(set(toks.values())) == 1, (
        f"三个 pilot 阶段的分词器集合不一致：{toks} —— 规模之间不可比"
    )

    corpora = {s: sp["defaults"]["data"]["corpus"] for s, sp in specs.items()}
    assert len(set(corpora.values())) == 1, (
        f"三个 pilot 阶段用了不同语料：{corpora} —— 规模差异会与语料差异混淆"
    )


def test_pilot_vocab_pad_covers_every_vocabulary():
    """补齐目标必须 ≥ 任何分词器自身的词表，否则补齐等于没做。

    ``vocab_pad=4000`` 而其中一个变体是 ``bpe-32000`` 时，pad 不生效，
    该变体的嵌入矩阵仍是 32000 —— 总参数与每 token 算力都偏大。
    这类错误不会报错，只会让结果看起来「大词表略有劣势」。
    """
    specs = _pilot_specs()
    for stage, spec in specs.items():
        pad = spec["defaults"]["data"]["vocab_pad"]
        base = deep_merge(DEFAULTS, spec.get("defaults") or {})
        for variant in spec["variants"]:
            cfg = deep_merge(base, variant.get("overrides") or {})
            parsed = parse_spec(cfg["data"]["tokenizer"])
            if parsed["family"] == "byte":
                needed = 257
            else:
                needed = parsed["vocab_size"] or 0
            assert pad >= needed, (
                f"{stage} / {variant['name']}: vocab_pad={pad} < 该分词器词表 {needed}"
                f" —— 补齐不生效，等算力协议破了"
            )


# ---------------------------------------------------------------------------
# 文档与代码一致：上机的人照抄文档，报错提示来自代码
# ---------------------------------------------------------------------------
def test_the_documented_cuda_install_matches_the_code():
    """文档里的 CUDA 安装命令必须与代码里那**唯一一处**常量逐字一致。

    上机的人照抄文档；而 CUDA 不可用时的报错提示来自 ``research/runner.py``。
    两者一旦分叉，人会拿到两条不同的命令，然后开始怀疑人生 ——
    这正是「同一个数字存在多份副本」那类事故，本仓库已经中过三次。

    另外钉住目标版本：训练机镜像的 CUDA 上限是 12.8。若卡是 Blackwell（sm_120），
    cu126 的 wheel 里没有对应 kernel，会以 `no kernel image is available` 直接失败。
    """
    from research.runner import CUDA_INSTALL_HINT, CUDA_TORCH_INDEX

    assert CUDA_TORCH_INDEX.endswith("/cu128"), (
        f"CUDA index 应为 cu128（镜像上限 12.8 且覆盖 Blackwell），实际 {CUDA_TORCH_INDEX}"
    )
    stale = "pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126"
    # ⚠️ 2026-10-12：`README.md` → `docs/running.md`。README 拆成门面 + docs/ 之后，
    # 「怎么跑」那一节（含这条安装命令）搬进了 `docs/running.md`。
    # 这里必须跟着改，否则这条守卫会一直红 —— 而它守的东西没变。
    for rel in ("docs/running.md", "docs/runbook-pilot.md"):
        text = (PROJECT / rel).read_text(encoding="utf-8")
        assert CUDA_INSTALL_HINT in text, (
            f"{rel} 里的 CUDA 安装命令与代码不一致。\n  期望逐字出现：{CUDA_INSTALL_HINT}"
        )
        assert stale not in text, f"{rel} 还留着旧的 cu126 安装命令"


def test_docs_do_not_prescribe_a_test_count():
    """文档里不许写「应为 N passed」。

    已经中过两次：runbook 写 175（当时实际 226），README 写 216（实际 387）。
    教训不是「记得更新」，而是**别写** —— 唯一有意义的断言是 0 failed。

    这里只禁**规定性**的写法（``应为/expect N passed``）。
    ``docs/engineering-roadmap.md`` 里的「测试 162 → 175 passed」是变更日志，
    本来就该保留当时的具体数字，不算违规。
    """
    import re

    pattern = re.compile(r"(应为|expect)[^\n]{0,24}?\d+\s*passed")
    docs = [PROJECT / "README.md", *sorted((PROJECT / "docs").glob("*.md"))]
    for path in docs:
        for m in pattern.finditer(path.read_text(encoding="utf-8")):
            raise AssertionError(
                f"{path.name} 规定了测试条数：{m.group(0)!r}\n"
                f"  条数每加一个测试就过期；请改成「0 failed」这类不变量。"
            )
