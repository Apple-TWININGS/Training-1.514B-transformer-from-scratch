"""全文编码守卫：仓库里**每一个**被跟踪的文本文件都必须是干净的 UTF-8。

为什么需要这一条
----------------
这个仓库被同一类事故伤过：用 Windows PowerShell 5.1 的 ``Set-Content`` /
``Out-File``（默认按系统 ANSI 代码页写，不是 UTF-8）改文件，把中文写成乱码。
``.gitignore`` 已经中过一次。

危险之处在于**它不会报错**：数字、路径、正则全都还在，YAML 照样解析，
测试照样全绿；烂掉的只有注释与文档 —— 也就是人真正要读的那部分。
等到有人发现时，已经没人知道原文是什么了。

两种破坏模式，都要抓
--------------------
同一个错误动作，留下的痕迹分两种：

- **模式 A**：UTF-8 字节恰好是合法 GBK 序列 → 变成一片乱码汉字。
  文件**仍然完全可解析**，所以只能靠「GBK 编码回去再按 UTF-8 解码」的
  往返检测发现。
- **模式 B**：字节不是合法 GBK → 变成 U+FFFD 替换字符，内容直接丢失。

两种模式对同一段文本是**互斥**的：全部字节都能按 GBK 解出来就不会有 U+FFFD，
有一处解不出来则整段无法干净往返。所以守卫自测必须用两个样例分别证明 ——
「一个永远通过的测试不算守卫」。

扫描范围用的是 ``git ls-files --cached --others --exclude-standard``：
既包含已跟踪的文件，也包含尚未提交但没被忽略的新文件（否则一个刚写好、
还没 commit 的坏文件会漏过去）。
"""

from __future__ import annotations

import codecs
import subprocess
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent

# 这些后缀是二进制，不做文本编码检查
#
# ⚠️ 2026-10-12 补上 Office / 音视频 / 数据库这几类：根目录那个未跟踪、**没被 gitignore**
#    的 `陈深的故事.docx` 被当文本扫出「不是合法 UTF-8：0x87」。详见 docs/engineering-traps.md。
BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".webp",
    ".pdf", ".pth", ".pt", ".ckpt", ".bin", ".npy",
    ".bundle", ".gz", ".zip", ".woff", ".woff2",
    ".docx", ".xlsx", ".pptx", ".doc", ".xls", ".ppt",
    ".mp3", ".mp4", ".mov", ".wav", ".webm",
    ".sqlite", ".db", ".parquet", ".arrow", ".onnx", ".safetensors",
}

#: 历史/数据文件中固有的 U+FFFD（无法无损恢复；来源见 docs/encoding-debt-20261214.md）。
#: 只豁免 U+FFFD 这一项，BOM / 非法 UTF-8 仍然报警。
ALLOW_UFFFD = {
    "_probe/fr1.txt",
    "_probe/src_scan_v2.txt",
    "ops/corpus/_cache/petscan.log",
    "ops/corpus/_cache/zhwiki_cats.log",
    "ops/sft/_audit_sft_20261112.dedup.log",
    "ops/sft/_audit_sft_20261112.log",
    "ops/sft/_audit_sft_20261112.mix.log",
    "data/sft/code_sft_v2.jsonl",
    "docs/_archive-20261123/evidence-20261028/_unesco_whc.xml",
    "docs/_archive-20261123/evidence-20261029/longgen600.json",
    "docs/_archive-20261123/gpu-training/200题总表-四模型对照.md",
    "docs/_archive-20261123/gpu-training/_100道_逐题原话.md",
    "docs/_archive-20261123/gpu-training/_200道_总表.md",
    "docs/_archive-20261123/gpu-training/m250_new_xl.md",
    "docs/_archive-20261123/gpu-training/qualitative-test.md",
    "docs/_archive-20261123/gpu-training/quote-shots/replay.jsonl",
    "docs/_archive-20261123/gpu-training/quote-shots/turn-quotes.jsonl",
    "docs/_archive-20261123/gpu-training/研究报告-探针装置修正与186道对照.md",
    "docs/_archive-610-20261123/docs/bench/20261113/arms500/armB_S12_B500pro_610_v3.jsonl",
    "docs/_archive-610-20261123/docs/bench/20261113/arms500/armB_S16_B200k_ms5_610_supp.jsonl",
    "docs/_archive-610-20261123/docs/bench/20261113/arms500/armB_S16_B200k_ms_610_v3.jsonl",
    "docs/_archive-610-20261123/docs/bench/answers/ms12/ms12_610_supp_v56.jsonl",
    "docs/_archive-610-20261123/docs/bench/answers/ms12/ms12_610_v3_v56.jsonl",
    "docs/_archive-610-20261123/docs/bench/answers/ms5/ms5_610_supp_v56.jsonl",
    "docs/_archive-610-20261123/docs/bench/answers/sft_v1/sft_v1_610_supp.jsonl",
    "docs/_archive-610-20261123/docs/bench/answers/sft_v1/sft_v1_610_supp_v56.jsonl",
    "docs/_archive-610-20261123/docs/bench/answers/sft_v2/sft_v2_610_supp.jsonl",
    "docs/_archive-610-20261123/docs/bench/answers/sft_v2/sft_v2_610_supp_v56.jsonl",
    "docs/_archive-610-20261123/docs/bench/answers/sft_v3/sft_v3_610_supp.jsonl",
    "docs/_archive-610-20261123/docs/bench/answers/sft_v3/sft_v3_610_supp_v56.jsonl",
    "docs/_archive-610-20261123/docs/bench/answers/sft_v4/sft_v4_610_supp.jsonl",
    "docs/audit/6h_20261214_1500.md",
    "docs/audit/bucket_spotcheck_20261214_0950.md",
    "docs/bench/_api_fail_sheets/glm-5.3_fails.jsonl",
    "docs/bench/answers.json",
    # 2026-12-31：0/1 重判答卷里模型解码出的 U+FFFD（保留原始输出不改答案）。
    "docs/bench/judge-v5-strict-20261231/answers/sft_305-thu-bj-v1_610.jsonl",
    "docs/bench/judge-v5-strict-20261231/answers/sft_safety-boost-b100-lr1e-6_610.jsonl",
    "docs/bench/judge-v5-strict-20261231/answers/sft_v9_clean_610.jsonl",
    "docs/bench/judge-v5-strict-20261231/answers/v7d_610.jsonl",
    "docs/bench/soup-v21-codetool-20261231/soup_v21codetool_math_610v1.jsonl",
    "docs/bench/ds7b-chenshen-20270101/ds7b_chenshen_610v1.jsonl",
    "docs/bench/ds7b-chenshen-20270101/ds7b_chenshen_610v3en.jsonl",
    "docs/bench/ds7b-chenshen-20270101/ds7b_chenshen_wmt23.jsonl",
    "docs/bench/ds7b-chenshen-20270101/v2/ds7b_chat_v2_610v1.jsonl",
    "docs/bench/ds7b-chenshen-20270101/v2/ds7b_base_v2_610v1.jsonl",
    # 2026-12-31：历史脚本/脏数据样例里原本就有的 U+FFFD（正则与 mojibake 审计样本）。
    "ops/data/_cpt_new_encyclopedia/remote_ref/cwt_audit_lib.py",
    "ops/data/_cpt_new_encyclopedia/remote_result/edu_drop_samples.json",
    "ops/sft/_build_v31_english_data.py",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_305-geo-overfit_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_305-thu-bj-v1_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_chatfix-b100_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_clean-safe-mix-b93-lr2.5e-6_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_d3c-b100-lr2.5e-6_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_d4c-b100-lr2.5e-6_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_honest-v2-b100-lr1e-6_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_safety-boost-b100-lr1e-6_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_soft-v5-patch_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_ties_chatfix-cs-5050_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_ties_chatfix-cs-7030_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_toolcot-v2-b100-lr2.5e-6_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_v6_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_v7_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_v816v10plus-b100-lr2.5e-6_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_v9_clean_610.jsonl",
    "docs/bench/api_runs/002_610_logs/_ckpt/eval_ours610/sft_305_610.jsonl",
    "docs/bench/api_runs/eval_hf/olmo-1b_610_supp.jsonl",
    "docs/bench/api_runs/eval_hf/olmo-1b_610_tool.jsonl",
    "docs/bench/api_runs/eval_hf/olmo-1b_610_trick.jsonl",
    "docs/bench/api_runs/eval_hf/olmo-1b_610_v3.jsonl",
    "docs/bench/api_runs/eval_hf/qwen25-1.5b-inst_610_supp.jsonl",
    "docs/bench/api_runs/eval_hf/qwen25-1.5b-inst_610_tool.jsonl",
    "docs/bench/api_runs/eval_hf/qwen25-1.5b-inst_610_v3.jsonl",
    "docs/bench/api_runs/eval_hf/qwen35-0.8b-base_610_supp.jsonl",
    "docs/bench/api_runs/eval_hf/qwen35-0.8b-instruct_610_v3.jsonl",
    "docs/bench/api_runs/eval_hf/r1-distill-1.5b_610_v3.jsonl",
    "docs/bench/api_runs/eval_hf/r1-distill-7b_610_tool.jsonl",
    "docs/bench/api_runs/eval_hf/r1-distill-7b_610_v3.jsonl",
    "docs/bench/api_runs/eval_hf/smollm2-360m-instruct_610_supp.jsonl",
    "docs/bench/api_runs/eval_hf/smollm2-360m-instruct_610_tool.jsonl",
    "docs/bench/api_runs/eval_hf/smollm2-360m-instruct_610_trick.jsonl",
    "docs/bench/api_runs/eval_hf/smollm2-360m-instruct_610_v3.jsonl",
    "docs/bench/api_runs/glm-5.3_610_raw.jsonl",
    "docs/bench/api_runs/mtbench_sft_v3.json",
    "docs/bench/m500l_repair/bench_M500L_REPAIR.jsonl",
    "docs/bench/n336s/bench_N336S.jsonl",
    "docs/bench/n336s10/bench_N336_S10.jsonl",
    "docs/bench/n336s10/final_N336_S10.jsonl",
    "docs/bench/n336s2/bench_N336S2.jsonl",
    "docs/bench/n336s3/bench_N336S3.jsonl",
    "docs/bench/n336s5/bench_N336S5.jsonl",
    "docs/bench/n336s6/bench_N336S6.jsonl",
    "docs/bench/n336s7/bench_N336S7.jsonl",
    "docs/bench/n336s7/final_N336S7.jsonl",
    "docs/bench/n336s8/bench_N336S8.jsonl",
    "docs/bench/n336s8/final_N336S8.jsonl",
    "docs/bench/needle8k.json",
    "docs/bench/sym/bench_M500L2_S4.jsonl",
    "docs/bench/sym/bench_M500L2_S5.jsonl",
    "docs/bench/sym/bench_M500L2_S8.jsonl",
    "docs/bench/安全对齐-47题逐条.md",
    "docs/bench/寒暄原始记录.jsonl",
    "docs/bench/寒暄基线.md",
    # 2026-12-21 cpt800m QA reports intentionally quote U+FFFD samples as data.
    "docs/data/cpt800m-audit-knowledge-20261221.md",
    "docs/data/cpt800m-audit-mixed-20261221.md",
    "docs/data/cpt800m-clean-audit-knowledge-20261221.md",
    "docs/data/cpt800m-clean-audit-mixed-20261221.md",
    "docs/data/cpt800m-sample-audit-20261221.md",
    "docs/data/v8h-random50-20261205.md",
    "docs/doc-index/go_teacher_raw.jsonl",
    "docs/sft/V11-v2-plus-弱项-20261126.jsonl",
    "docs/sft/V11数据集-20261125-large.jsonl",
    "docs/sft/V11数据集-20261125-v2.jsonl",
    "docs/sft/V11数据集-20261125.jsonl",
    "docs/sft/V11数据集-20261126-delivery.jsonl",
    "docs/sft/V11数据集-20261126-delivery2.jsonl",
    "docs/sft/V11数据集-20261126-delivery3.jsonl",
    "docs/sft/V11数据集-20261126-delivery4.jsonl",
    "docs/sft/V11数据集-20261126-delivery5-clean.jsonl",
    "docs/sft/V11数据集-20261126-delivery5.jsonl",
    "docs/sft/V11数据集-20261126-ladder-d2-clean.jsonl",
    "docs/sft/V11数据集-20261126-ladder-d2.jsonl",
    "docs/sft/V11数据集-20261126-ladder-d3-clean.jsonl",
    "docs/sft/V11数据集-20261126-ladder-d3.jsonl",
    "docs/sft/V11数据集-20261126-ladder-d4-clean.jsonl",
    "docs/sft/V11数据集-20261126-ladder-d4.jsonl",
    "docs/sft/V11数据集-20261126-ladder-d5-clean.jsonl",
    "docs/sft/V11数据集-20261126-ladder-d5.jsonl",
    "docs/sft/_quality_review.md",
    "docs/sft/notes_kb.jsonl",
    "docs/sft/tech_debug.jsonl",
    "docs/sft/tech_debug_1500.jsonl",
    "docs/train/six_hour_audit.md",
    "ops/chat/webchat.py",
    "ops/rag/index.json",
    "ops/rag/kb_index.json",
    "ops/serve/_worker8766.py",
    "ops/serve/webchat_worker.py",
}


def _problems_for(path: Path) -> list[str]:
    pr = _encoding_problems(path.read_bytes())
    if path.relative_to(PROJECT).as_posix() in ALLOW_UFFFD:
        pr = [x for x in pr if "U+FFFD" not in x]
    return pr



def _mojibake_evidence(text: str) -> str | None:
    """判断 text 是否像「UTF-8 字节被按 GBK 解码」后再存成 UTF-8 的乱码。

    原理：这类乱码是**可逆**的 —— 把它按 GBK 编码回字节，再按 UTF-8 解码，
    就会还原出原文。正常 UTF-8 文本走同一条路几乎必然在中间某步失败
    （要么 GBK 编不出来，要么字节序列不是合法 UTF-8）。

    为避免短文本上的巧合误报，要求非 ASCII 内容足够长（≥ 16 个字符）。
    对一份有中文注释的源码/文档来说，偶然全程可往返的概率可忽略。

    Returns:
        证据字符串（还原出的原文片段）或 None（未发现问题）。
    """
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    if non_ascii < 16:
        return None
    try:
        raw = text.encode("gbk")
        recovered = raw.decode("utf-8")
    except UnicodeError:
        return None
    if recovered == text:
        return None
    if not any("\u4e00" <= ch <= "\u9fff" for ch in recovered):
        return None
    return recovered


def _encoding_problems(raw: bytes) -> list[str]:
    """检查一份文件的**原始字节**是否像被非 UTF-8 的写入破坏过。

    把检查集中在同一个函数里，是为了让「守卫生效」这件事本身可被测试
    （见 :func:`test_the_encoding_guard_actually_fires`）——
    分散在各测试里的内联断言无法被证明有效。
    """
    problems: list[str] = []
    if raw.startswith(codecs.BOM_UTF8):
        problems.append("带 UTF-8 BOM（多数解析器会把它当成内容的一部分）")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        return problems + [f"不是合法 UTF-8：{e}"]
    if "\ufffd" in text:
        problems.append("含 U+FFFD（有字节在某次非 UTF-8 写入中被替换掉了）")
    if text.encode("utf-8") != raw:
        problems.append("不是规范 UTF-8（编码往返不一致）")
    evidence = _mojibake_evidence(text)
    if evidence is not None:
        problems.append(
            f"疑似 GBK 乱码（UTF-8 字节被按 GBK 解码后写回），还原片段：{evidence[:80]!r}"
        )
    return problems


def _tracked_text_files() -> list[Path]:
    """仓库里应随代码一起发出去的文本文件。"""
    proc = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=PROJECT,
        capture_output=True,
    )
    if proc.returncode != 0:
        pytest.skip("当前环境拿不到 git ls-files，跳过全文编码扫描")
    out: list[Path] = []
    for name in proc.stdout.decode("utf-8", errors="replace").split("\0"):
        if not name:
            continue
        p = PROJECT / name
        if p.is_file() and p.suffix.lower() not in BINARY_SUFFIXES:
            out.append(p)
    return sorted(out)


TRACKED = _tracked_text_files()
TRACKED_IDS = [str(p.relative_to(PROJECT)) for p in TRACKED]


# ---------------------------------------------------------------------------
# 第 0 层：守卫本身必须先被证明有效
# ---------------------------------------------------------------------------
# 这几个字在 GBK 下恰好是「UTF-8 字节可完整解码」的，因此能构造出与
# PowerShell 5.1 产物同形的**纯模式 A** 乱码（不含 U+FFFD，只能靠往返检测发现）。
# 已实测可往返：分词 / 粒度 / 词表 / 探针。
_MOJIBAKE_UNIT = "分词"

# 模式 B 需要**相反**的样例：UTF-8 字节里有 GBK 未映射的组合，解码时才会产生
# U+FFFD。因此必须用另一个样例，不能指望同一个串同时演示两种模式。
_MOJIBAKE_UNIT_BROKEN = "分词粒度与组合性的关系"


def test_the_encoding_guard_actually_fires():
    """「一个永远通过的测试不算守卫」——先证明守卫抓得住。

    两条都构造真实的坏字节：模式 A（可解析的乱码）与模式 B（U+FFFD）。
    若哪天 :func:`_encoding_problems` 退化成返回空列表，下面所有文件测试
    仍会「通过」，而编码层的保护已是假的。
    """
    mode_a_src = _MOJIBAKE_UNIT * 12
    mode_a = mode_a_src.encode("utf-8").decode("gbk").encode("utf-8")
    mode_b = (
        _MOJIBAKE_UNIT_BROKEN.encode("utf-8").decode("gbk", errors="replace").encode("utf-8")
    )

    assert b"\xef\xbf\xbd" in mode_b, (
        f"模式 B 样例没造出 U+FFFD，用例本身失效。样例：{mode_b!r}"
    )

    problems_a = _encoding_problems(mode_a)
    assert any("乱码" in p for p in problems_a), (
        f"模式 A（GBK 乱码）没被抓住 —— 编码层保护是假的。样例：{mode_a!r}"
    )

    problems_b = _encoding_problems(mode_b)
    assert any("U+FFFD" in p for p in problems_b), (
        f"模式 B（U+FFFD）没被抓住。样例：{mode_b!r}"
    )


def test_the_guard_does_not_fire_on_clean_text():
    """干净的中文不得被误报 —— 否则守卫会被当成噪声而关掉。

    用仓库里真实的文件作为干净样本：它们全是有大量中文注释的源码与文档，
    正是误报最容易发生的地方。
    """
    assert TRACKED, "没扫到任何跟踪文件，用例失效"
    noisy = [(p.name, _problems_for(p)) for p in TRACKED]
    bad = [(n, pr) for n, pr in noisy if pr]
    assert not bad, f"误报：{bad[:3]}"


# ---------------------------------------------------------------------------
# 第 1 层：逐个文件
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("path", TRACKED, ids=TRACKED_IDS)
def test_tracked_file_bytes_are_intact(path: Path):
    problems = _problems_for(path)
    assert not problems, (
        f"{path.name} 的字节被破坏了：\n  - " + "\n  - ".join(problems) +
        "\n修法：用 UTF-8 重写该文件。不要用 Windows PowerShell 5.1 的 "
        "Set-Content / Out-File（它们默认按系统 ANSI 代码页写）——"
        "改用本仓库的文件写入工具或 python 显式 encoding='utf-8'。"
    )
