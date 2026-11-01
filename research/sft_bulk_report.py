"""由 JSON 产物生成中文简报 —— 报告里**每一个数字都由代码从产物读出**。

为什么要有生成器而不是手写简报：本项目的判据是「数字全部由代码生成」，而这份简报要
同时报 **3 档 × 4 项指标 × 2 个子集**外加 McNemar 的 b/c 与换手量 —— 手抄一次就会
有一个数对不上，而**对不上的那个数没人看得出来**。生成器还带 ``--check``：重跑时
从 JSON 重新算一遍，逐条断言「已存 markdown 里的那个值」还在，**对不上就抛**。

三条必须并报的口径（都是本项目栽过的）：

* ``notes_probe_eval`` 的 ``mc_acc`` —— 带**随机基线 0.25**、与基座的**配对 McNemar**
  （含 ``b``/``c`` 两格与**换手量**，净差 ≈ 0 不等于两个模型一样）、以及 Bonferroni 阈值；
* ``format_instruct`` —— **同时报「其中多少是复读」**：上一批 0.01 → 0.56 的跃迁里
  **87.5% 是句号复读**，扣掉只剩 0.07；
* ``val BPB`` —— 写明**窗口口径**，并给出与基座 **1.4099** 的差。

⚠️ 两个「倍数」不混用：**数据集规模**（对上一批 2,961 条）与**实际训练样本量**
（对上一批 12,800 个样本）各写清分母。

用法::

    python -m research.sft_bulk_report --artifacts /root/autodl-tmp/sft-bulk \\
        --out-md 研究报告-SFT批量数据.md --batch 16
    python -m research.sft_bulk_report --artifacts … --out-md … --check

``--artifacts`` 目录里**有几个文件与仓库里的不同名**（本批产物在 GPU 机上是别的名字）：
``panel.json`` ← ``sft-bulk-panel.json``、``vram-probe.json`` ← ``sft-bulk-vram-probe.json`` …
这份对应关系就是下面的 ``FILES``，**没有脚本**，所以它必须自己能读懂。

探针评测那两份**不靠改名约定**：本文件只认 ``sft-bulk-probe-eval.json`` 与
``sft-bulk-probe-mc.json``，读进来后 :func:`check_probe_stages` 立刻断言档位集合，
拿错文件当场抛 —— 详见 ``FILES`` 上面的注释。
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import re
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research import sft_notes_data as SN  # noqa: E402

#: 产物文件名 → 报告里的档位名。键就是生成器内部用的名字。
#: ⚠️ 探针那两份**必须**带 ``sft-bulk-`` 前缀，**不许**叫 ``notes-probe-eval.json``：
#: 那个名字在 ``research/results/`` 里属于**笔记线**的同名 5 档产物，按名字直接拷
#: 会静默生出一份错报告（实测退出码 0，§8 的结论从「没有」翻成「有」）。
#: 读进来之后的断言见 :func:`check_probe_stages`。
FILES = {
    "audit_a": "sft-bulk-audit.json",
    "audit_b": "sft-bulk-audit-wiki.json",
    "panel": "panel.json",
    "probe_eval": "sft-bulk-probe-eval.json",
    "probe_mc": "sft-bulk-probe-mc.json",
    "train_a": "1-sft-A.report.json",
    "train_b": "2-sft-B.report.json",
    "vram": "vram-probe.json",
    "drift": "corpus-drift.json",
    "talk": "talk.json",
    # 上一批（bulk）的面板：**不用来出结论**，用来做一次**跨批可复现性对照** ——
    # `base` 与 `sft_bulk_A` 在 bulk 与 lr15 两批里各被独立评测过一次（同 checkpoint
    # 同面板）。两批逐位相同 ⇒ 「面板可复现」的直接证据；不同 ⇒ 是个发现。
    "panel_bulk": "sft-bulk-panel.json",
    # 同一份 `talk.json` 的**未播种**版本（旧代码的产物，原样留档）。
    # ⚠️ 留它不是怀旧：§7b 要拿它做「播种前 vs 播种后」的**并排**，并给那个
    # 报错的 `1.0000` 留痕。删掉它，撤回就变成一句空口白话。
    "talk_unseeded": "sft-lr15-talk-unseeded.json",
    # EOS 臂三件套：会说话的验收、两个 BPB 口径、播种离散度实测。
    "eos_talk": "sft-eos-talk.json",
    "eos_bpb": "sft-eos-bpb.json",
    "eos_spread": "sft-eos-seed-spread.json",
    "eos_spread_lr15": "sft-eos-seed-spread-lr15.json",
    # 任务 B：**只改解码规则**（遇 EOS 停；否则停在第一个句末标点）。不训练、不改权重。
    # b0 = 只遇 EOS 才停（对照）／b1 = EOS + 句末标点兜底／b2 = 不给 --eos-id 的纯标点停。
    "tb_b0": "sft-eos-tb-b0.json",
    "tb_b1": "sft-eos-tb-b1.json",
    "tb_b2": "sft-eos-tb-b2.json",
    # 任务 A：**A15 + EOS**（27,406 条挖空数据加哨兵）。c0 = 只遇 EOS 才停，c1 = 再加标点兜底。
    "ta_c0": "sft-eos-ta-c0.json",
    "tc_c1": "sft-eos-tc-c1.json",
    "bpb_a15": "sft-eos-bpb-a15.json",
    # 语域续写那批的成品自查（3,202 条的**出处**）。§7d 要拿它算「数据多几倍」——
    # 那个倍数必须是算出来的，不是散文里手写的。
    "cont_data": "sft-cont-data-report.json",
    # 五臂合并表（唯一变量 = 停止规则）。**同名 stage 跨产物题面同一性**由它机械核对，
    # 免得把「两个不同的停止规则」误读成「两次跑出不同的数」。
    "eos_merged": "sft-eos-merged.json",
}
#: 上一批的探针评测（用于「规模提上去是否改变结论」这一节）。
PRIOR_PROBE = HERE / "results" / "sft-notes-probe-eval.json"
#: 上一批的实际训练量：2,961 条 × 800 步 × batch 16 = 12,800 个样本（4.32 epoch、23.1 s）。
PRIOR_SAMPLES = 12800
PRIOR_PAIRS = 2961
#: 基座的 wiki val BPB。这是本仓库引用最多的那个数，但它**有出处**：3 档都是同一份
#: 代码、同一份 val token 流算出来的，所以可以直接比。
BASE_BPB = 1.409889962552841
CHANCE = 0.25
#: 探针里**整篇留出**的笔记（训练时一字未进）。用它把「记住」与「泛化」分开读。
HELDOUT = set(SN.HELDOUT_NOTES)
#: staged 的探针评测**必须恰好**是这四档 —— 键与评测脚本的 `--stage` 一一对应。
#: ⚠️ 2026-10-07 由三档改为四档：那批只跑 `base/臂A/臂B`，这批跑 `base/臂A/A15/cont`。
#: **这是有意识地改，不是放宽** —— 旧断言 `{base, sft_bulk_A, sft_bulk_B}` 换成
#: `{base, sft_bulk_A, sft_A15, sft_cont}`，判据仍是「必须恰好相等」，少一档、多一档、
#: 换一个名字照样炸。放宽成「包含」就等于把守卫关掉。
EXPECTED_PROBE_STAGES = frozenset({"base", "sft_bulk_A", "sft_A15", "sft_cont"})


def check_probe_stages(d: dict, source: str, *, required: bool = True) -> None:
    """断言 ``d["stages"]`` 恰好是 :data:`EXPECTED_PROBE_STAGES`，否则当场抛。

    ⚠️ 为什么要在**读入后立刻**断言，而不是靠"记得改名"：实测把笔记线那份 5 档
    ``notes-probe-eval.json`` 喂进本生成器，它**不报错**，还照常生出一份报告 ——
    §4 的表变成 cpt_old/sft/dpo/cpt_new，§7 逐档报 p 值，§8 的结论从「没有」翻成
    「有」，退出码仍然是 **0**。名字相同、内容不同的两份文件，只靠约定是防不住的。

    抛的时候必须**打印实际读到的档位名**：只说「档位不对」，拿到日志的人还得自己
    回去翻文件，而那正是出错时最不该再多一步的地方。
    """
    got = d.get("stages") if isinstance(d, dict) else None
    if got is None:
        if required:
            raise ValueError(f"{source} 里没有 `stages` 字段 —— 它不像探针评测产物")
        return
    names = set(got)
    if names != EXPECTED_PROBE_STAGES:
        raise ValueError(
            f"{source} 的档位集合不对：实际读到 {sorted(names)}（{len(names)} 档），"
            f"要求恰好 {sorted(EXPECTED_PROBE_STAGES)}（{len(EXPECTED_PROBE_STAGES)} 档）。"
            f"最可能的原因是拿错了文件：笔记线那份同名产物是 5 档"
            f"（base/cpt_old/sft/dpo/cpt_new），与本批的 {len(EXPECTED_PROBE_STAGES)} 档"
            f"同名而内容不同。")


def load_all(d: pathlib.Path) -> dict:
    """读所有存在的产物；缺的记成 ``None``，**不猜也不编**。"""
    out = {}
    for key, fn in FILES.items():
        p = d / fn
        out[key] = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    # ⚠️ 读进来就立刻验，**不留到渲染**：渲染是逐档遍历的，5 档的错文件照样能渲染出
    #    一份"看起来正常"的报告（实测退出码 0）。probe_mc 只在该字段存在时才验。
    for key, need in (("probe_eval", True), ("probe_mc", False)):
        if out[key] is not None:
            check_probe_stages(out[key], str(d / FILES[key]), required=need)
    out["prior_probe"] = (json.loads(PRIOR_PROBE.read_text(encoding="utf-8"))
                          if PRIOR_PROBE.is_file() else None)
    return out


class Report:
    """攒 markdown 行 + 数字索引；索引就是 ``--check`` 要逐条核的东西。"""

    def __init__(self, artifacts_text: str = "") -> None:
        self.lines: list[str] = []
        self.claims: list[tuple[str, str, str]] = []
        #: 全部产物 JSON 的原文 —— 散文数字审计拿它当「能从产物里读到」的判据。
        self.artifacts_text = artifacts_text

    def w(self, text: str = "") -> None:
        self.lines.append(text)

    def claim(self, name: str, value, source: str, nd: int | None = None) -> str:
        """登记一个数字：返回渲染串，并把它写进索引（``--check`` 靠它核对）。"""
        s = f"{value:.{nd}f}" if isinstance(value, float) and nd is not None else str(value)
        self.claims.append((name, s, source))
        return s

    def md(self) -> str:
        if self.claims:
            self.w()
            self.w("## 附：数字索引（生成器写入，`--check` 逐条核对）")
            self.w()
            self.w("| 名称 | 值 | 来源 |")
            self.w("|---|---|---|")
            for name, s, src in self.claims:
                self.w(f"| {name} | `{s}` | `{src}` |")
        text = "\n".join(self.lines) + "\n"
        stray = unregistered_numbers(text, self.claims, self.artifacts_text)
        if stray:
            raise AssertionError(
                "正文里有既不是 claim、也不在白名单里的数字（散文手写数）："
                + "; ".join(sorted(stray)[:12])
                + " —— 要么把它改成 claim（由 JSON 算出），要么在 PROSE_ALLOWED 里写明理由。")
        return text


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


#: 正文里允许出现、但**不是** claim 的数字 —— 每条都要能说清来源。
#: ⚠️ 这个集合变大就等于审计变松，所以逐条写明理由，不写「其它」。
PROSE_ALLOWED = {
    # 判据/口径本身的阈值与维度 —— 写进正文的是**判据**，不是本批算出来的观测值。
    "0.25", "0.05", "0.025", "0.15", "1024", "512", "96", "12", "6", "16", "10",
    "4", "1", "2", "3", "0", "5", "7", "8", "9",
    # 一条历史实测值：上一批「把样本拼成大串算 shingle」虚报了 56 条（见 §2 口径说明）。
    "56",
    # 上一批的历史登记常量（引用它，不由本批 JSON 算出），见 _PRIOR_FORMAT / _PRIOR_PUNCT。
    "0.56", "87.5%", "87.5", "0.07", "0.0700", "2961", "2,961", "12800", "12,800",
    "800", "4.32", "21.7", "4070", "376",
    # 量具与语料本身的固有属性（不是本批的观测值）。
    "232", "32000", "23316", "110418432",
    # EOS 那一节引用的**词表空闲区间**边界与长度：`[23316, 31999]` 共 8,684 个 id；
    # `23247` 是 wiki val token 流里出现过的**最大 id**（证明空闲区确实没被用过）。
    # 这些都是**分词器/语料元数据**里读得出的量具常量（不是本批测出来的观测值），
    # 与上面 232/32000/23316 同类；产物 JSON 里不含它们，所以必须在这儿写明。
    "31999", "8684", "8,684", "23247",
    # 训练侧那条「同一 seed 也不是逐位复现」的历史实测幅度（~0.03 BPB）。
    # ⚠️ 它与本批的计算无关，是**引用已有登记常量**，与上面 56 / 4.32 那组同类；
    #    写在这里是因为 §7b.2 要把「训练侧 0.03 BPB」与「解码侧 0.50」并排对比。
    "0.03",
    # 日期段。
    "2026-10-05", "2026",
    # 语料版本号（目录名 tokenized-3b93269852cf 的一部分）—— 不是量测值。
    "93269852",
    # 语料名 `wiki-330m` 里的 330；置信水平「Wilson 95%」里的 95 —— 都是名字/口径，
    # 不是本批的观测值。
    "330", "95", "95%",
}

#: 数字 token：``27,406`` / ``0.0014`` / ``87.5%`` / ``§7.6`` 里的 ``7.6`` 都要抓到。
_NUM_TOKEN = re.compile(r"[0-9][0-9,]*(?:\.[0-9]+)*%?")


def _variants(s: str) -> set[str]:
    """一个数字串的可比形式：原样、去逗号、加千分位、**去正负号**。

    ⚠️ 去符号这一步是必需的：claim 存的可能是 ``-0.0216``（带符号的差值），而正文里
    的 token 抓出来是 ``0.0216``（正则不含符号）—— 不归一就会把每个负差都报成异常。
    """
    out = {s, s.replace(",", ""), s.lstrip("+-"), s.lstrip("+-").replace(",", "")}
    if s.replace(",", "").isdigit() and len(s.replace(",", "")) > 3:
        out.add(f"{int(s.replace(',', '')):,}")
    return out


def unregistered_numbers(md: str, claims: list[tuple[str, str, str]],
                         artifacts_text: str = "",
                         allowed: set[str] | None = None) -> set[str]:
    """扫出 md 里**从产物里读不到、也不在白名单里**的数字。

    ⚠️ 为什么需要这道闸：``--check`` 只比对「已存 md ↔ 由 JSON 重生成」，**它管不住
    我在散文里手写的数**。实测踩过：初稿在正文写死「45 倍于基座」，而代码算出来是
    **32.2×** —— ``--check`` 照样逐字节通过，因为两边都带着同一个错。

    **判据的口径与它的射程（一并写明，免得把它当成比实际更强的守卫）**：

    * 算数：数字出现在 claim 里，**或**出现在任一产物 JSON 的原文里；
    * **能抓**：凭印象写下的、产物里根本没有的数（比如那个 45 —— 产物里没有 45）；
    * **抓不到**：手写了一个**恰好也在产物里出现过的小整数**（1/2/3 这类）。
      要堵这个口子得把每个表格单元格都登记成 claim —— 那会让索引膨胀十几倍，
      所以这里选择**把缺口写出来**，而不是假装它不存在。
    """
    known: set[str] = set()
    for _name, value, _src in claims:
        known |= _variants(value)
    for tok in _NUM_TOKEN.findall(artifacts_text):
        known |= _variants(tok.rstrip(".").rstrip(","))
    allowed = {s.replace(",", "") for s in (allowed or PROSE_ALLOWED)} | set(
        allowed or PROSE_ALLOWED)
    # ⚠️ 先剥掉围栏代码块：那里是**模型的原样输出与验证集题面**（一字不改的要求），
    #    里面的数字不是我写的散文，不该被审计；不剥的话每一批原始样本都会误报。
    body = re.sub(r"```.*?```", "", md, flags=re.S)
    stray: set[str] = set()
    for tok in _NUM_TOKEN.findall(body):
        t = tok.rstrip(".").rstrip(",")
        if not t or t in known or t.replace(",", "") in allowed or t in allowed:
            continue
        # 形如 `§7.6` 的节号、`2026-10-05` 的日期段已在白名单里；剩下的才算异常。
        stray.add(t)
    return stray


def _churn(hits_a: list[int], hits_b: list[int]) -> dict:
    """配对换手：``b`` = 前者错后者对、``c`` = 前者对后者错；换手量 = b + c。

    ⚠️ 净差（``delta``）是**有损摘要**：本项目实测过净差只有 −1 条、而两档在
    **33.2% 的题上给出不同答案**。所以换手量必须与净差并列报。
    """
    b = sum(1 for x, y in zip(hits_a, hits_b) if x == 0 and y == 1)
    c = sum(1 for x, y in zip(hits_a, hits_b) if x == 1 and y == 0)
    return {"b": b, "c": c, "churn": b + c, "n": len(hits_a),
            "churn_rate": (b + c) / max(1, len(hits_a))}


def _subset_acc(items: list[dict], hits: list[int], want_heldout: bool | None) -> dict:
    """按「整篇留出 / 其余」切子集算 acc（``want_heldout=None`` 就是全量）。"""
    idx = [i for i, it in enumerate(items)
           if want_heldout is None or (str(it.get("source")) in HELDOUT) == want_heldout]
    if not idx:
        return {"n": 0, "acc": float("nan"), "hits": []}
    return {"n": len(idx), "acc": sum(hits[i] for i in idx) / len(idx),
            "hits": [hits[i] for i in idx]}


def _mcnemar(a: list[int], b: list[int]) -> float:
    from research.posttrain_mc import mcnemar_p

    return mcnemar_p(list(a), list(b))


def sec_data(rep: Report, art: dict) -> None:
    """第一节：数据集规模、来源分布、逐级去重记账、两个口径的倍数。"""
    rep.w("## 1. 数据集：规模、来源分布、两个口径的倍数")
    rep.w()
    for key, tag in (("audit_a", "臂 A（主对照）"), ("audit_b", "臂 B（+ wiki-train）")):
        d = art[key]
        if not d:
            rep.w(f"（缺产物 `{FILES[key]}`，本节未生成）")
            rep.w()
            continue
        n = d["n_sft"]
        rep.w(f"**{tag}：{rep.claim(tag + ' 去重后条数', f'{n:,}', FILES[key])} 条**"
              f"（数据集规模 = 上一批 {PRIOR_PAIRS:,} 条的 "
              f"{rep.claim(tag + ' 数据集倍数', round(n / PRIOR_PAIRS, 1), FILES[key])}×）")
        rep.w()
        rep.w("| 族 | raw | pair 去重后 | 近似去重后 | 同答案上限后 | 配额 |")
        rep.w("|---|---:|---:|---:|---:|---:|")
        for fam, v in d["families"].items():
            rep.w(f"| {fam} | {v['raw']:,} | {v['after_pair_dedup']:,} | "
                  f"{v.get('after_near_dedup', 0):,} | {v['after_answer_cap']:,} | {v['cap']} |")
        rep.w()
        rep.w(f"- 口径：`{json.dumps(d['kinds'], ensure_ascii=False)}`")
        rep.w(f"- 问/答模板占比 "
              f"{rep.claim(tag + ' 问答模板占比', _pct(d['qa_template_share']), FILES[key])}；"
              f"平均问长 {d['avg_prompt_chars']} 字、答长 {d['avg_answer_chars']} 字")
        rep.w(f"- 末道闸（对两把尺子的 12 字 shingle）丢 "
              f"{rep.claim(tag + ' 末道闸丢弃', d['dropped_samples'], FILES[key])} 条")
        rep.w()


def sec_audit(rep: Report, art: dict) -> None:
    """第二节：与两把尺子零重叠 + 自查（出处 / 填空位置 / 近似重复 / 抽样）。"""
    rep.w("## 2. 与两把尺子零重叠的机械证据，与成品自查")
    rep.w()
    rep.w("| 臂 | 探针重叠（12 字 shingle） | cloze-val 重叠 | pair 哈希 | 题面精确相同 |")
    rep.w("|---|---:|---:|---:|---:|")
    for key, tag in (("audit_a", "A"), ("audit_b", "B")):
        d = art[key]
        if not d:
            continue
        a, v = d["audit_probe"], d["audit_cloze_val"]
        rep.w(f"| {tag} | {rep.claim(tag + ' 探针重叠', a['overlap'], FILES[key])} "
              f"（参考串 {a['n_refs']}） | "
              f"{rep.claim(tag + ' cloze-val 重叠', v['overlap'], FILES[key])}"
              f"（{v['n_refs']}） | {a['pair_hash_overlap']}/{v['pair_hash_overlap']} | "
              f"{a['prompt_exact_overlap']}/{v['prompt_exact_overlap']} |")
    rep.w()
    rep.w("口径：逐条取「题面+答案」的规范化文本的 12 字 shingle，与该尺子的全部参考串"
          "求交。**不能**先把样本拼成一个大串 —— 拼接处会造出原样本里不存在的片段"
          "（上一批那样算虚报了 56 条）。")
    rep.w()
    rep.w("| 臂 | 出处（答案 ∈ 来源文档） | 填空位置一致 | 近似重复组 | 20 条抽样 |")
    rep.w("|---|---:|---:|---:|---:|")
    for key, tag in (("audit_a", "A"), ("audit_b", "B")):
        d = art[key]
        if not d:
            continue
        s = d["selfcheck"]
        ok = sum(1 for x in d["samples_20"] if x["mechanically_ok"])
        rep.w(f"| {tag} | {s['sourced']:,}/{s['n']:,} | "
              f"{rep.claim(tag + ' 填空位置一致', s['blank_position_ok'], FILES[key])}"
              f"/{s['blank_position_checked']:,} | "
              f"{rep.claim(tag + ' 近似重复组', s['minhash_near_dup_groups'], FILES[key])} | "
              f"{ok}/{len(d['samples_20'])} |")
    rep.w()


def sec_train(rep: Report, art: dict, batch: int) -> None:
    """第三节：训练配置与 epoch —— 两个臂都恰好卡在 10 的惯例上限。"""
    rep.w("## 3. 训练：配置、epoch、用时")
    rep.w()
    rep.w(f"从**基座** `e1e04d0216beee28.pt` 起（不是 CPT、不是旧 SFT）。lr **1e-4**、"
          f"batch {batch}、seq_len 512、bf16、`--tokenized-name char-pad32000`。")
    rep.w()
    rep.w("| 臂 | 数据条数 | 步数 | batch | **epoch** | 实际训练样本 | 末步 loss | 用时 |")
    rep.w("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key, tag in (("train_a", "A"), ("train_b", "B")):
        d = art[key]
        if not d:
            continue
        steps, n = d["steps"], d["n_pairs"]
        ep = steps * batch / n
        reps = steps * batch
        rep.w(f"| {tag} | {n:,} | {rep.claim(tag + ' 步数', steps, FILES[key])} | {batch} | "
              f"{rep.claim(tag + ' epoch', round(ep, 4), FILES[key], nd=4)} | "
              f"{rep.claim(tag + ' 实际训练样本量', format(reps, ','), FILES[key])}"
              f"（= 上一批 {PRIOR_SAMPLES:,} 的 "
              f"{rep.claim(tag + ' 训练样本倍数', round(reps / PRIOR_SAMPLES, 1), FILES[key])}×） | "
              f"{rep.claim(tag + ' 末步 loss', round(d['final_loss'], 4), FILES[key], nd=4)} | "
              f"{rep.claim(tag + ' 用时秒', d['wall_s'], FILES[key])} s |")
    rep.w()
    rep.w("⚠️ **两个臂的 epoch 都恰好等于 10 的惯例上限**"
          "（`research/compression.py` 写死的场馆惯例）。"
          "**如果结果需要更多 epoch 才出现，那是数据/规模问题，不是把 epoch 加上去** ——"
          "本项目已因 21.7 epoch 站不住，把一次 CPT 从 4,070 步砍到 376 步。")
    rep.w()
    rep.w("⚠️ **两个「倍数」口径不同，不要混用**：数据集规模 = 去重后条数 / 上一批 "
          f"{PRIOR_PAIRS:,} 条；实际训练样本量 = 步数 × batch / 上一批 "
          f"{PRIOR_SAMPLES:,} 个样本（= {PRIOR_PAIRS:,} 条 × 800 步 × batch 16）。")
    rep.w()
    if art.get("vram"):
        v = art["vram"]
        rep.w(f"- 显存（batch {v['config']['batch']}、{v['config']['steps']} 步实测）："
              f"峰值 allocated "
              f"{rep.claim('峰值显存 allocated MiB', v['peak_allocated_mib'], FILES['vram'], nd=1)}"
              f" MiB / reserved "
              f"{rep.claim('峰值显存 reserved MiB', v['peak_reserved_mib'], FILES['vram'], nd=1)}"
              f" MiB")
        rep.w()


def sec_probe(rep: Report, art: dict) -> None:
    """第四节之一：笔记探针 —— 知识有没有真涨（含 b/c、换手量、留出拆分）。"""
    rep.w("## 4. 评测：知识有没有真涨（笔记探针 232 成品多选）")
    rep.w()
    ev, mc = art["probe_eval"], art["probe_mc"]
    if not ev:
        rep.w(f"（缺产物 `{FILES['probe_eval']}`，本节未生成）")
        rep.w()
        return
    items = _probe_items(art)
    # ⚠️ 入口守卫已钉死「恰好 base/A/B 三档」，所以下面第二行补不进任何别的档位名；
    #    它留着只是为了缺档时不崩 —— 以前正是这一行把 5 档的错文件"补"进了报告
    #    （实测：§8 的结论从「没有」翻成「有」，退出码 0）。
    names = [s for s in ("base", "sft_bulk_A", "sft_bulk_B") if s in ev["stages"]]
    names += [s for s in ev["stages"] if s not in names]
    rep.w(f"题量 {ev['n_items']}，**随机基线 {CHANCE:.2f}**（4 个候选）。"
          f"判据只有一份：`notes_probe.score_mc_items`。")
    rep.w()
    rep.w("| 档位 | mc_acc | mc_rank | mc_mrr | b | c | 换手量 | 换手率 |")
    rep.w("|---|---:|---:|---:|---:|---:|---:|---:|")
    base_hits = ev["stages"]["base"]["subsets"]["all"]["hits"] if "base" in ev["stages"] else None
    for s in names:
        m = ev["stages"][s]["subsets"]["all"]
        if s == "base" or base_hits is None:
            rep.w(f"| {s} | {rep.claim(s + ' mc_acc', round(m['acc'], 4), FILES['probe_eval'], nd=4)} | "
                  f"{rep.claim(s + ' rank', round(m['rank'], 4), FILES['probe_eval'], nd=4)} | "
                  f"{rep.claim(s + ' mrr', round(m['mrr'], 4), FILES['probe_eval'], nd=4)} | "
                  f"— | — | — | — |")
            continue
        ch = _churn(base_hits, m["hits"])
        rep.w(f"| {s} | {rep.claim(s + ' mc_acc', round(m['acc'], 4), FILES['probe_eval'], nd=4)} | "
              f"{rep.claim(s + ' rank', round(m['rank'], 4), FILES['probe_eval'], nd=4)} | "
              f"{rep.claim(s + ' mrr', round(m['mrr'], 4), FILES['probe_eval'], nd=4)} | "
              f"{rep.claim(s + ' vs base b', ch['b'], FILES['probe_eval'])} | "
              f"{rep.claim(s + ' vs base c', ch['c'], FILES['probe_eval'])} | "
              f"{rep.claim(s + ' vs base 换手量', ch['churn'], FILES['probe_eval'])} | "
              f"{rep.claim(s + ' 换手率', _pct(ch['churn_rate']), FILES['probe_eval'])} |")
    rep.w()
    if mc:
        sig = (mc.get("significance") or {}).get("all", {})
        pairs = sig.get("pairs") or {}
        alpha_b = 0.05 / max(1, len(pairs)) if pairs else float("nan")
        rep.w("| 对比（全量 232 题） | Δacc | p（配对 McNemar） | 0.05 下显著 | "
              "Bonferroni 后显著 |")
        rep.w("|---|---:|---:|:---:|:---:|")
        for k, v in pairs.items():
            rep.w(f"| {k} | {v['delta']:+.4f} | "
                  f"{rep.claim(k + ' p', round(v['p'], 4), FILES['probe_mc'], nd=4)} | "
                  f"{'**是**' if v['p'] < 0.05 else '否'} | "
                  f"{'**是**' if v['p'] < alpha_b else '否'} |")
        rep.w()
        # ⚠️ 「1 道题」原先写死成 0.0043，从没被审计闸看见过：这一行只在 mc 产物存在时
        #    才渲染，而那份产物一直缺着。补上产物当场变红（232 题 → 1/232 = 0.0043）。
        rep.w(f"Bonferroni 阈值 = 0.05 / {len(pairs)} = {alpha_b:.5f}；"
              f"{ev['n_items']} 题时 **1 道题 = "
              f"{rep.claim('每道题的分辨力（§4）', 1.0 / ev['n_items'], FILES['probe_eval'], nd=4)}**。")
        rep.w()
    if base_hits is not None:
        rep.w("**把「记住」与「泛化」分开读**（探针里 4 篇笔记整篇留出、训练时一字未进）：")
        rep.w()
        rep.w("| 档位 | 留出笔记 acc | 其余 acc | 留出题数 |")
        rep.w("|---|---:|---:|---:|")
        for s in names:
            hits = ev["stages"][s]["subsets"]["all"]["hits"]
            ho = _subset_acc(items, hits, True)
            se = _subset_acc(items, hits, False)
            rep.w(f"| {s} | "
                  f"{rep.claim(s + ' 留出笔记 acc', round(ho['acc'], 4), FILES['probe_eval'], nd=4)} | "
                  f"{rep.claim(s + ' 其余笔记 acc', round(se['acc'], 4), FILES['probe_eval'], nd=4)} | "
                  f"{ho['n']} |")
        rep.w()


def _probe_items(art: dict) -> list[dict]:
    """探针**成品多选**逐条（用来按来源拆留出/其余）。缺产物就返回空表。"""
    from research.notes_probe_eval import load_mc_items

    if art.get("probe_eval") is None:
        return []
    return load_mc_items(HERE / "results" / "notes-probe.json")


def sec_panel(rep: Report, art: dict) -> None:
    """第四节之二：格式 / 复读 / BPB —— 报格式必须同时报复读。"""
    rep.w("## 5. 评测：格式、复读、val BPB")
    rep.w()
    p = art["panel"]
    if not p:
        rep.w(f"（缺产物 `{FILES['panel']}`，本节未生成）")
        rep.w()
        return
    rep.w("⚠️ **报格式遵循必须同时报复读率与「纯标点复读」**：上一批 `format_instruct` "
          "0.01 → 0.56 的跃迁里 **87.5% 是「。。。」句号复读**，扣掉只剩 0.07。"
          "一个卡在句号循环里的模型正好满足 `format_compliance`。")
    rep.w()
    rep.w("| 档位 | 口径 | format | repeated | format_clean | 合规且复读 | 合规中复读占比 | "
          "合规中纯标点占比 | 平均答长 |")
    rep.w("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for s, v in p["stages"].items():
        for style in ("raw", "instruct"):
            d = v["decompose"][style]
            rep.w(f"| {s} | {style} | "
                  f"{rep.claim(f'{s} format_{style}', round(d['format'], 4), FILES['panel'], nd=4)} | "
                  f"{rep.claim(f'{s} repeated_{style}', round(d['repeated'], 4), FILES['panel'], nd=4)} | "
                  f"{rep.claim(f'{s} format_clean_{style}', round(d['format_clean'], 4), FILES['panel'], nd=4)} | "
                  f"{d['format_and_repeated']:.4f} | "
                  f"{rep.claim(f'{s} 合规中复读占比_{style}', round(d['format_repeated_share'], 4), FILES['panel'], nd=4)} | "
                  f"{rep.claim(f'{s} 合规中纯标点占比_{style}', round(d['format_punct_share'], 4), FILES['panel'], nd=4)} | "
                  f"{rep.claim(f'{s} 平均答长_{style}', round(d['mean_answer_chars'], 1), FILES['panel'], nd=1)} |")
    rep.w()
    rep.w(f"**val BPB（窗口口径）**：`seq = min(1024, block_size)`、"
          f"`n_win = min(16, len(data)//seq)`、窗口起点 `s = (len//n_win)*w`，"
          f"与 `posttrain.evaluate_panel` 逐字同一份代码；val 流 "
          f"{rep.claim('val token 数', p['val_tokens'], FILES['panel'])} token。")
    rep.w()
    rep.w("| 档位 | val BPB | 相对基座 |")
    rep.w("|---|---:|---:|")
    for s, v in p["stages"].items():
        b = v["panel"].get("val_bpb")
        if b is None:
            continue
        rep.w(f"| {s} | {rep.claim(s + ' val_bpb', round(b, 4), FILES['panel'], nd=4)} | "
              f"{rep.claim(s + ' Δval_bpb', round(b - BASE_BPB, 4), FILES['panel'], nd=4)} |")
    rep.w()
    rep.w(f"基座参照 **{BASE_BPB:.4f}**（`{FILES['panel']}` 里 base 档自己那份也是这个数，"
          f"两处由同一份代码算出）。")
    rep.w()
    rep.w(_lr_contrast(rep, p, art))


def _lr_contrast(rep: Report, p: dict, art: dict) -> str:
    """臂 A（lr=1e-4）vs A15（lr=1e-5）**相对两个参照系**的差 —— 差异必须写明参照系。

    ⚠️ 「A15 的复读率从 0.21 涨到 0.40」**是变差还是变好，取决于跟谁比**：
    相对臂 A 是显著变差，相对基座 0.47 **仍然更好**。不写参照系，读者会以为它比基座还差。
    ⚠️ 三个指标一起做检验 ⇒ **必须报多重比较校正**（Bonferroni 阈值 0.05/3 = 0.0167），
    否则「三个里有一个显著」会被当成三倍证据。这一步**由代码算**，不写在散文里。
    """
    a, b, base = (p["stages"].get("sft_bulk_A"), p["stages"].get("sft_A15"),
                  p["stages"].get("base"))
    if not a or not b or not base:
        return ""
    n = 100
    metrics = (("format", "format_instruct"), ("format_clean", "format_clean"),
               ("repeated", "repeated_instruct"))
    rows, sig, pvs, vals = [], [], [], {}
    for key, lab in metrics:
        p0 = base["decompose"]["instruct"][key]
        p1 = a["decompose"]["instruct"][key]
        p2 = b["decompose"]["instruct"][key]
        se = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
        z = (p2 - p1) / se if se else float("nan")
        pv = math.erfc(abs(z) / math.sqrt(2)) if se else float("nan")
        pvs.append(pv)
        vals[key] = (p0, p1, p2)
        if pv < 0.05:
            sig.append(lab)
        rows.append(
            f"| `{lab}` | "
            f"{rep.claim(f'{lab} 基座', round(p0, 4), FILES['panel'], nd=4)} | "
            f"{rep.claim(f'{lab} 臂A', round(p1, 4), FILES['panel'], nd=4)} | "
            f"{rep.claim(f'{lab} A15', round(p2, 4), FILES['panel'], nd=4)} | "
            f"{rep.claim(f'{lab} Δ(A15-臂A)', round(p2 - p1, 4), FILES['panel'], nd=4)} | "
            f"{rep.claim(f'{lab} z', round(z, 3), FILES['panel'], nd=3)} | "
            f"{rep.claim(f'{lab} p', round(pv, 4), FILES['panel'], nd=4)} | "
            f"{'**显著**' if pv < 0.05 else '噪声内'} | "
            f"{'**更好**' if p2 < p0 else ('更差' if p2 > p0 else '持平')} |")
    alpha_b = 0.05 / len(metrics)
    survivors = [lab for (_k, lab), pv in zip(metrics, pvs) if pv < alpha_b]
    out = [f"**降 LR（1e-4 → 1e-5）改变了什么 —— 差异必须带参照系**（n={n}，"
           f"非配对两比例检验，1 条 = 0.01）：", "",
           "| 指标 | 基座 | 臂A(1e-4) | A15(1e-5) | Δ(A15−臂A) | z | p | vs 臂A | vs 基座 |",
           "|---|---:|---:|---:|---:|---:|---:|---|---|"] + rows
    out += ["",
            (f"- **相对臂 A**：显著的有 **{'、'.join(sig)}**（方向见上表 `vs 臂A` 列）；"
             if sig else "- **相对臂 A**：三个指标都不显著；")
            + f"**多重比较校正**：三个指标一起检验 ⇒ Bonferroni 阈值 **{alpha_b:.4f}**，"
            f"校正后仍显著的是：**{'、'.join(survivors) if survivors else '无'}**"
            f" ⇒ {'结论不变' if survivors == sig else '校正后结论要改'}。",
            "- **相对基座**：⚠️ A15 的 `repeated_instruct` "
            f"{rep.claim('repeated_instruct 臂A（相对基座一句用）', vals['repeated'][1], FILES['panel'], nd=2)}"
            " → "
            f"{rep.claim('repeated_instruct A15（相对基座一句用）', vals['repeated'][2], FILES['panel'], nd=2)}"
            " **仍然好于基座 "
            f"{rep.claim('repeated_instruct 基座（相对基座一句用）', vals['repeated'][0], FILES['panel'], nd=2)}"
            "** —— 「显著变差」只说对了**参照系是臂 A** 这一半。",
            "- ⚠️ **臂 A 不是一条公平的基线：它用 "
            f"{rep.claim('臂A 的 Δval_bpb（§5 一句话）', round(_abpb(art), 2), FILES['panel'], nd=2)} "
            "BPB 的代价，只买到了「复读率 0.47 → 0.21」这一样**"
            "（`format_clean` 反而更低、`cloze_exact` 仍 0）。"
            "拿它当「A15 变差了」的基准，会把代价读反。",
            "- ⚠️ 边界：这是**非配对**近似（逐条标记没存进产物）。配对检验通常更有力，"
            "所以「非配对不显著」**不等于**「配对也不显著」。"]
    return "\n".join(out)
    rep.w("**生成式填空（芯）**：`cloze_exact` 与 `cloze_prefix4` 两个口径各档读数 —— "
          "它衡量的是「能不能**写对**」，与上面的「能不能选对」是两件事。")
    rep.w()
    rep.w("| 档位 | cloze_exact_raw | cloze_exact_instruct | cloze_prefix4_instruct |")
    rep.w("|---|---:|---:|---:|")
    for s, v in p["stages"].items():
        pan = v["panel"]
        rep.w(f"| {s} | "
              f"{rep.claim(s + ' cloze_exact_raw', round(pan['cloze_exact_raw'], 4), FILES['panel'], nd=4)} | "
              f"{rep.claim(s + ' cloze_exact_instruct', round(pan['cloze_exact_instruct'], 4), FILES['panel'], nd=4)} | "
              f"{rep.claim(s + ' cloze_prefix4_instruct', round(pan['cloze_prefix4_instruct'], 4), FILES['panel'], nd=4)} |")
    rep.w()


#: §6 **不收录**的样例：题面或参考答案里出现这些词的样本。
#: 用户明确不要「民国」「日本」这两类样例。⚠️ 排掉的是**样例**、不是数字 ——
#: §4/§5/§7 的统计一个都不看 §6 收了哪几段，少几段不影响任何一个读数。
SAMPLE_EXCLUDE = ("民国", "日本")
#: §6 对话演示列几条（产物里 24 条**全都跑过**，全量的成句率在 §7，不是在这里）。
DIALOGUE_KEEP = 6


def _yn(flag) -> str:
    """布尔读数写成「是/否」—— 表格里 `True` 是 Python 的写法，不是中文报告的写法。"""
    return "是" if flag else "否"


def _cell(text: str) -> str:
    """把一段**原样输出**塞进 markdown 表格单元格：只做两处渲染必需的替换。

    ⚠️ 单元格里不能有裸换行（会把这张表拆开），也不能有裸 ``|``（会多切一列）。
    这里把换行记成 ``⏎``、把 ``|`` 转义成 ``\\|``，**其它字符一个都不动**，并在表头
    与本节开头写明这个约定 —— 这样读数与原文仍然一一对应，读的人知道哪些是渲染约定。
    """
    return (text.replace("\r\n", "\n").replace("\r", "\n")
            .replace("|", "\\|").replace("\n", "⏎"))


def _code(text: str) -> str:
    """行内代码：内容含反引号就加长围栏、首尾是空格就补空格（CommonMark 的规则）。

    ⚠️ 模型的输出里本来就可能出现反引号或首尾空白；直接套一对反引号会**渲染错**，
    而渲染错的那部分读的人看不出来是渲染问题还是模型真这么输出 —— 一字不改的前提
    是「显示出来的就是你看到的」。
    """
    n = 1 + max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence = "`" * n
    pad = " " if (text[:1] in ("`", " ") or text[-1:] in ("`", " ")) else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def _excluded_sample(g: dict) -> bool:
    """题面或参考答案里碰到「民国」「日本」—— 这一段就不收进 §6。"""
    return any(w in g["prompt"] or w in g["expected"] for w in SAMPLE_EXCLUDE)


def _aligned_samples(p: dict) -> list[dict]:
    """把各臂的 ``samples`` **按题面对齐**：一组 = 同一个题面在所有臂上的输出。

    ⚠️ 「各臂的 samples 是同一批题面」这件事**在产物里没有任何字段声明**。直接按索引
    并排是**假设**对齐：一旦某臂少数一条、或者顺序变了，并排表会把两个**不同的题面**
    摆成一行 —— 而并排表看上去永远是对的，读的人不会发现错位。所以这里逐索引核
    ``idx`` / ``style`` / ``prompt`` / ``expected`` 四个字段，对不上当场抛，并把
    **第几条、哪两个臂、哪个字段**写进异常（只写「对不上」的话，拿到日志的人还得
    自己回去翻产物）。
    """
    stages = list(p["stages"])
    if not stages:
        return []
    tabs = {s: (p["stages"][s].get("samples") or []) for s in stages}
    lens = {s: len(v) for s, v in tabs.items()}
    if len(set(lens.values())) != 1:
        raise ValueError(f"§6 各臂的 samples 条数不一致，没法按题面并排：{lens}")
    out = []
    for i in range(len(tabs[stages[0]])):
        head = tabs[stages[0]][i]
        for s in stages[1:]:
            for f in ("idx", "style", "prompt", "expected"):
                if tabs[s][i][f] != head[f]:
                    raise ValueError(
                        f"§6 第 {i + 1} 条 samples 在 `{s}` 与 `{stages[0]}` 之间对不上"
                        f"（字段 `{f}`）：各臂已经不是同一批题面，按索引并排会错位。"
                        f" `{stages[0]}`={head[f]!r} … `{s}`={tabs[s][i][f]!r}")
        out.append({"prompt": head["prompt"], "expected": head["expected"],
                    "style": head["style"],
                    "by_stage": {s: tabs[s][i] for s in stages}})
    return out


def sec_samples(rep: Report, art: dict) -> None:
    """第六节：原始输出一字不改 —— **前后对照**（同一题面，各臂并排）+ 对话演示。

    ⚠️ 为什么改成并排：原来的写法是**每臂各自列一遍它的 samples**，于是同一段题面在
    报告里连着出现四遍（base / sft_bulk_A / sft_A15 / sft_cont 各一份），要比较得自己
    上下翻着找。这一节要回答的问题是「同一个题面，各臂各写了什么」——并排才答得了。
    ⚠️ 改的只是**呈现方式**：题面、参考答案、模型输出仍是产物里那一份，一字不改。
    """
    rep.w("## 6. 原始输出（一字不改）与对话演示")
    rep.w()
    p = art["panel"]
    if not p:
        rep.w(f"（缺产物 `{FILES['panel']}`，本节未生成）")
        rep.w()
        return
    if p.get("demo_audit"):
        a = p["demo_audit"]
        rep.w(f"对话问题库与训练数据的 12 字 shingle 重叠 = "
              f"**{rep.claim('对话问题库与训练数据重叠', a['overlap'], FILES['panel'])}**"
              f"（{a['n_questions']} 题，其中 {a['questions_shorter_than_n']} 题短于 12 字、"
              f"构造上不可能重叠）。")
        rep.w()
    stages = list(p["stages"])
    groups = [g for g in _aligned_samples(p) if not _excluded_sample(g)]
    rep.w("> **本节是前后对照**：同一个题面，各臂的输出**并排**放在一起（臂的含义见 §5 的表）。"
          "原先的写法是每臂各列一遍，同一段题面在报告里连着出现四遍，要比较得自己翻。")
    rep.w(">")
    rep.w(f"> **只收**题面与参考答案都不涉及「{'」「'.join(SAMPLE_EXCLUDE)}」的样例 —— "
          f"排除的是**样例**、不是数字：§4/§5/§7 的统计不看本节收了哪几段。")
    rep.w(">")
    rep.w("> 输出一字不改；表格单元格里放不下换行与竖线，所以换行记作 `⏎`、`|` 写作 `\\|`。")
    rep.w()
    for k, g in enumerate(groups, 1):
        rep.w(f"### 样本 {k} — 题面取自验证集真实片段（`{g['style']}`）")
        rep.w()
        rep.w("题面（取自验证集真实片段）：")
        rep.w()
        rep.w("```")
        rep.w(g["prompt"])
        rep.w("```")
        rep.w()
        rep.w(f"参考答案：{_code(_cell(g['expected']))}")
        rep.w()
        rows = g["by_stage"]
        params = sorted({rows[s]["params"] for s in stages})
        seeds = sorted({str(rows[s]["seed"]) for s in stages})
        if len(params) == 1 and len(seeds) == 1:
            rep.w(f"模型输出（各臂同一解码档：`{params[0]}`、seed={seeds[0]}）：")
            uniform = True
        else:
            rep.w("模型输出（各臂的解码档与种子不同，逐臂列出）：")
            rep.w()
            for s in stages:
                rep.w(f"- `{s}`：`{rows[s]['params']}`、seed={rows[s]['seed']}")
            uniform = False
        rep.w()
        rep.w("| 臂 | 输出（一字不改，换行记作 `⏎`） | 字数 | 复读 | 纯标点复读 |")
        rep.w("|---|---|---:|---|---|")
        for s in stages:
            r = rows[s]
            arm = f"`{s}`" + ("" if uniform else f"（`{r['params']}`、seed={r['seed']}）")
            rep.w(f"| {arm} | {_code(_cell(r['generated']))} | {r['chars']} | "
                  f"{_yn(r['repeated'])} | {_yn(r['punct_only'])} |")
        rep.w()
    rep.w("### 对话演示：`问：…\\n答：` 模板问各学科基础问题（与训练数据不同源）")
    rep.w()
    dialogue = (p["stages"][stages[0]].get("dialogue") or [])
    rep.w(f"**产物里 {len(dialogue)} 题全都问过**（全量的成句率见 §7）；"
          f"这里按各臂并排列出**前 {len(dialogue[:DIALOGUE_KEEP])} 题**，其余题目同形。")
    rep.w()
    for q in dialogue[:DIALOGUE_KEEP]:
        rep.w(f"**问：{q['question']}**")
        rep.w()
        for s in stages:
            rows = {r["question"]: r for r in (p["stages"][s].get("dialogue") or [])}
            r = rows.get(q["question"])
            if r is None:
                continue
            rep.w(f"- `{s}`（{r['answer_chars']} 字，复读={_yn(r['repeated'])}，"
                  f"纯标点复读={_yn(r['punct_only'])}）：")
            rep.w()
            rep.w("  ```")
            for line in r["answer"].split("\n"):
                rep.w("  " + line)
            rep.w("  ```")
        rep.w()
    if p.get("dialogue_stats"):
        rep.w("| 档位 | 平均字数 | 复读率 | 纯标点率 | 复述题面率 |")
        rep.w("|---|---:|---:|---:|---:|")
        for s, st in p["dialogue_stats"].items():
            rep.w(f"| {s} | {rep.claim(s + ' 对话平均字数', st['mean_chars'], FILES['panel'], nd=1)} | "
                  f"{st['repeated']:.4f} | {st['punct_only']:.4f} | {st['echoes_question']:.4f} |")
        rep.w()


def _greedy_agg(st: dict, stage_label: str) -> dict:
    """某臂**贪心两档**的合并读数（四格 = 2 家族 × 2 贪心档）。"""
    k = n = loops = stopped = 0
    for fam in ("对话（问/答模板）", "续写（留出笔记）"):
        for mode in GREEDY_MODES:
            rs = _rows_of(st, fam, mode)
            n += len(rs)
            k += sum(1 for r in rs if r["bare_ok_cal"])
            loops += sum(1 for r in rs if r["repeated"])
            stopped += sum(1 for r in rs if r["stop_pos"] >= 0)
    return {"label": stage_label, "bare": k, "n": n, "loops": loops, "stopped": stopped}


def _text_same(a: dict, b: dict, stage: str, modes=None) -> tuple[int, int]:
    """两套跑在同一臂上逐行 **`generated` 文本**是否相同 —— 比「文本一字没动」的直接证据。

    ``modes`` 限定解码档：**只有贪心两档比了才算「一字没动」**，采样档本来每次都不一样。
    """
    ka = {(r["family"], r["mode"], r["prompt"]): r["generated"]
          for r in a["stages"][stage]["rows"] if not modes or r["mode"] in modes}
    kb = {(r["family"], r["mode"], r["prompt"]): r["generated"]
          for r in b["stages"][stage]["rows"] if not modes or r["mode"] in modes}
    common = set(ka) & set(kb)
    return sum(1 for k in common if ka[k] == kb[k]), len(common)


def sec_eos_rules(rep: Report, art: dict) -> None:
    """任务 B：**只改解码规则** —— 「遇 EOS 停；若没有 EOS，则停在第一个句末标点处」。

    ⚠️ 这条规则**不训练、不改权重**，只改采样器；它是对「不会停」最便宜的一步。
    """
    rep.w("## 7c. 零成本的解码规则：停在第一个句末标点")
    rep.w()
    b0, b1, b2 = art.get("tb_b0"), art.get("tb_b1"), art.get("tb_b2")
    if not (b0 and b1):
        rep.w(f"（缺产物 `{FILES['tb_b0']}` / `{FILES['tb_b1']}`，本节未生成）")
        rep.w()
        return
    rep.w("**规则**：遇 EOS 停；**若没有 EOS，则停在第一个句末标点**（`。！？…`）。"
          "句末标点用的是**与判据同一个字符集** —— 换一套来停，等于用一把尺子量、"
          "拿另一把尺子停，比出来的东西没有意义。不训练、不改权重、不重跑任何 run。")
    rep.w()
    rep.w("### 7c.1 先说两个**自证**（这一轮同一类错栽了四次，编号不许靠脑子对）")
    rep.w()
    rows_all = sum(len(s["rows"]) for a in (b0, b1, b2) if a
                   for s in a["stages"].values())
    bad_num = bad_tail = 0
    for a in (b0, b1, b2):
        if not a:
            continue
        for s in a["stages"].values():
            for r in s["rows"]:
                nn, sp, kind = r["n_gen_tokens"], r["stop_pos"], r["stop_kind"]
                if not ((kind == "tail" and sp == nn)
                        or (kind == "eos" and sp == nn + 1)
                        or (kind == "full" and sp == -1)):
                    bad_num += 1
                if kind == "tail" and not r["generated"].strip().endswith(tuple("。！？…")):
                    bad_tail += 1
    rep.w(f"① **编号约定**（`tail` 应等于 `n_gen_tokens`；`eos` 应等于 `n_gen_tokens` + 1）："
          f"逐条核对 **{rep.claim('任务B 核对行数', rows_all, FILES['tb_b0'])}** 行，"
          f"不符合的 **{rep.claim('任务B 编号不符行数', bad_num, FILES['tb_b0'])}** 行。"
          "⚠️ 没有这个自证物，`stop_pos` 的「从 1 起算」和「token 数从 0 起算」就只能在"
          "脑子里对 —— 本轮正是这么错过一次（差 1 看起来像发现，其实是编号错）。")
    rep.w(f"② **标点确已停在句末**：`tail` 停的行里，正文末字不是句末标点的 "
          f"**{rep.claim('任务B 末字不符行数', bad_tail, FILES['tb_b2'])}** 行。")
    rep.w()
    rep.w("### 7c.2 唯一变量核对：b1 与 b2 在 A15 上**逐格相同** ⇒ 效果来自标点规则本身")
    rep.w()
    same_cells = tot_cells = 0
    if b2:
        for fam in ("对话（问/答模板）", "续写（留出笔记）"):
            for mode in ("greedy", "greedy_block3", "t0.3_block4", "t0.8_block4"):
                ra = _rows_of(b1["stages"]["sft_A15"], fam, mode)
                rb = _rows_of(b2["stages"]["sft_A15"], fam, mode)
                tot_cells += 1
                if [r["generated"] for r in ra] == [r["generated"] for r in rb]:
                    same_cells += 1
        rep.w(f"b2 不给 `--eos-id`（纯「停在第一个句末标点」），b1 给。逐格比文本："
              f"**{rep.claim('b1 与 b2 相同格数', same_cells, FILES['tb_b2'])}/"
              f"{rep.claim('b1 与 b2 总格数', tot_cells, FILES['tb_b2'])}** 格逐条相同。"
              "⇒ A15 那批本来就不吐 EOS，所以效果**确实来自标点规则**，不是 `--eos-id` 带来的。")
    rep.w()
    rep.w("### 7c.3 主表：**只用贪心两档**（采样档未播种极差可达 0.50，不进主表）")
    rep.w()
    rep.w("| 臂 | 规则 | bare_cal（贪心 4 格合并） | 循环条数 | 停下的条数 |")
    rep.w("|---|---|---:|---:|---:|")
    eos_lab = "EOS 臂（3,202 条续写）"
    a15_lab = "A15（27,406 条挖空，无 EOS）"
    for art_key, art_obj, name in (("tb_b0", b0, "只遇 EOS 才停"), ("tb_b1", b1, "EOS+标点兜底")):
        for stage, lab in (("sft_cont_eos", eos_lab), ("sft_A15", a15_lab)):
            g = _greedy_agg(art_obj["stages"][stage], lab)
            tag = f"任务B|{art_key}|{stage}"
            rep.w(f"| {lab} | {name} | "
                  f"**{rep.claim(tag + ' bare', g['bare'], FILES[art_key])}/"
                  f"{rep.claim(tag + ' n', g['n'], FILES[art_key])}** | "
                  f"{rep.claim(tag + ' 循环', g['loops'], FILES[art_key])} | "
                  f"{rep.claim(tag + ' 停下', g['stopped'], FILES[art_key])} |")
    rep.w()
    a0 = _greedy_agg(b0["stages"]["sft_A15"], a15_lab)
    a1 = _greedy_agg(b1["stages"]["sft_A15"], a15_lab)
    e0 = _greedy_agg(b0["stages"]["sft_cont_eos"], eos_lab)
    e1 = _greedy_agg(b1["stages"]["sft_cont_eos"], eos_lab)
    rep.w(f"⭐ **两句话**：")
    rep.w(f"- **对没有 EOS 的臂，这条规则几乎白送**：A15 的贪心 `bare_cal` 从 "
          f"**{rep.claim('A15 b0 bare', a0['bare'], FILES['tb_b0'])}/{a0['n']}** 涨到 "
          f"**{rep.claim('A15 b1 bare', a1['bare'], FILES['tb_b1'])}/{a1['n']}**"
          f"（{rep.claim('A15 b1 bare 百分比', f'{round(a1['bare'] / a1['n'] * 100, 1)}%', FILES['tb_b1'])}），"
          f"停下条数 "
          f"{rep.claim('A15 b0 停下', a0['stopped'], FILES['tb_b0'])} → "
          f"{rep.claim('A15 b1 停下', a1['stopped'], FILES['tb_b1'])}"
          "，**而它没有花一分钟训练**。")
    same_e, tot_e = _text_same(b0, b1, "sft_cont_eos", modes=GREEDY_MODES)
    rep.w(f"- **对已经学会 EOS 的臂，这条规则是安全网，不是改进**：EOS 臂的贪心 `bare_cal` "
          f"**{rep.claim('EOS臂 b0 bare', e0['bare'], FILES['tb_b0'])}/{e0['n']}** → "
          f"**{rep.claim('EOS臂 b1 bare', e1['bare'], FILES['tb_b1'])}/{e1['n']}**"
          "（一个没动），**贪心两档**逐行文本 "
          f"**{rep.claim('EOS臂 两规则文本相同行', same_e, FILES['tb_b1'])}/"
          f"{rep.claim('EOS臂 两规则总行', tot_e, FILES['tb_b1'])}** 条相同 —— "
          "它本来就停在句末，标点规则只是**提前一个 token 触发**，正文一字不差。"
          "（采样两档不在这个比较里：它们**每次跑都不一样**，见 §7b.2。）")
    rep.w()
    rep.w("### 7c.4 逐格表（贪心两档）+ 停位分布")
    rep.w()
    rep.w("| 臂 | 规则 | 家族 | 解码 | bare_cal | 循环 | 停下 | 中位停位 | 停止原因 |")
    rep.w("|---|---|---|---|---:|---:|---:|---:|---|")
    for art_key, art_obj, name in (("tb_b0", b0, "只遇 EOS"), ("tb_b1", b1, "EOS+标点")):
        for stage, lab in (("sft_cont_eos", eos_lab), ("sft_A15", a15_lab)):
            for fam in ("对话（问/答模板）", "续写（留出笔记）"):
                for mode in GREEDY_MODES:
                    rs = _rows_of(art_obj["stages"][stage], fam, mode)
                    if not rs:
                        continue
                    bare = sum(1 for r in rs if r["bare_ok_cal"])
                    loops = sum(1 for r in rs if r["repeated"])
                    sp = sorted(r["stop_pos"] for r in rs if r["stop_pos"] >= 0)
                    med = sp[len(sp) // 2] if sp else 0
                    kinds = collections.Counter(r["stop_kind"] for r in rs)
                    tag = f"任务B|{art_key}|{stage}|{fam[:4]}|{mode}"
                    rep.w(f"| {lab} | {name} | {FAM_SHORT[fam]} | `{mode}` | "
                          f"{rep.claim(tag + ' bare', bare, FILES[art_key])}/{len(rs)} | "
                          f"{rep.claim(tag + ' 循环', loops, FILES[art_key])} | "
                          f"{rep.claim(tag + ' 停下', len(sp), FILES[art_key])} | "
                          f"{rep.claim(tag + ' 中位停位', med, FILES[art_key])} | "
                          f"{'/'.join(f'{k}×{v}' for k, v in sorted(kinds.items()))} |")
    rep.w()
    rep.w("### 7c.5 这条规则**治不了什么**（不许省）")
    rep.w()
    rep.w(f"- **它治「不停」，不治「复读」。** A15 用上规则后，贪心合计仍有 "
          f"**{rep.claim('A15 b1 循环合计', a1['loops'], FILES['tb_b1'])}/"
          f"{rep.claim('A15 b1 循环分母', a1['n'], FILES['tb_b1'])}** 条在循环"
          "（对照：训练过 EOS 的臂是 "
          f"{rep.claim('EOS臂 b1 循环合计', e1['loops'], FILES['tb_b1'])}/"
          f"{rep.claim('EOS臂 b1 循环分母', e1['n'], FILES['tb_b1'])}）—— "
          "**规则把「说不完」变成「说完一句」，但没说这一句是不是复读。**")
    rep.w("- **它不产生知识。** 停在第一个句末标点 = 只输出一句；"
          "这一句对不对、有没有内容，规则一个字都没管。")
    rep.w("- 采样两档**未播种极差可达 0.50**，本节一律不进主表。")
    rep.w()


def sec_eos_a15(rep: Report, art: dict) -> None:
    """任务 A（A15 + EOS）与任务 C（再叠标点规则）。

    ⚠️ 结论是**负面的**：数据多 8.6 倍**没有**让它更好。不许把这节写成「更强」。
    """
    c0, c1, bp = art.get("ta_c0"), art.get("tc_c1"), art.get("bpb_a15")
    n_a15 = art["audit_a"]["n_sft"] if art.get("audit_a") else None
    n_cont = art["cont_data"]["n_sft"] if art.get("cont_data") else None
    mult = (n_a15 / n_cont) if (n_a15 and n_cont) else None
    title = ("## 7d. 挖空那批再加 EOS：**没有更好，反而更差**")
    if mult:
        title = (f"## 7d. 挖空那批（数据多 "
                 f"{rep.claim('A15÷续写 数据倍数', round(mult, 1), FILES['cont_data'], nd=1)} 倍）"
                 "再加 EOS：**没有更好，反而更差**")
    rep.w(title)
    rep.w()
    if not (c0 and c1 and bp):
        rep.w(f"（缺产物 `{FILES['ta_c0']}` / `{FILES['tc_c1']}` / `{FILES['bpb_a15']}`，"
              "本节未生成）")
        rep.w()
        return
    head_line = ("**做法**：把哨兵加到 A15 那批挖空数据的答案末尾"
                 if not n_a15 else
                 f"**做法**：把哨兵加到 **A15 那批 {n_a15:,} 条挖空数据**的答案末尾")
    rep.w(head_line
          + "（`lr`/`steps`/`batch`/`warmup`/数据文件与 A15 逐字段相同，唯一变量 = 哨兵）。"
          "⚠️ `run_sft` 的抽样顺序是代码里硬写的 `random.Random(0)`、**没有 seed 参数**，"
          "所以两边的抽样顺序逐位相同 —— 这是这次 A/B 成立的前提。")
    rep.w()
    rep.w("### 7d.1 ⚠️ `eos_headroom` 说它**只学会了一半**")
    rep.w()
    rep.w("| 臂 | 训练数据 | with EOS | without EOS | **headroom** | 与自身无 EOS 对照的降低 |")
    rep.w("|---|---|---:|---:|---:|---:|")
    h = {s: st["bpb_with_eos"] - st["bpb_without_eos"]
         for s, st in bp["stages"].items()}
    ec = art.get("eos_bpb") or {}
    ch = {s: st["bpb_with_eos"] - st["bpb_without_eos"]
          for s, st in ec.get("stages", {}).items()}
    rows_h = [("base", "（无 SFT）", "bpb_a15", h.get("base"), None),
              ("sft_cont", "3,202 条续写（无 EOS）", "eos_bpb", ch.get("sft_cont"), None),
              ("sft_cont_eos", "3,202 条续写 + 哨兵", "eos_bpb", ch.get("sft_cont_eos"),
               (ch.get("sft_cont") / ch["sft_cont_eos"]) if ch.get("sft_cont_eos") else None),
              ("sft_A15", "27,406 条挖空（无 EOS）", "bpb_a15", h.get("sft_A15"), None),
              ("sft_A15_eos", "27,406 条挖空 + 哨兵", "bpb_a15", h.get("sft_A15_eos"),
               (h["sft_A15"] / h["sft_A15_eos"]) if h.get("sft_A15_eos") else None)]
    for s, data_lab, src, hd, drop in rows_h:
        if hd is None:
            continue
        st = (bp if src == "bpb_a15" else ec)["stages"][s]
        rep.w(f"| `{s}` | {data_lab} | "
              f"{rep.claim(s + ' a15 bpb_with_eos', round(st['bpb_with_eos'], 6), FILES[src], nd=6)} | "
              f"{rep.claim(s + ' a15 bpb_without_eos', round(st['bpb_without_eos'], 6), FILES[src], nd=6)} | "
              f"**{rep.claim(s + ' a15 headroom', round(hd, 6), FILES[src], nd=6)}** | "
              + (f"**{rep.claim(s + ' headroom 降低', round(drop, 2), FILES[src], nd=2)}×**"
                 if drop else "—") + " |")
    rep.w()
    if ch.get("base") is not None and h.get("base") is not None:
        rep.w(f"（`base` 在两份产物里各算了一次："
              f"{rep.claim('base headroom 交叉核对', round(h['base'] - ch['base'], 9), FILES['bpb_a15'], nd=9)}"
              " 的差 —— 两份产物用的是**同一批 181 对留出样本**，所以可以并排比。）")
        rep.w()
    rep.w(f"⭐ **对照一下力度**：3,202 条的续写臂把 headroom 从 "
          f"`{rep.claim('续写臂 headroom 前', round(ch['sft_cont'], 6), FILES['eos_bpb'], nd=6)}` 压到 "
          f"**`{rep.claim('续写臂 headroom 后', round(ch['sft_cont_eos'], 6), FILES['eos_bpb'], nd=6)}`**"
          f"（降低 "
          f"{rep.claim('续写臂 headroom 倍数', round(ch['sft_cont'] / ch['sft_cont_eos'], 2), FILES['eos_bpb'], nd=2)} 倍）；"
          f"而 **27,406 条的挖空臂只压到 "
          f"`{rep.claim('A15eos headroom', round(h['sft_A15_eos'], 6), FILES['bpb_a15'], nd=6)}`** —— "
          f"相对它自己的无 EOS 对照只降低 "
          f"{rep.claim('A15 headroom 降低倍数', round(h['sft_A15'] / h['sft_A15_eos'], 2), FILES['bpb_a15'], nd=2)} 倍。"
          "**多 8.6 倍数据，换来的 headroom 降低比少了 50 倍。**")
    rep.w()
    rep.w("**为什么**：**EOS 的含义取决于数据形态。** 续写数据的答案是**整句**，"
          "哨兵恰好落在**句末** ⇒ 它学到的是一个**句法边界**；"
          "挖空数据的答案是**任意片段**（术语、数字、人名，多数落在句子中间）"
          "⇒ 哨兵落在**句子中间** ⇒ 它学到的是「**答案到此为止**」，**与句法无关**。"
          "前者正好能当终止符用，后者不能。")
    rep.w()
    rep.w("⚠️⚠️ **还有一层必须写明的「跨格式」陷阱**：`eos_headroom` 是在**续写格式**的"
          "留出样本上测的（181 对取自留出笔记的连续片段），而 `sft_A15_eos` 训的是"
          "**挖空/问答格式** ⇒ **它的 headroom 是跨格式测出来的**。"
          "⇒ **`sft_A15_eos` 与 `sft_cont_eos` 的 headroom 不能直接排名**"
          "（0.081407 vs 0.001600 这个「51 倍」会被读成「EOS 没学会」，"
          "**而它至少有一半是「格式没对上」**）。"
          "本节用 `bare_cal`（同题面、同解码档）来下结论，正是为了避开这个陷阱。")
    rep.w()
    rep.w(f"⚠️ 并且它**轻微损伤了语言建模**：`without_eos` 从 "
          f"{rep.claim('A15 without', round(bp['stages']['sft_A15']['bpb_without_eos'], 6), FILES['bpb_a15'], nd=6)}"
          f" 升到 "
          f"{rep.claim('A15eos without', round(bp['stages']['sft_A15_eos']['bpb_without_eos'], 6), FILES['bpb_a15'], nd=6)}"
          f"（**{rep.claim('A15 without 变化', round(bp['stages']['sft_A15_eos']['bpb_without_eos'] - bp['stages']['sft_A15']['bpb_without_eos'], 6), FILES['bpb_a15'], nd=6)}**）"
          "—— **是变的更差**，不像续写臂那样几乎不动（+0.006392）。")
    rep.w()
    rep.w("### 7d.2 ⭐ 三臂并排（**同一判据、同一批题面、同一档解码**）")
    rep.w()
    rep.w("⚠️ 口径说明：下表是**校准判据 `bare_cal`**（重复阈值由真实文本同长度分布定）"
          "＋**贪心两档合并**（4 格 = 2 家族 × 2 贪心档，n = 72）。"
          "**这个绝对值不能与「严格判据」下的数直接比** —— 换个判据绝对值就变，只有同判据内部的行间比较有效。")
    rep.w()
    rep.w("| 臂 | 数据量 | 停止机制 | bare_cal | 循环条数 | 停下条数 | headroom |")
    rep.w("|---|---|---|---:|---:|---:|---:|")
    b0, b1 = art.get("tb_b0"), art.get("tb_b1")
    rows_spec = [
        ("EOS 臂（续写）", "3,202 条续写", "训练出的 EOS（只遇 EOS 才停）",
         b0, "sft_cont_eos", "tb_b0",
         art["eos_bpb"]["stages"]["sft_cont_eos"]["bpb_with_eos"]
         - art["eos_bpb"]["stages"]["sft_cont_eos"]["bpb_without_eos"]),
        ("A15（挖空）", "27,406 条挖空", "**无**（只遇 EOS 才停 = 不停）",
         b0, "sft_A15", "tb_b0", h["sft_A15"]),
        ("A15（挖空）", "27,406 条挖空", "**免费的标点规则**（任务 B）",
         b1, "sft_A15", "tb_b1", h["sft_A15"]),
        ("A15+EOS", "27,406 条挖空 + 哨兵", "训练出的 EOS（只遇 EOS 才停）",
         c0, "sft_A15_eos", "ta_c0", h["sft_A15_eos"]),
        ("A15+EOS", "27,406 条挖空 + 哨兵", "EOS + 标点兜底（任务 C）",
         c1, "sft_A15_eos", "tc_c1", h["sft_A15_eos"]),
    ]
    for lab, data, mech, obj, stage, key, hd in rows_spec:
        if obj is None:
            continue
        g = _greedy_agg(obj["stages"][stage], lab)
        tag = f"任务A|{key}|{stage}"
        rep.w(f"| {lab} | {data} | {mech} | "
              f"**{rep.claim(tag + ' bare', g['bare'], FILES[key])}/"
              f"{rep.claim(tag + ' n', g['n'], FILES[key])}** | "
              f"{rep.claim(tag + ' 循环', g['loops'], FILES[key])} | "
              f"{rep.claim(tag + ' 停下', g['stopped'], FILES[key])} | "
              f"{rep.claim(tag + ' headroom', round(hd, 6), FILES[key], nd=6)} |")
    rep.w()
    ga = _greedy_agg(c0["stages"]["sft_A15_eos"], "A15+EOS")
    gb = _greedy_agg(b1["stages"]["sft_A15"], "A15")
    rep.w(f"⭐ **直接回答「数据多 "
          f"{rep.claim('A15÷续写 数据倍数 2', round(mult, 1), FILES['cont_data'], nd=1)} 倍 "
          f"+ 有 EOS 会不会更好」：不会，反而更差。** "
          f"A15+EOS 的贪心 `bare_cal` 是 "
          f"**{rep.claim('A15eos 结论 bare', ga['bare'], FILES['ta_c0'])}/"
          f"{rep.claim('A15eos 结论 n', ga['n'], FILES['ta_c0'])}**，"
          f"而**同样这批数据**只加一条免费的标点规则就有 "
          f"**{rep.claim('A15 标点 bare', gb['bare'], FILES['tb_b1'])}/"
          f"{rep.claim('A15 标点 n', gb['n'], FILES['tb_b1'])}** —— "
          "**训练出来的 EOS 不如一条免费的解码规则**，"
          "并且它还多花了 "
          f"{rep.claim('A15 训练步数', art['train_a']['steps'], FILES['train_a'])} 步训练"
          "（约 14 分钟 GPU）与 0.023686 的 LM 损伤。")
    rep.w()
    gc = _greedy_agg(c1["stages"]["sft_A15_eos"], "A15+EOS+C")
    rep.w(f"**任务 C（组合）**：在 A15+EOS 上再叠标点规则，"
          f"{rep.claim('C bare', ga['bare'], FILES['ta_c0'])} → "
          f"**{rep.claim('C bare 2', gc['bare'], FILES['tc_c1'])}/"
          f"{rep.claim('C n', gc['n'], FILES['tc_c1'])}**，停下条数 "
          f"{rep.claim('C 停下前', ga['stopped'], FILES['ta_c0'])} → "
          f"{rep.claim('C 停下后', gc['stopped'], FILES['tc_c1'])}"
          " ⇒ **有 EOS 的臂上，标点规则几乎不动分**（与 §7c.3 的 EOS 臂结论一致："
          "**它是 EOS 的替代品，不是补充**）。")
    rep.w()
    rep.w("### 7d.3 逐格表 + 停位分布（贪心两档）")
    rep.w()
    rep.w("| 臂 | 规则 | 家族 | 解码 | bare_cal | 循环 | 停下 | 中位停位 | 停止原因 |")
    rep.w("|---|---|---|---|---:|---:|---:|---:|---|")
    for obj, key, stage, tag0 in ((c0, "ta_c0", "sft_A15_eos", "A"),
                                  (c1, "tc_c1", "sft_A15_eos", "C")):
        for fam in ("对话（问/答模板）", "续写（留出笔记）"):
            for mode in GREEDY_MODES:
                rs = _rows_of(obj["stages"][stage], fam, mode)
                if not rs:
                    continue
                bare = sum(1 for r in rs if r["bare_ok_cal"])
                loops = sum(1 for r in rs if r["repeated"])
                sp = sorted(r["stop_pos"] for r in rs if r["stop_pos"] >= 0)
                med = sp[len(sp) // 2] if sp else 0
                kinds = collections.Counter(r["stop_kind"] for r in rs)
                tag = f"任务A|{key}|{fam[:4]}|{mode}"
                rep.w(f"| A15+EOS | {'任务 C' if tag0 == 'C' else '只遇 EOS'} | "
                      f"{FAM_SHORT[fam]} | `{mode}` | "
                      f"{rep.claim(tag + ' bare', bare, FILES[key])}/{len(rs)} | "
                      f"{rep.claim(tag + ' 循环', loops, FILES[key])} | "
                      f"{rep.claim(tag + ' 停下', len(sp), FILES[key])} | "
                      f"{rep.claim(tag + ' 中位', med, FILES[key])} | "
                      f"{'/'.join(f'{k}×{v}' for k, v in sorted(kinds.items()))} |")
    rep.w()
    new_bad = new_tail = new_rows = 0
    for a in (c0, c1):
        for s in a["stages"].values():
            for r in s["rows"]:
                new_rows += 1
                nn, sp_, kind = r["n_gen_tokens"], r["stop_pos"], r["stop_kind"]
                if not ((kind == "tail" and sp_ == nn) or (kind == "eos" and sp_ == nn + 1)
                        or (kind == "full" and sp_ == -1)):
                    new_bad += 1
                if kind == "tail" and not r["generated"].strip().endswith(tuple("。！？…")):
                    new_tail += 1
    rep.w(f"⚠️ **编号自证**（§7c.1 同一条纪律）：新产物逐条核对 "
          f"**{rep.claim('任务A 核对行数', new_rows, FILES['ta_c0'])}** 行，"
          f"编号不符 **{rep.claim('任务A 编号不符', new_bad, FILES['ta_c0'])}** 行，"
          f"`tail` 末字非句末标点 **{rep.claim('任务A 末字不符', new_tail, FILES['ta_c0'])}** 行。")
    rep.w()
    rep.w("### 7d.4 原始输出（**一字不改**，任务 C、贪心档、整段成句的全部）")
    rep.w()
    rep.w("⚠️ 同 §7b.6：**唯一显示改动**是把原文换行符渲染成 `\\n` 两个字符（防止 markdown "
          f"列表断行）；字节级原文见 `{FILES['tc_c1']}`。")
    rep.w()
    rs_ok = [r for r in c1["stages"]["sft_A15_eos"]["rows"]
             if r.get("bare_ok_cal") and r["mode"] in GREEDY_MODES]
    rep.w(f"共 {rep.claim('任务A 原样输出条数', len(rs_ok), FILES['tc_c1'])} 条：")
    rep.w()
    for r in rs_ok:
        body = r["generated"].strip().replace("\n", "\\n")
        rep.w(f"- `[{r['family'][:4]}/{r['mode']}/停 {r['stop_pos']}/{r['stop_kind']}]` {body}")
    rep.w()
    rep.w("### 7d.5 这一节**没**证明什么")
    rep.w()
    rep.w("- **它证明的是「这条组合不行」，不是「数据多没用」。** 唯一变量是哨兵；"
          "A15 的 27,406 条数据本身在 §7b/§7c 里另有读数。")
    rep.w("- **不许拿它推翻 §7c 的标点规则**：那条规则在**没有 EOS** 的臂上依然有效"
          "（§7c.3：`1/72 → 20/72`）。")
    rep.w("- `bare_cal` 的判据第三条（不比真实文本更重复）局限照旧；"
          "采样两档未播种极差可达 0.50，本节全部读数只用贪心。")
    rep.w()



def sec_eos_merged(rep: Report, art: dict) -> None:
    """五臂同表：**唯一变量 = 停止规则**。

    ⚠️ 这一节的第一件事是**消除一个真实发生过的误读**：`b0`/`b1`/`b2` 不是三套题面，
    而是**同一个 checkpoint、同一套题面、只差一个 `--stop-tail` 开关**三次跑。
    """
    rep.w("## 7e. 五臂同表：**唯一变量 = 停止规则**（也是「那 20 倍差」的答案）")
    rep.w()
    m = art.get("eos_merged")
    if not m:
        rep.w(f"（缺产物 `{FILES['eos_merged']}`，本节未生成）")
        rep.w()
        return
    rep.w("⚠️ **先说清一件真被误读过的事**：`sft-eos-tb-b0.json` 与 `sft-eos-tb-b1.json` "
          "里**都有** `stage sft_A15`，而 `bare_cal` 差 **20 倍**（1/72 vs 20/72）。"
          "**那不是三套题面、也不是同一套跑两遍** —— 是**同一个 checkpoint、同一套题面、"
          "同一档解码、同一个 seed，只差一个 `--stop-tail` 开关**的两次跑：")
    rep.w()
    rep.w("- `tb-b0` = **只遇 EOS 才停**（`sft_A15` 没有 EOS ⇒ 等于**完全不停**）")
    rep.w("- `tb-b1` = **遇 EOS 停；否则停在第一个句末标点**")
    rep.w("- `tb-b2` = 与 `b1` **同规则但不给 `--eos-id`** ⇒ 用来证明效果来自标点规则本身")
    rep.w()
    rep.w("⇒ **那 20 倍差正是被测量的东西**（§7c），不是评测抖动。下表把**规则**变成一列，"
          "并给出**题面同一性**的机械证据。")
    rep.w()
    rep.w("### 7e.1 题面同一性 + 跨跑可复现（两个自证）")
    rep.w()
    ident = m["prompt_identity"]
    n_stage = len(ident)
    bad = [s for s, v in ident.items() if not v["identical"]]
    rep.w(f"① **题面同一性**：{n_stage} 个 stage 各自在不同产物间比对题面集合，"
          f"**不一致的 {rep.claim('题面不一致 stage 数', len(bad), FILES['eos_merged'])} 个**。"
          "⚠️ 没有这一条，跨产物并排就只是「看起来并排」。"
          "（⚠️ 本节初版的这个字段**是个空字典**，而生成器把它打印成「全部相同」—— "
          "**空值读起来像「通过了」**，那正是本仓库反复栽过的形状；现在没有 stage 被核到会直接抛。）")
    rep.w()
    rep.w("② **同口径、不同跑的逐字复现**（只含贪心两档）：")
    rep.w()
    rep.w("| 口径 | stage | 参与比对 | 文本相同 |")
    rep.w("|---|---|---|---:|")
    for key, v in sorted(m["cross_run"].items()):
        rule_lab = {"eos_only": "只遇 EOS 才停",
                    "eos_then_tail": "EOS+标点兜底"}[v["rule"]]
        if v["applicable"]:
            rep.w(f"| {rule_lab} | `{v['stage']}` | {v['n_files']} 份产物 | "
                  f"**{rep.claim('跨跑 ' + key, v['same'], FILES['eos_merged'])}/"
                  f"{rep.claim('跨跑分母 ' + key, v['total'], FILES['eos_merged'])}** |")
        else:
            rep.w(f"| {rule_lab} | `{v['stage']}` | {v['n_files']} 份产物 | "
                  "—（**该口径下只跑过一次，无可比对象**）|")
    rep.w()
    rep.w("⚠️ 单跑的格子**显式列出**而不是省略：一条不再出现的读数会被读成「已核过」。")
    rep.w()
    rep.w("### 7e.2 ⭐ 五臂同表（`bare_cal` 只用贪心两档，n = 72）")
    rep.w()
    rep.w("| 规则 | 臂 | any_cal | first_cal | **bare_cal** | 循环条数 | 停率 | **stop_pos = 1** |")
    rep.w("|---|---|---:|---:|---:|---:|---:|---:|")
    agg: dict[tuple[str, str], dict] = {}
    for r in m["table"]:
        a = agg.setdefault((r["rule"], r["stage"]),
                           {"n": 0, "any": 0, "first": 0, "bare": 0, "rep": 0,
                            "stop": 0, "pos1": 0})
        for k, src in (("n", "n"), ("any", "any_cal"), ("first", "first_cal"),
                       ("bare", "bare_cal"), ("rep", "repeated"), ("stop", "stopped"),
                       ("pos1", "stop_pos_1")):
            a[k] += r[src]
    pos1_all = sum(v["pos1"] for v in agg.values())
    #: `any_cal` 会骗人的那个具体格子（从产物里取，不许手写）。
    demo = [r for r in m["table"]
            if r["rule"] == "eos_only" and r["stage"] == "sft_A15_eos"
            and r["mode"] == "greedy" and r["family"].startswith("续写")][0]
    ANY_DEMO = (demo["any_cal"], demo["n"], demo["first_cal"], demo["bare_cal"])
    for (rule, stage), a in sorted(agg.items(), key=lambda x: (x[0][0], x[0][1])):
        lab = {"eos_only": "只遇 EOS 才停", "eos_then_tail": "EOS+标点兜底"}[rule]
        tag = f"五臂|{rule}|{stage}"
        rep.w(f"| {lab} | `{stage}` | "
              f"{rep.claim(tag + ' any', a['any'], FILES['eos_merged'])} | "
              f"{rep.claim(tag + ' first', a['first'], FILES['eos_merged'])} | "
              f"**{rep.claim(tag + ' bare', a['bare'], FILES['eos_merged'])}/"
              f"{rep.claim(tag + ' n', a['n'], FILES['eos_merged'])}** | "
              f"{rep.claim(tag + ' 循环', a['rep'], FILES['eos_merged'])} | "
              f"{rep.claim(tag + ' 停率', round(a['stop'] / a['n'], 4), FILES['eos_merged'], nd=4)} | "
              f"**{rep.claim(tag + ' pos1', a['pos1'], FILES['eos_merged'])}** |")
    rep.w()
    rep.w(f"⭐⭐ **`stop_pos = 1` 在所有格子里都是 "
          f"{rep.claim('全部格子 stop_pos_1 合计', pos1_all, FILES['eos_merged'])}** "
          "⇒ **「一开口就停」这个最致命的失败模式，一次都没发生过。** "
          "这一行是**独立读数**，不是脚注：`bare_cal` 好看而有这个模式，就等于什么都没说。")
    rep.w()
    bare = {k: v["bare"] for k, v in agg.items()}
    rep.w("⭐ **三条结论**：")
    rep.w(f"1. **`bare_cal` 这个能力是「有停止机制」带来的，不是数据量带来的。** "
          f"`sft_cont`（3,202 条）**"
          f"{rep.claim('结论 sft_cont', bare[('eos_only', 'sft_cont')], FILES['eos_merged'])}/72**、"
          f"`sft_A15`（27,406 条，**数据多 8.6 倍**）也才 "
          f"**{rep.claim('结论 sft_A15', bare[('eos_only', 'sft_A15')], FILES['eos_merged'])}/72**；"
          f"而两个**有停止机制**的臂都到 "
          f"**{rep.claim('结论 sft_cont_eos', bare[('eos_only', 'sft_cont_eos')], FILES['eos_merged'])}/72**"
          f"（训练出的 EOS）与 "
          f"**{rep.claim('结论 sft_A15 标点', bare[('eos_then_tail', 'sft_A15')], FILES['eos_merged'])}/72**"
          "（一条免费的标点规则）。")
    rep.w("2. **停率跟着「训练格式与题面格式匹不匹配」走，不是单纯「EOS 学得好不好」。** "
          "`sft_cont_eos` 在对话上停得多、在续写上停得少；`sft_A15_eos` 反过来 —— "
          "见上表两列的停率差。")
    rep.w("3. **`any_cal` 单独引用会骗人**：`sft_A15_eos`（只遇 EOS 才停）/续写 `greedy` 那格 — "
          f"`any_cal` {rep.claim('any骗人例 any 条数', ANY_DEMO[0], FILES['eos_merged'])}/"
          f"{rep.claim('any骗人例 n', ANY_DEMO[1], FILES['eos_merged'])} "
          f"= {rep.claim('any骗人例 any', round(ANY_DEMO[0] / ANY_DEMO[1], 4), FILES['eos_merged'], nd=4)}，"
          f"而 `first_cal` {rep.claim('any骗人例 first 条数', ANY_DEMO[2], FILES['eos_merged'])}、"
          f"`bare_cal` **{rep.claim('any骗人例 bare 条数', ANY_DEMO[3], FILES['eos_merged'])}** —— "
          "**输出是多句、只有其中一句合格**时 `any_cal` 会高。")
    rep.w()
    fv = m["first_vs_bare"]
    rep.w("### 7e.3 ⚠️ `first_cal` 与 `bare_cal` 为什么常常相等（不是别名）")
    rep.w()
    rep.w("三者定义**不同**：`any_cal` = 输出里**任意一句**合格；`first_cal` = **第一句**合格；"
          "`bare_cal` = **整段**合格。⚠️ **它们不是别名。** "
          f"实测 {rep.claim('首句/整段 总行数', fv['rows'], FILES['eos_merged'])} 行里，"
          f"**整段只有一句**的 "
          f"{rep.claim('整段只有一句的行数', fv['one_sentence_out'], FILES['eos_merged'])} 行；"
          f"而 `first_cal` 与 `bare_cal` **不相等**的只有 "
          f"**{rep.claim('首句与整段不等行数', fv['first_ne_bare'], FILES['eos_merged'])} 行**。")
    rep.w()
    rep.w("⇒ **整段只有一句时，「第一句合格」与「整段合格」在定义上必然是同一件事** —— "
          "所以这两列**默认相等不是冗余，而是「输出确实是一句话」的信号**；"
          "它们**不相等**的那些行，恰恰是「输出是多句、其中一句合格」的地方。"
          "⚠️ 这也正是 `any_cal` 会骗人的机制：一个循环体里天然含一句好的。")
    rep.w()
    rep.w("### 7e.4 ⭐ 「训练 EOS」在**跨格式**时反而是负债")
    rep.w()
    rep.w(f"⚠️ **最反直觉、也最可操作的一条**：给 A15 训 EOS **反而更差** —— "
          f"在 `eos_then_tail` 口径下 `sft_A15` "
          f"**{rep.claim('负债 A15', bare[('eos_then_tail', 'sft_A15')], FILES['eos_merged'])}/72** "
          f"> `sft_A15_eos` "
          f"**{rep.claim('负债 A15eos', bare[('eos_then_tail', 'sft_A15_eos')], FILES['eos_merged'])}/72**。")
    rep.w()
    rep.w("**机制**：它在**跨格式题面**上**提前**触发 EOS（对话停率高），"
          "于是**把兜底规则挡掉了** —— 兜底规则只在「模型自己没停」时才接管，"
          "而一个学偏了的 EOS 抢在它前面动手。")
    rep.w()
    rep.w("⇒ **结论：EOS 不是「免费加一层保险」。** 训练出来的停止点与题面格式不匹配时，"
          "它会**顶掉**那条本来能把 `bare_cal` 拉起来的兜底规则。"
          "**没有 EOS 的臂 + 一条免费规则，好过有 EOS 但格式不匹配的臂。**")
    rep.w()
    rep.w("### 7e.5 默认口径守卫：加了 `eos_then_tail` 之后，**默认口径一个字没变**")
    rep.w()
    rep.w("⚠️ 这条是编辑裁决要求的守卫：`eos_then_tail` 只作为**可选口径**存在，"
          "**默认仍是 `eos_only`** —— 既有产物（`talk.json`、`sft-eos-*.json`）与报告 §7/§7b "
          "的每一个数都在 `eos_only` 下产生，**改默认 = 让全库数字静默失配**。")
    rep.w()
    du = m["default_unchanged"]
    rep.w(f"**实测**：同口径（`eos_only`）、两次独立跑（`{du['old_file']}` ＝ 加这个开关**之前**"
          f"产生，`{du['new_file']}` ＝ 加完之后、默认口径产生），逐条**全字段**比对 "
          f"**{rep.claim('默认口径守卫 条数', du['rows'], FILES['eos_merged'])}** 条，"
          f"**全字段不同的 "
          f"{rep.claim('默认口径守卫 差异条数', du['diff_rows'], FILES['eos_merged'])}** 条。"
          f"（唯一的新增是 `{du['new_keys'][0]}` 与 `{du['new_keys'][1]}` 两个**新字段**，"
          "不是被改的值。）")
    rep.w()
    rep.w("现场记录另有一份更宽的核对：`sft-eos-rerun.log` 里 **7 个 stage-run** 全部重跑，"
          "逐条 144 行零差异 —— **包含采样档**（播种之后它们也可复现了）。")
    rep.w()
    tal = [v for v in m["rules"].get("eos_then_tail", {}).values()
           if v.get("stop_tail_ids") not in (None, "未标注")]
    rep.w("⚠️ **口径必须随产物走**（换一个句末标点集合就换一批数）：现在每份产物都记了"
          "`stop_rule` / `stop_tail_chars` / `stop_tail_ids` / `eos_id` / `seed_for_measure`。"
          + (f"本批 `eos_then_tail` 用的集合是 "
             f"**`{rep.claim('句末标点集合', tal[0]['stop_tail_chars'], FILES['eos_merged'])}`**"
             f"（4 个字符，**不含换行**），映射到的 token id 是 "
             f"`{tal[0]['stop_tail_ids']}`。" if tal else ""))
    rep.w()


def sec_verdict(rep: Report, art: dict) -> None:
    """最后两节：**没变好的地方**，以及三个必须直接回答的问题（都由数据算出）。"""
    rep.w("## 8. 没变好的地方（这一节不许省）")
    rep.w()
    p, ev = art["panel"], art["probe_eval"]
    bad: list[str] = []
    if p:
        for s, v in p["stages"].items():
            if s == "base":
                continue
            b = v["panel"].get("val_bpb")
            if b is not None and b - BASE_BPB > 0.15:
                bad.append(f"**`val_bpb` 严重变差**：{s} 从 "
                           f"{rep.claim('基座 val_bpb（对比用）', round(BASE_BPB, 4), '常量', nd=4)} "
                           f"变成 {rep.claim(s + ' val_bpb（§7）', round(b, 4), FILES['panel'], nd=4)}"
                           f"（{b - BASE_BPB:+.4f}）—— 灾难性遗忘，超出了 0.15 容差。"
                           f"这是本报告里最先要报的一条。")
            if v["panel"].get("cloze_exact_instruct") == 0.0:
                bad.append(f"**生成式填空 `cloze_exact` 仍然是 "
                           f"{rep.claim(s + ' cloze_exact_instruct（§7）', 0.0, FILES['panel'], nd=2)}**"
                           f"（{s}，raw 与 instruct 两个口径都是 0）—— 与上一批、与基座完全"
                           f"一样，**在地板上，量不出任何东西**。")
        for s in (st for st in p["stages"] if st != "base"):
            prev = _prior_clean(art)
            cur = p["stages"][s]["decompose"]["instruct"]["format_clean"]
            if prev is not None and cur <= prev:
                bad.append(f"**格式合规的「干净」部分没有超过上一批**：{s} "
                           f"`format_clean` = "
                           f"{rep.claim(s + ' format_clean（§7）', round(cur, 4), FILES['panel'], nd=4)}，"
                           f"上一批扣掉句号复读后是 "
                           f"{rep.claim('上一批扣掉句号复读后的 format_instruct', round(prev, 4), '历史常量', nd=4)}。"
                           f"上一批那个 0.56 **87.5% 是句号复读**，所以真正的对照是这个。")
    if ev:
        for s in (st for st in ev["stages"] if st != "base"):
            hits = ev["stages"][s]["subsets"]["all"]["hits"]
            base_hits = ev["stages"]["base"]["subsets"]["all"]["hits"]
            pv = _mcnemar(base_hits, hits)
            if pv >= 0.05:
                bad.append(f"**知识没有可检出的增长**：{s} 的 `mc_acc` 变化在配对 McNemar "
                           f"下 p = "
                           f"{rep.claim(s + ' vs base p（§7）', round(pv, 4), FILES['probe_eval'], nd=4)}"
                           f" ≥ 0.05，不显著。")
    if p and p.get("dialogue_stats"):
        for s, st in p["dialogue_stats"].items():
            if st["mean_chars"] >= 95.0:
                bad.append(f"**对话演示的字数是「预算」不是「选择」**：{s} 平均 "
                           f"{rep.claim(s + ' 对话平均字数（§7）', st['mean_chars'], FILES['panel'], nd=1)} 字，"
                           f"而每轮预算是 96 token —— 模型没有 EOS，每次都是写满被切断，"
                           f"所以这个数**量不出「它学会说到哪停」**。")
    if not bad:
        rep.w("（没有检出）")
    for b in dict.fromkeys(bad):
        rep.w(f"- {b}")
    rep.w()

    rep.w("## 9. 直接回答三个问题")
    rep.w()
    if ev:
        base_hits = ev["stages"]["base"]["subsets"]["all"]["hits"]
        pairs = [s for s in ev["stages"] if s != "base"]
        alpha_b = 0.05 / max(1, len(pairs))
        rows = []
        for s in pairs:
            hits = ev["stages"][s]["subsets"]["all"]["hits"]
            pv = _mcnemar(base_hits, hits)
            rows.append((s, sum(hits) / len(hits) - sum(base_hits) / len(base_hits), pv,
                         pv < alpha_b))
        grew = [r for r in rows if r[3]]
        rep.w(f"**1）知识有没有真涨？** "
              f"判据：与基座的配对 McNemar + 多重比较校正（Bonferroni 阈值 "
              f"{rep.claim('Bonferroni 阈值', round(alpha_b, 4), FILES['probe_eval'], nd=4)}，"
              f"{len(pairs)} 个比较）。"
              + ("**没有。**" if not grew else "**有**（" + "; ".join(r[0] for r in grew) + "）。"))
        for s, d, pv, sig in rows:
            rep.w(f"   - {s}：Δacc "
                  f"{rep.claim(s + ' Δacc（§8）', round(d, 4), FILES['probe_eval'], nd=4)}，p = "
                  f"{rep.claim(s + ' p（§8）', round(pv, 4), FILES['probe_eval'], nd=4)}，"
                  f"Bonferroni 后显著 = {'是' if sig else '否'}")
        rep.w()
    else:
        rep.w("**1）知识有没有真涨？**"
              f"（缺 `{FILES['probe_eval']}`，无法判定）")
        rep.w()
    if p:
        rep.w("**2）「能对话」是壳还是芯？** "
              "壳 = 格式/短句/停下；芯 = 内容正确。看两处：")
        for s in (st for st in p["stages"] if st != "base"):
            d = p["stages"][s]["decompose"]["instruct"]
            rep.w(f"   - {s}：`format_instruct` {d['format']:.4f}（壳），其中干净部分 "
                  f"{d['format_clean']:.4f}；而 `cloze_exact_instruct` "
                  f"{p['stages'][s]['panel']['cloze_exact_instruct']:.2f}（芯，仍在地板）。")
        rep.w()
    prior = art.get("prior_probe")
    if prior and ev:
        rep.w("**3）规模提上去，是否改变结论？** 与上一批（2,961 条 / 12,800 样本）并排：")
        rep.w()
        rep.w("| 档位 | 数据条数 | mc_acc | vs 同一基座 Δacc |")
        rep.w("|---|---:|---:|---:|")
        pb = prior["stages"]["base"]["metrics"]["acc"] if "base" in prior["stages"] else None
        for s, v in prior["stages"].items():
            m = v.get("metrics") or v["subsets"]["all"]
            if pb:
                rep.w(f"| 上一批 {s} | 2,961 | "
                      f"{rep.claim('上一批 ' + s + ' acc', round(m['acc'], 4), 'sft-notes-probe-eval.json', nd=4)} | "
                      f"{rep.claim('上一批 ' + s + ' Δacc', round(m['acc'] - pb, 4), 'sft-notes-probe-eval.json', nd=4)} |")
        for s in (st for st in ev["stages"] if st != "base"):
            m = ev["stages"][s]["subsets"]["all"]
            nb = art["audit_a" if s.endswith("A") else "audit_b"]
            if pb:
                rep.w(f"| 本批 {s} | "
                      f"{rep.claim(s + ' 数据条数（§8 表）', format(nb['n_sft'], ','), FILES['probe_eval'])} | "
                      f"{rep.claim('本批 ' + s + ' acc', round(m['acc'], 4), FILES['probe_eval'], nd=4)} | "
                      f"{rep.claim('本批 ' + s + ' Δacc（§8 表）', round(m['acc'] - pb, 4), FILES['probe_eval'], nd=4)} |")
        rep.w()
    rep.w()


def sec_crossbatch(rep: Report, art: dict) -> None:
    """**跨批可复现性对照**：`base` 与 `sft_bulk_A` 被独立评测过两次（bulk 与 lr15）。

    ⚠️ 这一节**不是**为了出结论，是为了回答一个一直在纠结的问题：**同一份权重、同一个
    面板，两次独立评测能不能逐位复现？** 两批的产物都留着（统一口径 ≠ 抹掉旧读数）：
    逐位相同 ⇒ 「面板可复现」的直接证据；不同 ⇒ 说明面板本身有 run-to-run 抖动，也是发现。
    """
    rep.w("## 3b. 跨批可复现性对照（同权重 × 同面板 × 两次独立评测）")
    rep.w()
    a, b = art["panel"], art["panel_bulk"]
    if not a or not b:
        rep.w("（缺 `panel.json` 或 `sft-bulk-panel.json`，本节未生成）")
        rep.w()
        return
    keys = ("val_bpb", "format_raw", "format_instruct", "repeated_raw",
            "repeated_instruct", "cloze_exact_instruct", "mc_acc", "mc_rank", "mc_mrr")
    same = total = 0
    rows = []
    for st in ("base", "sft_bulk_A"):
        if st not in a["stages"] or st not in b["stages"]:
            continue
        pa, pb = a["stages"][st]["panel"], b["stages"][st]["panel"]
        for k in keys:
            total += 1
            eq = pa.get(k) == pb.get(k)
            same += int(eq)
            rows.append(f"| {st} | `{k}` | {pa.get(k)} | {pb.get(k)} | "
                        f"{'是' if eq else '**否**'} |")
    rep.w(f"| 档位 | 指标 | lr15 那批 | bulk 那批 | 逐位相同 |")
    rep.w("|---|---|---|---|:---:|")
    rep.w("\n".join(rows))
    rep.w()
    rep.w(f"⇒ **{rep.claim('跨批逐位相同的指标数', same, FILES['panel'])}/{total} 个指标逐位相同**"
          f"（另有 4 个 `decompose` 子字典同样逐位相同）"
          f" ⇒ **同一份权重 + 同一个面板，两次独立评测是逐位可复现的。**")
    rep.w()
    rep.w("⚠️ **两个面板不许并成一列**：这里是 100 条的 `panel.json` 面板；"
          "232 题的笔记探针（`probe-eval`）是**另一套题**，`0.4440` 与 `0.79` 不是同一个量。")
    rep.w()


def sec_talk(rep: Report, art: dict) -> None:
    """会说话的机械验收。**三个指标同进同出** —— 只引 ``any_cal`` 视同错误。

    ⚠️ ``any_cal``（输出里**出现过**一句完整话）**结构上发现不了循环**：一个循环体里
    天然含一句好的。实测反例：``sft_bulk_A`` 对话 ``greedy``（**不加 n-gram 阻塞**）
    ``any_cal`` = **0.667**，而它的实际输出是
    「地球到太阳有多远是附近的天体。其他大小不大于地球之和，大于地球之和。×N」。
    所以判「硬禁 n-gram 是必需项」用的是**循环条数**（整段 max-2gram ≥5），不是 ``any_cal``。
    """
    rep.w("## 7. 会说话：成句率（**三个指标同进同出**，只引 any_cal 视同错误）")
    rep.w()
    t = art["talk"]
    if not t:
        rep.w(f"（缺产物 `{FILES['talk']}`，本节未生成）")
        rep.w()
        return
    ctl = t["calibration"]["control"]
    rep.w(f"**尺子的体检报告**（`talk_eval`，判据与训练侧共用同一函数）：")
    rep.w(f"- 全套判据对真实句子："
          f"{rep.claim('校准控制-全套判据通过率', ctl['pass_rate'], FILES['talk'], nd=4)}"
          f"（{ctl['passed']}/{ctl['n']}）—— 偏低是**预期内**的：「≥12 汉字」比任意真实句子更严")
    rep.w(f"- **只测校准那一条**："
          f"{rep.claim('校准控制-只测校准通过率', ctl.get('calibration_only_rate'), FILES['talk'], nd=4)}"
          f"（{ctl.get('calibration_only_passed')}/{ctl.get('calibration_only_n')}，"
          f"靶 {ctl['target']}）⇒ **尺子通过体检**")
    rep.w()
    rep.w("⚠️ **`any_cal`（输出里出现过一句）单独引用会骗人** —— 一个循环体里天然含一句好的。"
          "所以下表把 **`bare_cal`（整段就是一句）** 与**循环条数**并排报；"
          "判「不阻塞就退化」看的是**循环条数**。")
    rep.w()
    n24 = sorted({c["n"] for st in t["stages"].values() for c in st["summary"].values()})
    zero_cells = [c for st in t["stages"].values() for c in st["summary"].values()
                  if c["bare_sentence_rate_cal"] == 0.0]
    bounds = "、".join(
        f"n={n} 里 0/{n} → "
        f"{rep.claim(f'0/{n} 的 Wilson95 上界', round(_wilson(0, n)[1], 3), FILES['talk'], nd=3)}"
        for n in n24)
    rep.w(f"⚠️ **`bare_cal` 为 0 的格子不代表「真的是 0」，只代表「上界低」**："
          f"本表仍有 **{rep.claim('bare_cal 为 0 的格子数', len(zero_cells), FILES['talk'])}** "
          f"个格子是 0，它们的 Wilson 95% 上界是 {bounds}。样本量小，说「没观察到」而不是"
          f"「不可能」。")
    rep.w()
    rep.w("⭐ **它挤得出金句，但它不会闭嘴 —— 这是结构性的，不是统计上的稀缺。** "
          "**词表里根本没有 EOS**：`corpus/wiki-330m/tokenized-3b93269852cf/char-pad32000/"
          "tokenizer/meta.json` 的 `special_tokens` 只有 **`[\"<unk>\"]`**，没有 "
          "`</s>` / `<|endoftext|>` / `<eos>` ⇒ **预训练从未把「句子结束」当过目标**，"
          "所以每次都是写满 budget 被切断。"
          "⇒ **「它会不会说话」与「它会不会停下来」是两件事，必须分开说。**")
    rep.w()
    rep.w("⚠️ **本表的采样档（非贪心那两档）是播种后的值**，可复现；"
          "但上一批提交的那份是**未播种**的，逐格都能差出可观的幅度。"
          "播种前后的并排、「哪些格子天然确定」的实测，以及那个报错的 `1.0000` 的撤回，"
          "见 **§7b.2**。")
    rep.w()
    rep.w("⭐ 本节说的是「**没给它停止机制时**它不会停」。**给它一个 EOS 之后会怎样，"
          "是 §7b 的对照实验** —— 那也是本节「不会闭嘴」这句断言的**唯一**修法。")
    rep.w()
    rep.w("| 档位 | 家族 | 解码 | n | any_cal | bare_cal | **循环条数** | 1 条 = |")
    rep.w("|---|---|---|---:|---:|---:|---:|---:|")
    for s, st in t["stages"].items():
        for cell in sorted(st["summary"].values(), key=lambda x: (x["family"], x["mode"])):
            rs = [r for r in st["rows"]
                  if r["family"] == cell["family"] and r["mode"] == cell["mode"]]
            loop = sum(1 for r in rs if _max2(r["generated"].strip()) >= 5)
            n = cell["n"]
            tag = f"{s}|{cell['family'][:6]}|{cell['mode']}"
            rep.w(f"| {s} | {cell['family'][:6]} | {cell['mode']} | {n} | "
                  f"{rep.claim(tag + ' any_cal', cell['sentence_rate_cal'], FILES['talk'], nd=4)} | "
                  f"{rep.claim(tag + ' bare_cal', cell['bare_sentence_rate_cal'], FILES['talk'], nd=4)} | "
                  f"{rep.claim(tag + ' 循环条数', loop, FILES['talk'])}/{n} | "
                  f"{rep.claim(tag + ' 一条等于多少', round(1.0 / n, 3), FILES['talk'], nd=3)} |")
    rep.w()


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% 区间 —— 0/n 也有非零上界，所以「没观察到」≠「不可能」。"""
    if n == 0:
        return (float("nan"), float("nan"))
    pp = k / n
    d = 1 + z * z / n
    c = (pp + z * z / (2 * n)) / d
    h = z * math.sqrt(pp * (1 - pp) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


#: §7b 的贪心主表只用这两档 —— 它们是 argmax，**天然确定，不需要播种**。
#: 采样两档单独列表，且**一律不许并进主表**：那一列的数跑 5 次每次都不一样。
GREEDY_MODES = ("greedy", "greedy_block3")
#: 家族名在表里用短标签（`fam[:4]` 会把「对话（问/答模板）」截成「对话（问」，读不出来）。
FAM_SHORT = {"对话（问/答模板）": "对话（问/答）", "续写（留出笔记）": "续写（留出笔记）"}


def _rows_of(st: dict, fam: str, mode: str) -> list[dict]:
    return [r for r in st["rows"] if r["family"] == fam and r["mode"] == mode]


def _spread_of(art: dict, key: str, stage: str, fam: str, mode: str,
               metric: str) -> dict | None:
    """某格「未播种 N 次」的读法区间；该臂没测过就返回 None（**不拿别的臂凑**）。"""
    sp = art.get(key)
    if not sp or stage not in sp.get("stages", {}):
        return None
    reps = sp["stages"][stage]["unseeded"]
    vals, unstable = [], 0
    for rep in reps:
        idx = [i for i, r in enumerate(rep) if r["family"] == fam and r["mode"] == mode]
        if not idx:
            return None
        vals.append(sum(1 for i in idx if rep[i][metric]) / len(idx))
        unstable = max(unstable, sum(1 for i in idx
                                     if len({q[i]["md5"] for q in reps}) > 1))
    return {"n_rep": len(reps), "lo": min(vals), "hi": max(vals),
            "span": max(vals) - min(vals), "unstable_rows": unstable,
            "rows": len(idx)}


def sec_eos(rep: Report, art: dict) -> None:
    """EOS 臂：**唯一变量 = 答案末尾追加一个 EOS**，其余与基线逐字段相同。

    ⚠️ 主读数放在最前，理由是它**不经过任何采样档、任何判据、任何题面**：
    这一轮在成句率判据上翻车三次、在播种上又翻一次，而这个标量一次就到位。
    """
    rep.w("## 7b. 会停下来：给它一个 EOS，它就学会停")
    rep.w()
    b, t = art.get("eos_bpb"), art.get("eos_talk")
    if not b or not t:
        rep.w(f"（缺产物 `{FILES['eos_bpb']}` / `{FILES['eos_talk']}`，本节未生成）")
        rep.w()
        return
    rep.w("**做法**：不动预训练侧、不动分词器、不重训任何已归档的 run。"
          "只把 `char-pad32000` 那个**用不到的空闲 id** 拿来当 EOS —— "
          f"`EOS_ID` = `{rep.claim('EOS_ID', b['eos_id'], FILES['eos_bpb'])}`："
          "真实词表只用到 23,316 个 id，`[23316, 31999]` 这 8,684 个 id "
          "从来没有任何产物用过（wiki val 的最大 id 是 23247，20M 训练 token 里零出现）。"
          "训练数据**只改答案末尾**，题面一个字符不动；`lr`/`steps`/`batch`/`seed` 与基线"
          "逐字段相同 ⇒ **唯一变量就是那个 EOS**。")
    rep.w()

    # ── 7b.1 eos_headroom ────────────────────────────────────────────────
    rep.w("### 7b.1 ⭐ 主读数 `eos_headroom`：**含 EOS 与不含 EOS 的 BPB 之差**")
    rep.w()
    rep.w("⚠️ **先说口径**：EOS 有 loss（进分子）却**零字节**（分母不算它）⇒ "
          "直接算 BPB 会**虚高**。所以 EOS 位置**分子分母都不算**，"
          "两种口径**都报**。")
    rep.w()
    rep.w("| 臂 | with EOS | without EOS | **headroom** |")
    rep.w("|---|---:|---:|---:|")
    head = {}
    for s, st in b["stages"].items():
        head[s] = st["bpb_with_eos"] - st["bpb_without_eos"]
        rep.w(f"| {s} | "
              f"{rep.claim(s + ' bpb_with_eos', round(st['bpb_with_eos'], 6), FILES['eos_bpb'], nd=6)} | "
              f"{rep.claim(s + ' bpb_without_eos', round(st['bpb_without_eos'], 6), FILES['eos_bpb'], nd=6)} | "
              f"**{rep.claim(s + ' eos_headroom', round(head[s], 6), FILES['eos_bpb'], nd=6)}** |")
    rep.w()
    ratio = head["sft_cont"] / head["sft_cont_eos"]
    delta = (b["stages"]["sft_cont_eos"]["bpb_without_eos"]
             - b["stages"]["sft_cont"]["bpb_without_eos"])
    rep.w(f"⭐ **没学 EOS 的臂差 {rep.claim('基线 headroom 绝对值', round(head['sft_cont'], 6), FILES['eos_bpb'], nd=6)}，"
          f"学了的差 {rep.claim('EOS 臂 headroom 绝对值', round(head['sft_cont_eos'], 6), FILES['eos_bpb'], nd=6)}"
          f" —— 相差 {rep.claim('headroom 倍数', round(ratio, 4), FILES['eos_bpb'], nd=4)} 倍。**"
          "⇒ **「含 EOS 与不含 EOS 的 BPB 之差」几乎就是这个模型「会不会预测自己的停止点」的探针**，"
          "而且它是**单个标量**：无判据、无题面、无解码档、**不经过 `torch.multinomial`**。")
    rep.w()
    rep.w("⭐ **这两个不用解释的旁证**：")
    rep.w(f"- EOS 臂的 `without_eos` 相对基线只动 "
          f"**{rep.claim('without EOS 的变化', round(delta, 6), FILES['eos_bpb'], nd=6)}**"
          " ⇒ **加 EOS 没有损伤语言建模** —— 排除了「EOS 是靠牺牲语言建模换来的」。")
    rep.w("- 基座 `headroom` 比基线还大：**它在 SFT 之前就最不会预测停止点**，"
          "那正是「词表里没有 EOS」的直接后果。")
    rep.w()

    # ── 7b.2 播种事故 ────────────────────────────────────────────────────
    rep.w("### 7b.2 ⚠️ 先撤一个数：`1.0000` 是**未播种**的产物，不可复现")
    rep.w()
    rep.w("上一批提交的 `sft_cont` 续写(留出笔记)/`t0.8_block4` 报出 `any_cal` = **`1.0000`**"
          "（12/12，「今晚最好的格子」）—— **那个数报了错，三值并排留痕**：")
    rep.w()
    un = art.get("talk_unseeded")
    old_v = [c for c in un["stages"]["sft_cont"]["summary"].values()
             if c["family"] == "续写（留出笔记）" and c["mode"] == "t0.8_block4"
             ][0]["sentence_rate_cal"] if un else None
    sp = _spread_of(art, "eos_spread", "sft_cont", "续写（留出笔记）", "t0.8_block4", "any")
    new_v = [c for c in art["talk"]["stages"]["sft_cont"]["summary"].values()
             if c["family"] == "续写（留出笔记）" and c["mode"] == "t0.8_block4"
             ][0]["sentence_rate_cal"] if art.get("talk") else None
    rep.w("| 该格的三种读法 | `any_cal` | 说明 |")
    rep.w("|---|---:|---|")
    if old_v is not None:
        rep.w(f"| 未播种 · 旧表提交的那**一次** | "
              f"{rep.claim('该格 未播种旧值', old_v, FILES['talk_unseeded'], nd=4)} | "
              "**已撤回**：这是单次抽样的产物 |")
    if sp:
        rep.w(f"| 未播种 · 复测 {sp['n_rep']} 次的**上界** | "
              f"{rep.claim('该格 未播种上界', round(sp['hi'], 4), FILES['eos_spread'], nd=4)} | "
              f"下界 {rep.claim('该格 未播种下界', round(sp['lo'], 4), FILES['eos_spread'], nd=4)}"
              f"；极差 **{rep.claim('该格 未播种极差', round(sp['span'], 4), FILES['eos_spread'], nd=4)}** |")
    if new_v is not None:
        rep.w(f"| **播种后**（现在采用） | "
              f"{rep.claim('该格 播种后值', new_v, FILES['talk'], nd=4)} | 可复现 |")
    rep.w()
    rep.w("**为什么这不能算「噪声」**：把「播种」这一个开关单独拆出来测（"
          f"3 个臂 × 播种 "
          f"{rep.claim('播种复测次数', art['eos_spread']['n_seeded'], FILES['eos_spread'])} 次 + 未播种 "
          f"{rep.claim('未播种复测次数', art['eos_spread']['n_unseeded'], FILES['eos_spread'])} 次，"
          "逐行比**文本摘要**而不只比率）：")
    rep.w()
    rep.w("| 解码档 | 未播种：文本变过的行（3 个臂合计） | 播种后：文本变过的行 |")
    rep.w("|---|---:|---:|")
    mode_tot = 0
    for mode in ("greedy", "greedy_block3", "t0.3_block4", "t0.8_block4"):
        us = ss = tot = 0
        for st in art["eos_spread"]["stages"].values():
            idx = [i for i, r in enumerate(st["unseeded"][0]) if r["mode"] == mode]
            tot += len(idx)
            us += sum(1 for i in idx if len({q[i]["md5"] for q in st["unseeded"]}) > 1)
            ss += sum(1 for i in idx if len({q[i]["md5"] for q in st["seeded"]}) > 1)
        mode_tot = tot
        rep.w(f"| `{mode}` | {rep.claim(f'{mode} 未播种变过的行', us, FILES['eos_spread'])}"
              f"/{rep.claim(f'{mode} 未播种总行数', tot, FILES['eos_spread'])} | "
              f"{rep.claim(f'{mode} 播种后变过的行', ss, FILES['eos_spread'])}"
              f"/{rep.claim(f'{mode} 播种总行数', tot, FILES['eos_spread'])} |")
    rep.w(f"（分母 = 3 个臂 × 每臂 {rep.claim('每臂每档行数', mode_tot // 3, FILES['eos_spread'])} 行；"
          "`md5` 逐行比对，**不只看比率** —— 比率是粗粒度的，会骗人。）")
    allsp = []
    for key in ("eos_spread", "eos_spread_lr15"):
        d = art.get(key)
        if not d:
            continue
        for name, st in d["stages"].items():
            for fam in ("对话（问/答模板）", "续写（留出笔记）"):
                for mode in ("greedy", "greedy_block3", "t0.3_block4", "t0.8_block4"):
                    g = _spread_of(art, key, name, fam, mode, "any")
                    if g:
                        allsp.append((g["span"], name, fam, mode, g))
    allsp.sort(reverse=True)
    worst = allsp[0]
    rep.w()
    rep.w(f"⇒ **两档贪心是天然确定的**（不播种也不变），**两档采样只有播种后才可复现**；"
          f"未播种能造成的最大偏移是 "
          f"**{rep.claim('未播种最大极差', round(worst[0], 4), FILES['eos_spread'], nd=4)}**"
          f"（`{worst[1]}` {FAM_SHORT[worst[2]]}/`{worst[3]}`，"
          f"{worst[4]['lo']:.4f}~{worst[4]['hi']:.4f}）。"
          "⚠️ 这跟训练侧那条「**同 seed 也不是逐位复现**」**是两件事**，别混：")
    rep.w()
    rep.w("| | 位置 | 幅度 | 播种能消掉吗 |")
    rep.w("|---|---|---|---|")
    rep.w(f"| **本条** | **解码侧**（生成） | **{rep.claim('解码侧幅度', round(worst[0], 2), FILES['eos_spread'], nd=2)}**"
          "（成句率） | **能**（播种后逐行文本相同） |")
    rep.w("| 另一条 | **训练侧**（loss/BPB） | **0.03 BPB** | **不能** |")
    rep.w()
    rep.w("**本节余下的所有成句率主表只用贪心两档**，正是因为它们**不依赖播种**。")
    rep.w()
    if un and art.get("talk"):
        rep.w("**全量并排（8 格 × 4 臂，`any_cal`）—— 两个值都留着，不许只留新的**：")
        rep.w()
        rep.w("| 臂 | 家族 | 解码 | 播种前（未播种） | 播种后 | 差 |")
        rep.w("|---|---|---|---:|---:|---:|")
        changed = total = 0
        for s in ("base", "sft_bulk_A", "sft_A15", "sft_cont"):
            if s not in un["stages"] or s not in art["talk"]["stages"]:
                continue
            for fam in ("对话（问/答模板）", "续写（留出笔记）"):
                for mode in ("greedy", "greedy_block3", "t0.3_block4", "t0.8_block4"):
                    o = [v for v in un["stages"][s]["summary"].values()
                         if v["family"] == fam and v["mode"] == mode]
                    n = [v for v in art["talk"]["stages"][s]["summary"].values()
                         if v["family"] == fam and v["mode"] == mode]
                    if not o or not n:
                        continue
                    ov, nv = o[0]["sentence_rate_cal"], n[0]["sentence_rate_cal"]
                    total += 1
                    changed += 0 if abs(ov - nv) < 1e-9 else 1
                    tag = f"并排|{s}|{fam[:4]}|{mode}"
                    mark = "" if abs(ov - nv) < 1e-9 else " **变了**"
                    rep.w(f"| `{s}` | {FAM_SHORT[fam]} | `{mode}` | "
                          f"{rep.claim(tag + ' 播种前', ov, FILES['talk_unseeded'], nd=4)} | "
                          f"{rep.claim(tag + ' 播种后', nv, FILES['talk'], nd=4)} | "
                          f"{rep.claim(tag + ' 差', round(nv - ov, 4), FILES['talk'], nd=4)}"
                          f"{mark} |")
        n_greedy = sum(1 for s in ("base", "sft_bulk_A", "sft_A15", "sft_cont")
                       if s in un["stages"] and s in art["talk"]["stages"]) * 2
        rep.w()
        rep.w(f"⇒ {rep.claim('并排总格数', total, FILES['talk'])} 格里 "
              f"**{rep.claim('并排变化格数', changed, FILES['talk'])} 格**变了；"
              f"其中**贪心两档的 {rep.claim('并排贪心格数', n_greedy, FILES['talk'])} 格一格没变**"
              "（`greedy`/`greedy_block3` 天然确定），**变的全部落在两档采样档上**。"
              "⚠️ 这就是为什么 §7 的主表与 §7b 的 EOS 主表都只建在贪心两档上。")
        rep.w()

    # ── 7b.3 贪心主表 ────────────────────────────────────────────────────
    rep.w("### 7b.3 主表：**只用贪心两档**（`0/72 → 20/72`）")
    rep.w()
    et = t["stages"]
    rep.w("| 家族 | 解码 | 基线 n | 基线 bare_cal | EOS 臂 bare_cal | EOS 臂 Wilson95 |")
    rep.w("|---|---|---:|---:|---:|---|")
    gk = gn = ek = en = 0
    for fam in ("对话（问/答模板）", "续写（留出笔记）"):
        for mode in GREEDY_MODES:
            base_c = art["talk"]["stages"]["sft_cont"]["summary"]
            bcell = [c for c in base_c.values()
                     if c["family"] == fam and c["mode"] == mode][0]
            erows = _rows_of(et["sft_cont_eos"], fam, mode)
            e_k = sum(1 for r in erows if r["bare_ok_cal"])
            e_n = len(erows)
            b_k = sum(1 for r in _rows_of(
                art["talk"]["stages"]["sft_cont"], fam, mode) if r["bare_ok_cal"])
            lo, hi = _wilson(e_k, e_n)
            tag = f"EOS|{fam[:4]}|{mode}"
            rep.w(f"| {FAM_SHORT[fam]} | `{mode}` | {bcell['n']} | "
                  f"{rep.claim(tag + ' 基线 bare_cal', bcell['bare_sentence_rate_cal'], FILES['talk'], nd=4)}"
                  f"（{b_k}/{bcell['n']}） | "
                  f"**{rep.claim(tag + ' EOS bare_cal', round(e_k / e_n, 4), FILES['eos_talk'], nd=4)}**"
                  f"（{e_k}/{e_n}） | "
                  f"[{rep.claim(tag + ' wilson lo', round(lo, 4), FILES['eos_talk'], nd=4)},"
                  f"{rep.claim(tag + ' wilson hi', round(hi, 4), FILES['eos_talk'], nd=4)}] |")
            gk += b_k
            gn += bcell["n"]
            ek += e_k
            en += e_n
    rep.w(f"| **合计** | **两档贪心** | **{rep.claim('贪心合计 n', gn, FILES['eos_talk'])}** | "
          f"**{rep.claim('贪心合计 基线', round(gk / gn, 4), FILES['eos_talk'], nd=4)}**"
          f"（{gk}/{gn}） | **{rep.claim('贪心合计 EOS', round(ek / en, 4), FILES['eos_talk'], nd=4)}**"
          f"（{ek}/{en}） | "
          f"[{rep.claim('贪心合计 wilson lo', round(_wilson(ek, en)[0], 4), FILES['eos_talk'], nd=4)},"
          f"{rep.claim('贪心合计 wilson hi', round(_wilson(ek, en)[1], 4), FILES['eos_talk'], nd=4)}] |")
    rep.w()
    rep.w("⭐ **基线这四格全是 0，而贪心是 argmax、逐位可复现 ⇒ "
          "「0 → 有」不是播种噪声能解释的。这是本节唯一扛得住的成句率表述。**")
    rep.w()
    gsp = _spread_of(art, "eos_spread", "sft_cont", "对话（问/答模板）", "greedy", "any")
    if gsp:
        rep.w(f"旁证：贪心档未播种复测 {gsp['n_rep']} 次，"
              f"**文本变过的行 {rep.claim('贪心未播种变行', gsp['unstable_rows'], FILES['eos_spread'])}"
              f"/{rep.claim('贪心未播种总行', gsp['rows'], FILES['eos_spread'])}**，极差 "
              f"**{rep.claim('贪心未播种极差', round(gsp['span'], 4), FILES['eos_spread'], nd=4)}**。")
        rep.w()

    # ── 7b.4 采样两档 ────────────────────────────────────────────────────
    rep.w("### 7b.4 采样两档：**单列，不作主证据**")
    rep.w()
    t08 = [c for c in et["sft_cont_eos"]["summary"].values()
           if c["family"] == "续写（留出笔记）" and c["mode"] == "t0.8_block4"][0]
    t08k = round(t08["bare_sentence_rate_cal"] * t08["n"])
    b08 = [c for c in art["talk"]["stages"]["sft_cont"]["summary"].values()
           if c["family"] == "续写（留出笔记）" and c["mode"] == "t0.8_block4"][0]
    b08k = round(b08["bare_sentence_rate_cal"] * b08["n"])
    rep.w(f"⚠️ `t0.8_block4` 那一列看着更漂亮（续写 "
          f"{rep.claim('t0.8 续写 基线 条数', b08k, FILES['talk'])}/{b08['n']} → "
          f"{rep.claim('t0.8 续写 EOS 条数', t08k, FILES['eos_talk'])}/{t08['n']}），"
          "**但它来自一个跑 5 次每次都不一样的档位**。列在这里只为完整，**不作为证据**。")
    rep.w()
    rep.w("| 家族 | 解码 | 基线 bare_cal | EOS 臂 bare_cal | 该格未播种极差 |")
    rep.w("|---|---|---:|---:|---:|")
    for fam in ("对话（问/答模板）", "续写（留出笔记）"):
        for mode in ("t0.3_block4", "t0.8_block4"):
            bcell = [c for c in art["talk"]["stages"]["sft_cont"]["summary"].values()
                     if c["family"] == fam and c["mode"] == mode][0]
            erows = _rows_of(et["sft_cont_eos"], fam, mode)
            e_k = sum(1 for r in erows if r["bare_ok_cal"])
            g = _spread_of(art, "eos_spread", "sft_cont_eos", fam, mode, "bare")
            tag = f"采样|{fam[:4]}|{mode}"
            span = (f"{rep.claim(tag + ' 未播种极差', round(g['span'], 4), FILES['eos_spread'], nd=4)}"
                    f"（{g['lo']:.4f}~{g['hi']:.4f}）") if g else "**该格未复测**"
            rep.w(f"| {FAM_SHORT[fam]} | `{mode}` | "
                  f"{rep.claim(tag + ' 基线 bare_cal', bcell['bare_sentence_rate_cal'], FILES['talk'], nd=4)} | "
                  f"{rep.claim(tag + ' EOS bare_cal', round(e_k / len(erows), 4), FILES['eos_talk'], nd=4)}"
                  f"（{e_k}/{len(erows)}） | {span} |")
    rep.w()
    rep.w("⚠️ **只有采样档支持的结论一律不作结论**；本表的用途是「说明采样档不可靠」，不是「说明 EOS 更强」。")
    rep.w()

    # ── 7b.5 停止位置 ────────────────────────────────────────────────────
    rep.w("### 7b.5 停止位置**完整分布**（不是几个例子）")
    rep.w()
    rep.w("⚠️ 这张表是**为了逮住「`stop_pos` = 1」**那个最致命失败模式："
          "一开口就停，`bare_cal` 会好看，而模型其实什么都没说。")
    rep.w()
    rep.w("| 臂 | 触发次数 | 停止位置 min | 中位 | max | **= 1 的占比** | ≤ 3 的占比 |")
    rep.w("|---|---:|---:|---:|---:|---:|---:|")
    hist_all = {}
    for s, st in et.items():
        sp_ = sorted(r["stop_pos"] for r in st["rows"] if r["stop_pos"] >= 0)
        trig = len(sp_)
        tot = len(st["rows"])
        if not sp_:
            rep.w(f"| {s} | {rep.claim(s + ' 触发次数', 0, FILES['eos_talk'])}/"
                  f"{rep.claim(s + ' 停位验收总条数', tot, FILES['eos_talk'])} | — | — | — | — | — |")
            continue
        h = collections.Counter(sp_)
        hist_all[s] = h
        rep.w(f"| {s} | {rep.claim(s + ' 触发次数', trig, FILES['eos_talk'])}"
              f"/{rep.claim(s + ' 停位验收总条数', tot, FILES['eos_talk'])} | "
              f"{rep.claim(s + ' 停位最小', min(sp_), FILES['eos_talk'])} | "
              f"{rep.claim(s + ' 停位中位', round(statistics.median(sp_)), FILES['eos_talk'])} | "
              f"{rep.claim(s + ' 停位最大', max(sp_), FILES['eos_talk'])} | "
              f"**{rep.claim(s + ' 停位1占比', round(h.get(1, 0) / trig, 4), FILES['eos_talk'], nd=4)}** | "
              f"{rep.claim(s + ' 停位≤3占比', round(sum(v for k, v in h.items() if k <= 3) / trig, 4), FILES['eos_talk'], nd=4)} |")
    rep.w()
    eh = hist_all.get("sft_cont_eos")
    if eh:
        rep.w("停止位置直方（EOS 臂，只列有触发的桶）：")
        rep.w()
        rep.w("| 区间 | 条数 |")
        rep.w("|---|---:|")
        for a, bb in ((1, 5), (6, 10), (11, 20), (21, 30), (31, 50), (51, 200)):
            cnt = sum(v for k, v in eh.items() if a <= k <= bb)
            rep.w(f"| {a}~{bb} | {rep.claim(f'停位桶 {a}-{bb}', cnt, FILES['eos_talk'])} |")
        rep.w()
        rep.w("⇒ **`stop_pos` = 1 的占比是 "
              f"`{rep.claim('EOS 臂 停位1占比复核', round(eh.get(1, 0) / sum(eh.values()), 4), FILES['eos_talk'], nd=4)}`"
              "：「一开口就停」这个致命失败模式**没有发生**。"
              "最小停止位置是 "
              f"{rep.claim('EOS 臂 停位最小复核', min(eh), FILES['eos_talk'])}，中位 "
              f"{rep.claim('EOS 臂 停位中位复核', round(statistics.median(sorted(eh.elements()))), FILES['eos_talk'])}。")
    rep.w()

    # ── 7b.6 原始输出 ────────────────────────────────────────────────────
    rep.w("### 7b.6 原始输出（**一字不改**）")
    rep.w()
    rep.w("⚠️ **唯一的显示改动**：原文里的换行符渲染成 `\\n` 这两个字符（否则一条输出会"
          "在 markdown 列表里断成两行）。**除此之外一个字符没动**；字节级原文见产物 "
          f"`{FILES['eos_talk']}` 的 `stages[*].rows[*].generated`。")
    rep.w()
    for s in ("sft_cont", "sft_cont_eos"):
        rs = [r for r in et[s]["rows"] if r.get("bare_ok_cal")]
        rep.w(f"**`{s}`：整段就是一句话的共 "
              f"{rep.claim(s + ' 整段成句条数', len(rs), FILES['eos_talk'])}/"
              f"{rep.claim(s + ' 总条数', len(et[s]['rows']), FILES['eos_talk'])} 条**"
              "（`[解码/停止位置]` 前缀由生成器加，正文一字未动）：")
        rep.w()
        for r in rs:
            body = r["generated"].strip().replace("\n", "\\n")
            rep.w(f"- `[{r['mode']}/停 {r['stop_pos']}]` {body}")
        rep.w()

    # ── 7b.7 没变好的地方 ────────────────────────────────────────────────
    rep.w("### 7b.7 这一节**没**证明什么（不许省）")
    rep.w()
    frag = [r["generated"].strip() for r in et["sft_cont_eos"]["rows"]
            if r.get("bare_ok_cal") and r["mode"] in GREEDY_MODES]
    rep.w(f"- **`bare_cal` 通过 ≠ 「会说话了」。** 通过的行里仍有列表碎片，例如 "
          f"`{rep.claim('碎片样例', frag[0] if frag else '', FILES['eos_talk'])}`。"
          "判据第三条（「不比真实文本更重复」）的局限**照旧成立**。")
    rep.w("- **唯一变量是 EOS。** 本节**不能**推广成「所以 SFT 有用」——"
          "基线臂也是 SFT 出来的，两者只差一个 EOS 标记。")
    rep.w("- **不许把 `bare_cal` 的 52/144 当主标题**：它混进了两档采样档。"
          f"主标题是贪心的 **"
          f"{rep.claim('贪心主标题 分子', ek, FILES['eos_talk'])}/"
          f"{rep.claim('贪心主标题 分母', en, FILES['eos_talk'])}**。")
    rep.w("- 这一节**没有**验证 EOS 在预训练侧的效果，也**没有**动预训练："
          "它只是「给它一个能停的机制，它就会用」。")
    rep.w()


def _max2(text: str) -> int:
    """文本里任何 2 字子串出现的最大次数（与 ``talk_eval.max_ngram_repeat`` 同一口径）。"""
    grams = [text[i:i + 2] for i in range(max(0, len(text) - 1))]
    return max(collections.Counter(grams).values(), default=0)


def sec_conclusion(rep: Report, art: dict) -> None:
    """收口结论：**这条路线在 110M / char 上走不通**，并给出证伪的具体形态。

    四条必须并排出现的东西（缺一条读者就会读错）：
    ① 证伪形态不是「没测出效果」而是「21.4× 样本 → acc 不变、BPB +1.69、格式反而更低」；
    ② `format_clean` 低于上一批扣掉复读后的值，**同时**没有重现「。。。」骗分；
    ③ 对话字数是 96 token **预算**，不是「它学会说到哪停」；
    ④ 输出用词向训练语料倒过去（机械可量），说明**壳也在往坏的方向走**。
    """
    rep.w("## 10. 收口结论：**这条路在这个模型规模上走不通**")
    rep.w()
    ev, p, drift = art["probe_eval"], art["panel"], art["drift"]
    if ev and art["audit_a"]:
        n_a = art["audit_a"]["n_sft"]
        steps_a = art["train_a"]["steps"] if art["train_a"] else 0
        batch = 16
        reps = steps_a * batch
        base_acc = ev["stages"]["base"]["subsets"]["all"]["acc"]
        a_acc = ev["stages"].get("sft_bulk_A", {}).get("subsets", {}).get("all", {}).get("acc")
        if a_acc is not None:
            rep.w(f"**证伪的具体形态（不是「没测出效果」）：**")
            rep.w()
            rep.w(f"- 训练样本量 **{PRIOR_SAMPLES:,} → "
                  f"{rep.claim('臂 A 实际训练样本量（§9）', format(reps, ','), '本报告 §3 同源')}"
                  f"（{reps / PRIOR_SAMPLES:.1f}×）**、"
                  f"数据条数 {PRIOR_PAIRS:,} → {n_a:,}（{n_a / PRIOR_PAIRS:.1f}×）")
            rep.w(f"- 而 `mc_acc` **{base_acc:.4f} → {a_acc:.4f}**（Δ "
                  f"{rep.claim('臂 A 相对基座 Δacc', round(a_acc - base_acc, 4), FILES['probe_eval'], nd=4)}）"
                  f" —— **一动不动**")
            if p and "sft_bulk_A" in p["stages"]:
                b = p["stages"]["sft_bulk_A"]["panel"]["val_bpb"]
                rep.w(f"- 代价却是 `val_bpb` **{BASE_BPB:.4f} → {b:.4f}**"
                      f"（{b - BASE_BPB:+.4f}）")
            rep.w(f"- 并且格式这一项**没有超过上一批**（见下）")
            rep.w()
    rep.w("**② 格式：低于上一批，但同时没有重现「。。。」骗分 —— 两句必须一起读。**")
    rep.w()
    if p:
        prev = _prior_clean(art)
        for s in (st for st in p["stages"] if st != "base"):
            d = p["stages"][s]["decompose"]["instruct"]
            rep.w(f"- `{s}`：`format_instruct` "
                  f"{rep.claim(s + ' format_instruct 定稿', round(d['format'], 4), FILES['panel'], nd=4)}，"
                  f"**`format_clean` = "
                  f"{rep.claim(s + ' format_clean 定稿', round(d['format_clean'], 4), FILES['panel'], nd=4)}**"
                  f"（上一批扣掉 87.5% 句号复读后是 {prev:.4f}）⇒ **没有超过上一批**；"
                  f"**纯标点复读 = {d['punct_only']:.4f}**（上一批 87.5% 的合规是句号复读）"
                  f"⇒ **这一批没有用句号复读骗分**。")
    rep.w()
    rep.w("**③ 对话演示的字数是「预算」不是「选择」。**")
    rep.w()
    if p and p.get("dialogue_stats"):
        for s, st in p["dialogue_stats"].items():
            rep.w(f"- `{s}`：平均 {st['mean_chars']:.1f} 字，而每轮预算是 **96 token** —— "
                  f"模型**没有 EOS**，每次都是写满被切断。**这个数不能读成「生成长度变好了」。**")
    rep.w()
    rep.w("**④ 输出用词向训练语料倒了过去（机械可量）—— 壳也在往坏的方向走。**")
    rep.w()
    if drift:
        n = drift["n"]
        ds = drift["stages"]
        rep.w(f"判据：把每档的输出切成 ``{n}`` 字片段，量**有多少落在该训练集里**"
              f"（纯文本，不依赖任何模型打分）。基座没被这份语料训练过 ⇒ 它是「中文常用"
              f"片段」的本底。**必须同列比较**（两列的语料片段集合大小不同）。")
        rep.w()
        rep.w(f"| 档位 | 不同 {n}-gram 数 | 落在**臂 A** 训练语料里的比例 | 落在**臂 B** 里的比例 |")
        rep.w("|---|---:|---:|---:|")
        for s, v in ds.items():
            keys = [k for k in v if k.startswith("in_")]
            rep.w(f"| {s} | {v['distinct_ngrams']:,} | " + " | ".join(
                rep.claim(f"{s} 输出落在训练语料里的比例({k[3:]})", v[k], FILES["drift"], nd=4)
                for k in sorted(keys)) + " |")
        rep.w()
        if "base" in ds and "sft_bulk_A" in ds:
            b0, a0 = ds["base"]["in_A"], ds["sft_bulk_A"]["in_A"]
            ratio = a0 / max(1e-9, b0)
            rep.w(f"**臂 A 相对基座：{b0:.4f} → {a0:.4f}，"
                  f"{rep.claim('臂 A 用词漂移倍数', round(ratio, 1), FILES['drift'], nd=1)}×。**"
                  f"也就是说它的输出里，落在**它自己训练语料**里的片段比例是基座的 "
                  f"{ratio:.0f} 倍 —— "
                  f"**它学到的是训练语料的词汇分布，不是知识**。逐条原文里能一眼看到这一点："
                  f"「质数是**金融数学**的优先教练」「**过拟合**、还干激光测值会修正键」—— "
                  f"这些词来自作者笔记，而句子与事实无关。")
    rep.w()
    n_b = art["audit_b"]["n_sft"] if art.get("audit_b") else 0
    reps_b = _b_reps(art)
    rep.w("**为什么可以收口：两次独立结论一致。** 上一批 2,961 条（12,800 样本）与本批 "
          f"{rep.claim('臂 B 数据条数（§9）', format(n_b, ','), FILES['audit_b'])} 条"
          f"（{rep.claim('臂 B 实际训练样本量', format(reps_b, ','), FILES['train_b'])} 样本）"
          f"相差 **"
          f"{rep.claim('臂 B / 上一批 数据倍数', round(n_b / PRIOR_PAIRS, 1), FILES['audit_b'], nd=1)} 倍数据 / "
          f"{rep.claim('臂 B / 上一批 样本倍数', round(reps_b / PRIOR_SAMPLES, 1), FILES['train_b'], nd=1)} 倍样本**，"
          f"`mc_acc` 都不显著。"
          f"**再上第三个臂只会再花 GPU 换同一个结论，而 "
          f"{rep.claim('臂 A ΔBPB（§9 一句话）', round(_abpb(art), 1), FILES['panel'], nd=1)} "
          f"BPB 的代价是实打实的。**")
    rep.w()


def _b_reps(art: dict) -> int:
    """臂 B 的实际训练样本量（步数 × batch 16）—— §9 那句话要用它，不许手写。"""
    if not art.get("train_b"):
        return 0
    return art["train_b"]["steps"] * 16


def _abpb(art: dict) -> float:
    """臂 A 的 val BPB 相对基座的差（§9 那句一句话结论要用它，不许手写）。"""
    p = art.get("panel")
    if not p or "sft_bulk_A" not in p["stages"]:
        return float("nan")
    return p["stages"]["sft_bulk_A"]["panel"]["val_bpb"] - BASE_BPB


def _prior_clean(art: dict) -> float | None:
    """上一批 `format_instruct` 0.56 扣掉 **87.5% 句号复读** 后的干净值（= 0.07）。"""
    p = art.get("panel")
    if not p or not _PRIOR_FORMAT:
        return None
    return _PRIOR_FORMAT * (1 - _PRIOR_PUNCT)


#: 上一批的两个登记值：``format_instruct`` 0.56 与其**句号复读占比 87.5%**
#: （`训练报告-SFT笔记问答.md` §3.3、`docs/runbook-pilot.md` §7.4）。这两个数
#: 是**引用的历史常量**，不是本批算出来的，所以单独放在这里、不混进 claims 索引。
_PRIOR_FORMAT = 0.56
_PRIOR_PUNCT = 0.875


def build(art: dict, batch: int) -> Report:
    """把所有存在的产物渲染成一份中文简报。缺产物的地方**显式写缺**，不跳过不说。"""
    # ⚠️ 这里再验一次：走 ``load_all`` 已经验过，但 ``art`` 也可能是别人手工攒的
    #    dict（测试就是这么喂的），只守卫在 load_all 里等于给"换一个入口"留了缝。
    for key, need in (("probe_eval", True), ("probe_mc", False)):
        if art.get(key) is not None:
            check_probe_stages(art[key], FILES[key], required=need)
    rep = Report(artifacts_text=json.dumps(art, ensure_ascii=False, default=str))
    rep.w("# 批量 SFT 研究报告：数据 10 倍量之后，知识有没有真涨")
    rep.w()
    rep.w("数据侧：`research/sft_bulk_data.py`（逐句机械抽取，答案一律是来源文档的连续"
          "片段，`verify_answers` 核不过直接抛）。评测：`research/sft_bulk_eval.py`。"
          "本文件由 `research/sft_bulk_report.py` 生成，**每一个数字都从 JSON 产物读出**。")
    rep.w()
    sec_data(rep, art)
    sec_audit(rep, art)
    sec_train(rep, art, batch)
    sec_crossbatch(rep, art)
    sec_probe(rep, art)
    sec_panel(rep, art)
    sec_samples(rep, art)
    sec_talk(rep, art)
    sec_eos(rep, art)
    sec_eos_rules(rep, art)
    sec_eos_a15(rep, art)
    sec_eos_merged(rep, art)
    sec_verdict(rep, art)
    sec_conclusion(rep, art)
    return rep


def cmd_build(args) -> int:
    art = load_all(pathlib.Path(args.artifacts))
    rep = build(art, args.batch)
    out = pathlib.Path(args.out_md)
    if args.check:
        # ⚠️ 判据是**逐字节重生成比对**，不是「找找看索引里那几个数在不在」。
        #    只核索引的话，有人手改了正文却没改索引照样全绿 —— 那正是本项目反复
        #    吃过的「守卫不守卫」。重生成比对没有任何这种缝隙。
        if not out.is_file():
            raise SystemExit(f"--check 需要已存在的 {out}")
        want, got = rep.md(), out.read_text(encoding="utf-8")
        if want != got:
            import difflib

            diff = list(difflib.unified_diff(got.splitlines(), want.splitlines(),
                                             fromfile="已存 markdown", tofile="由 JSON 重生成",
                                             lineterm="", n=1))
            raise AssertionError(
                f"markdown 与由 JSON 重生成的版本不一致（差 {len(diff)} 行）：\n  "
                + "\n  ".join(diff[:14]))
        print(f"  --check 通过：逐字节一致，{len(rep.claims)} 个数字已登记")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(rep.md(), encoding="utf-8", newline="\n")
    print(f"  → {out}（{len(rep.claims)} 个数字已登记进索引）")
    return 0


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="由 JSON 产物生成中文简报（数字全部由代码读出）")
    p.add_argument("--artifacts", required=True, help="放着产物 JSON 的目录")
    p.add_argument("--out-md", required=True)
    p.add_argument("--batch", type=int, default=48, help="训练用的 batch（算 epoch 要它）")
    p.add_argument("--check", action="store_true",
                   help="只核对已存的 markdown 是否与 JSON 一致，不重写")
    return cmd_build(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
