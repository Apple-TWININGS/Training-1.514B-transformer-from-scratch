"""§7.7 那条「阈值随长度变」的性质 —— 进 CI。

⚠️ **char 家族的 fertility 恒等式不在这里**：它由 `tests/test_char_identity.py`（9 条）
与生产者模块 `research/fertility_guard.py`（+ CLI，违规退 2）承担。
本文件原来也写过一份（`test_char_family_identity_*` / `*_crlf_*`）—— 那是**重复副本**，
已按「同一件事只许有一份实现」删掉。**守卫没有被削弱，只是搬到了正主那里。**

为什么单独测
------------
§7.7 的纪律是「拿绝对数字判生成质量的判据，必须先过校准体检」，而它的依据是
`research.talk_eval.calibrate()` 的两个性质：

1. **p95(max-2gram) 随长度不降** —— 这就是「同一句话越长，它本来就更容易重复」；
2. **池子不够时必须报「没有基线」，不许给出一个看起来能用的阈值** ——
   该函数在池子 < 20 时返回哨兵 `p95_max2 = 10**6` 并把 `n` 记成 0，
   而判据 `judge_calibrated()` 必须据此**拒绝**，不许放过（否则「没测」会伪装成「没问题」）。

这两条原来只活在散文里，而它们的实测依赖 `corpus/`（不入版本库）⇒ CI 跑不到。
所以这里**现场合成文本**把性质钉住：`corpus/` 一个字都不读。

合成规则（要改的话就看这一段）
------------------------------
- 字母表 = `"甲乙丙丁戊己"` **6 个字**（故意小：2-gram 重复频繁，p95 才是非平凡值；
  用 115 个常用汉字时 p95 会饱和在 1~2，单调性就成了空转）；
- 每个目标长度造 **400 句**、每句**恰好该长度**、**以「。」收尾** —— 必须成句：
  `corpus_sentences()` 按句末标点切分且只留 12≤len≤120，不成句的合成文本会让池子为空
  （这一点第一次探针就踩到了：池子空 ⇒ 读到哨兵 ⇒ 断言看似通过其实什么都没测）；
- 种子固定，断言里不含随机性。
"""

from __future__ import annotations

import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from research.talk_eval import calibrate, judge_calibrated  # noqa: E402

ALPHABET = "甲乙丙丁戊己"
LENGTHS = (12, 24, 48, 96)
PER_LENGTH = 400
SEED = 20261007


def _synthetic_corpus() -> str:
    """按模块 docstring 的「合成规则」造语料：每句恰好长、以「。」收尾。"""
    rng = random.Random(SEED)
    return "".join("".join(rng.choice(ALPHABET) for _ in range(n - 1)) + "。"
                   for n in LENGTHS for _ in range(PER_LENGTH))


def test_calibrate_p95_is_non_decreasing_in_length():
    """⚠️ 这条哪天红了，先读 §7.7：那说明「阈值随长度单调」这个常识**不安全**。

    ⇒ 按裁决必须**报出来并写进 runbook**，**不许放宽断言** ——
    一个不单调的「真实文本基线」意味着「同长度对照」这个前提本身需要重新论证。
    """
    text = _synthetic_corpus()
    cal = calibrate(text, LENGTHS, n=300, seed=0)
    assert all(c["n"] > 0 for c in cal.values()), f"池子不足、读到的是哨兵：{cal}"
    vals = [cal[n]["p95_max2"] for n in LENGTHS]
    assert vals == sorted(vals), f"p95 未随长度非降：{list(zip(LENGTHS, vals))}"
    assert vals[-1] - vals[0] >= 2, (
        f"值跨度只有 {vals[-1] - vals[0]}（{vals}）⇒ 单调性可能是空转，测不出东西"
    )


def test_calibrate_reports_no_baseline_instead_of_a_usable_threshold():
    """⚠️「失败不许变成好看的默认值」在本函数上的落点。

    池子 < 20 时返回哨兵 `10**6`（对任何句子都恒「不超过」）——
    所以必须有 `n = 0` 把它标出来，而 `judge_calibrated()` 必须据此拒绝。
    """
    short_only = "甲乙丙丁戊己庚辛壬癸子丑寅卯。" * 3
    cal = calibrate(short_only, [60, 90], n=300, seed=0)
    assert all(c["n"] == 0 for c in cal.values()), f"空池竟然报了非零样本数：{cal}"
    sentence = "甲" * 59 + "。"
    # ⚠️ 第二个参数是**整张** `{长度: 阈值}` 表，不是其中一条 —— 传错会 TypeError（不是静默通过）
    ok, why = judge_calibrated(sentence, cal)
    assert ok is False and "基线" in why, (ok, why)
