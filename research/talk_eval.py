"""「它到底会不会说话」的机械验收 —— 不许用「看着还不错」当结论。

三件事各自都能把结论带偏，所以三件都写死在这里：

**一、解码政策里有 ``硬禁 n-gram``，而且必须留一档「不禁」当对照**

实测（同一份权重、同一个模型、只换解码政策）：贪心无阻塞会退化复读
（``中国的首都是北京，它位于北京市西城区，东临北京，南接北京，西连北京，北靠北京。``），
而贪心 + **硬禁 3-gram** 能出人话。⚠️ **软惩罚拦不住**：惩罚之后被禁的 token 往往仍是
argmax —— 所以这里是 ``logits = -inf``，不是缩放。四档 = ``贪心+禁3`` / ``贪心``（对照）
/ ``T0.3 top_p0.7 禁4`` / ``T0.8 top_p0.95 禁4``。

**二、成句判据有三档尺子，结论会随尺子翻转 ⇒ 必须并报**

``v1`` = ``≥12 汉字 + 句末标点 + 无 ≥3 字重复``；``v2`` = v1 + 无 2-gram 出现 ≥3 次；
``v3`` = v2 + 汉字占比 ≥60%。⚠️ 实测同一批输出在 v1 下 **30%**、在 v2/v3 下 **12%** ——
而且**哪一档解码最好也会翻转**（v1 下贪心+禁3 第一，v2 下 T0.8禁4 第一）。
所以本模块**只报区间、不给解码档排名**，并把**被更严尺子误杀的原文**一并贴出来。

**三、``any_cal`` 单独引用会骗人 —— 必须与 ``bare_cal`` 和「循环条数」同进同出**

``any_cal`` = 「输出里**出现过**一句完整话」。⚠️ **一个循环体里天然含一句好的**，
所以这个指标**结构上就发现不了循环**。实测反例（**引用成句率时必须把它带上**）：

    sft_bulk_A 对话 greedy（**不加 n-gram 阻塞**）any_cal = **0.667** —— 看着像「会说话」，
    而它的实际输出是「地球到太阳有多远是附近的天体。其他大小不大于地球之和，大于地球之和。×N」

⇒ 只报 ``any_cal`` 会把「不阻塞」读成「也能说话」。所以本模块报三个量：
``any_cal``（出现过一句）／``bare_cal``（**整段**就是一句）／**循环条数**
（整段输出的 max-2gram ≥5）。**判「硬禁 n-gram 是必需项」用的是循环条数，不是 ``any_cal``。**

**四、``sentence_rate`` 不是「说得对」**

成句的输出里有 ``1911年创建…1904年…``（自相矛盾）、``它的质量和质量都与物质相同``
（退化）、``首都的首府``（事实错）。**它量的只是通顺与否**，不许升级成正确性。

**五、两种停止口径：默认 ``eos_only``，部署建议 ``eos_then_tail``**

``eos_only`` = 遇 EOS 停（没有 EOS 的臂就是写满预算）；``--stop-tail`` 打开 ``eos_then_tail``
= 遇 EOS 停，**否则停在第一个句末标点**（集合写死 ``。！？…``、不含换行，并落进产物）。
实测 ``sft_A15``（27,406 条、无 EOS、贪心两档 ``bare_cal``）：**1/72 → 20/72**，
**与花训练成本做出 EOS 的臂打平**（20/72），而且零训练零改权重。⚠️ 但**默认必须留在
``eos_only``**：既有产物与该口径绑定，改默认 = 让全库数字静默失配。证据：报告 §7c/§7e。
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research import notes_probe as NP  # noqa: E402
from research import posttrain as PT  # noqa: E402
from research import sft_bulk_eval as SB  # noqa: E402
from research import sft_cont_data as SC  # noqa: E402
from research import sft_eos as SE  # noqa: E402
from research import sft_notes_data as SN  # noqa: E402

#: 四档解码。``block`` = 硬禁的 n（0 = 不禁）；**「不禁」那一档是对照，删了就没证据**。
MODES = (
    {"name": "greedy_block3", "greedy": True, "temperature": 1.0, "top_p": None, "block": 3},
    {"name": "greedy", "greedy": True, "temperature": 1.0, "top_p": None, "block": 0},
    {"name": "t0.3_block4", "greedy": False, "temperature": 0.3, "top_p": 0.7, "block": 4},
    {"name": "t0.8_block4", "greedy": False, "temperature": 0.8, "top_p": 0.95, "block": 4},
)
#: 三档绝对尺子（逐档加严）+ 一档**校准尺子**。**每个数字都要标注用的是哪一档**。
CRITERIA = ("v1", "v2", "v3")
#: 校准要覆盖的输出长度区间 —— 短句到两句话。逐长度各取几百个真实窗口算分位。
LENGTHS = tuple(range(16, 97, 2))
_SENT_SPLIT = re.compile("(?<=[。！？…])")
_SENT_TAIL = "。！？…"


def resolve_stop_tail_ids(bundle, tail: str = _SENT_TAIL) -> set[int]:
    """句末标点 → token id，**逐个自证**：必须编成恰好 1 个 id、且解回来是同一个字符。

    ⚠️ 有一个对不上就抛，**不许跳过它继续跑**：跳过等于悄悄换了一套停止规则，
    而读数上完全看不出来。同类事故本轮栽过四次，其中一次正是**位置编号差一个 offset**
    （见 `docs/runbook-pilot.md` §7.10）—— 差 1 看起来像发现，其实是编号约定错了。
    """
    ids: set[int] = set()
    for ch in tail:
        enc = bundle.encode(ch)
        if len(enc) != 1:
            raise SystemExit(f"句末标点 {ch!r} 编成了 {len(enc)} 个 id，停止规则无法定义")
        back = bundle.decode(list(enc))
        if back != ch:
            raise SystemExit(f"句末标点 {ch!r} → id {enc[0]} → 解回 {back!r}，对不上")
        ids.add(int(enc[0]))
    if len(ids) != len(set(tail)):
        raise SystemExit(f"句末标点里有两个字符映射到同一个 id：{sorted(ids)}")
    return ids


def decode_blocked(model, ids: list[int], n_tokens: int, *, temperature: float,
                   top_p: float | None, greedy: bool, block: int, device: str,
                   eos_id: int | None = None,
                   stop_tail_ids: set[int] | None = None,
                   ) -> tuple[list[int], int, int, str]:
    """自己的解码循环：**硬禁** ``block``-gram、可选**遇 EOS 即停**、可选**遇句末标点即停**。

    返回 ``(token 列表, 被禁次数, 停止位置, 停止原因)``；停止位置 ``-1`` = 写满预算没触发，
    停止原因是 ``"eos"`` / ``"tail"``（句末标点，**该字符已收进输出**）/ ``"full"``。
    ⚠️ 停止位置从 **1** 起算 —— **``1`` 就是「一开口就停」**，那是最致命的失败模式
    （``bare_cal`` 好看而实际什么都没说），**只有这个分布能识别它**。

    ``stop_tail_ids`` 用的是**与判据同一个句末标点集合**（``_SENT_TAIL``）：
    换个集合来停，就等于用一把尺子量、拿另一把尺子停，比出来的东西没有意义。

    ⚠️ 不动 ``research/sample.py`` 的 ``decode_loop`` —— 那是训练/论文路径的工具。
    ⚠️ 全部候选都被禁时回退到未屏蔽的 logits，否则全是 ``-inf`` 会 argmax 出噪声 token。
    """
    import torch

    x = torch.tensor([ids], dtype=torch.long, device=device)
    out: list[int] = []
    banned_n = 0
    past = None
    with torch.no_grad():
        for _ in range(n_tokens):
            logits, past = model(x if past is None else x[:, -1:], past)
            lg = logits[:, -1, :].float()
            if block and len(out) >= block:
                bad = _banned(out, block)
                if bad:
                    keep = lg.clone()
                    keep[0, torch.tensor(sorted(bad), device=lg.device)] = float("-inf")
                    if not bool(torch.isinf(keep).all()):
                        lg = keep
                        banned_n += 1
            if greedy:
                nxt = lg.argmax(dim=-1, keepdim=True)
            else:
                lg = lg / max(1e-6, temperature)
                if top_p is not None and 0.0 < top_p < 1.0:
                    srt, idx = torch.sort(lg, descending=True, dim=-1)
                    cum = torch.cumsum(torch.softmax(srt, dim=-1), dim=-1)
                    drop = cum > top_p
                    drop[..., 1:] = drop[..., :-1].clone()
                    drop[..., 0] = False
                    lg = lg.masked_fill(
                        torch.zeros_like(lg, dtype=torch.bool).scatter(1, idx, drop),
                        float("-inf"))
                nxt = torch.multinomial(torch.softmax(lg, dim=-1), num_samples=1)
            tok = int(nxt.item())
            if eos_id is not None and tok == eos_id:
                return out, banned_n, len(out) + 1, "eos"
            out.append(tok)
            x = torch.cat([x, nxt], dim=1)
            if stop_tail_ids and tok in stop_tail_ids:
                # ⚠️ 句末标点**是正文的一部分**，要先收进输出再停 —— 与 EOS 不同，
                #    EOS 只是个哨兵，不进正文（`EosBundle.decode` 会丢掉它）。
                return out, banned_n, len(out), "tail"
            if x.size(1) > model.config.block_size:
                x, past = x[:, -model.config.block_size:], None
    return out, banned_n, -1, "full"


def _banned(out: list[int], n: int) -> set[int]:
    """``out`` 末尾 ``n-1`` 个 token 之后**曾经出现过**的那些 token。"""
    if len(out) < n:
        return set()
    tail = tuple(out[-(n - 1):]) if n > 1 else ()
    bad: set[int] = set()
    for i in range(len(out) - n + 1):
        if (tuple(out[i:i + n - 1]) if n > 1 else ()) == tail:
            bad.add(out[i + n - 1])
    return bad


def max_ngram_repeat(text: str, n: int) -> int:
    """``text`` 里任何 ``n`` 字子串出现的最大次数（``n`` 大于长度时为 0）。"""
    grams = [text[i:i + n] for i in range(max(0, len(text) - n + 1))]
    return max(collections.Counter(grams).values(), default=0)


def distinct_ratio(text: str, n: int) -> float:
    """不同 ``n`` 字子串占比（越高越不重复）。太短时返回 1.0（无信息）。"""
    grams = [text[i:i + n] for i in range(max(0, len(text) - n + 1))]
    if not grams:
        return 1.0
    return len(set(grams)) / len(grams)


def calib_text(notes_dir: str, stories_dir: str) -> str:
    """校准基线用的**真实文本**：与该臂训练语料**同源**（笔记 + 叙事，**不用 wiki**）。

    ⚠️ 它只用来算「真实中文在这个长度上有多重复」这个**分布统计**，
    不参与训练、也不进模型 —— 所以用同一份语料是正当的，不是泄漏。
    """
    parts: list[str] = []
    for note in NP.load_notes(notes_dir):
        if note.name in SN.HELDOUT_NOTES:
            parts.append(note.prose)
    for p in sorted(pathlib.Path(stories_dir).glob("story-*/*.txt")):
        parts.append(p.read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(parts)


def corpus_sentences(text: str, *, lo: int = 12, hi: int = 120) -> list[str]:
    """把真实语料切成句子 —— **基线与控制检验都用句子，不用任意字符窗口**。

    ⚠️ 为什么不能用任意窗口：随机窗口会横跨句号、也会截到拉丁文与代码，于是
    「汉字占比 ≥50%」这类**长度无关的绝对条件**会把真实文本大批判掉 ——
    实测用窗口时控制检验只有 **75%**，而失败原因全是绝对条件、不是校准条件；
    换成真实句子（200 窗口/长度）后回到 **95% 量级**。拿「真实句子 vs 生成句子」
    比才是同一个量。
    """
    out = []
    for sent in re.split(r"(?<=[。！？…])", re.sub(r"\s+", "", text)):
        s = sent.strip()
        if lo <= len(s) <= hi:
            out.append(s)
    return out


def calibrate(text: str, lengths, *, n: int = 300, seed: int = 0) -> dict:
    """对每个长度 ``L``：取 ``n`` 个**同长度真实窗口**，算基线阈值。

    返回 ``{L: {"p95_max2":, "p5_distinct2":, "n":}}`` —— 判生成的样本时，
    要求它的 ``max-2gram`` **不超过**真实文本的 95 分位，且 ``distinct-2``
    **不低于** 5 分位。**阈值由语料自己定，不由人拍脑袋定**（绝对常数做不到：
    实测 28 字时 95 分位 = 3、77 字时 = 5）。
    """
    import random

    rng = random.Random(seed)
    by_len: dict[int, list[str]] = collections.defaultdict(list)
    for s in corpus_sentences(text):
        by_len[len(s)].append(s)
    lens_all = sorted(by_len)
    out: dict[int, dict] = {}
    for L in sorted(set(lengths)):
        pool = [s for k in lens_all if abs(k - L) <= 2 for s in by_len[k]]
        wins = rng.sample(pool, min(n, len(pool))) if len(pool) >= 20 else []
        if not wins:
            out[L] = {"p95_max2": 10 ** 6, "p5_distinct2": 0.0, "n": 0}
            continue
        m2 = sorted(max_ngram_repeat(w, 2) for w in wins)
        d2 = sorted(distinct_ratio(w, 2) for w in wins)
        out[L] = {"p95_max2": m2[min(len(m2) - 1, int(0.95 * len(m2)))],
                  "p5_distinct2": d2[max(0, int(0.05 * len(d2)) - 1)], "n": len(wins)}
    return out


def judge_calibrated(sentence: str, calib: dict) -> tuple[bool, str]:
    """**校准判据**（四条件合取）。绝对阈值只留「长度无关」的那三条。

    1. 汉字 ≥ 12；2. 以句末标点收尾；3. 汉字占比 ≥ 50%；
    4. **不比重同长度真实文本更重复**（``max-2gram ≤ 真实95分位`` 且
       ``distinct-2 ≥ 真实5分位``）。
    """
    t = sentence.strip()
    if len(re.findall(r"[\u4e00-\u9fff]", t)) < 12:
        return False, "汉字 <12"
    if not t or t[-1] not in _SENT_TAIL:
        return False, "未以句末标点收尾"
    if len(t) and len(re.findall(r"[\u4e00-\u9fff]", t)) / len(t) < 0.5:
        return False, "汉字占比 <50%"
    c = calib.get(len(t))
    if not c:
        near = [k for k in calib if abs(k - len(t)) <= 2]
        c = calib[near[0]] if near else None
    if not c or not c["n"]:
        return False, "无同长度基线"
    if max_ngram_repeat(t, 2) > c["p95_max2"]:
        return False, f"比真实更重复（max-2gram {max_ngram_repeat(t, 2)} > {c['p95_max2']}）"
    if distinct_ratio(t, 2) < c["p5_distinct2"]:
        return False, "distinct-2 低于真实 5 分位"
    return True, ""


def control_pass_rate(calib: dict, text: str, *, n: int = 500,
                      seed: int = 1) -> dict:
    """**尺子的体检报告**：让**真实文本自己**跑这套判据，通过率应 ≈95%。

    ⚠️ 任何拿绝对数字判「生成质量」的指标，都必须先在真实文本上跑一遍 ——
    **真实文本自己通不过的判据不是判据**。缺了这一条就等于没有校准。
    """
    import random

    rng = random.Random(seed)
    sents = corpus_sentences(text)
    rng.shuffle(sents)
    sents = sents[:n]
    # ① 全套判据：真实句子里有多少能过 —— **会低**，因为「≥12 汉字」这条
    #    比「随便一句真实句子」更严（叙事语料里 14% 的真实句子短于 12 汉字）。
    full_ok, full_tot = 0, 0
    full_reasons: collections.Counter = collections.Counter()
    for w in sents:
        good, why = judge_calibrated(w, calib)
        full_tot += 1
        full_ok += int(good)
        if not good:
            full_reasons[why.split("（")[0]] += 1
    # ② **只测校准**：先在真实句子上应用绝对条件（1–3），剩下的里面看校准那一条
    #    拒了多少 —— 这才是「阈值是不是从语料自己来的」的体检。
    cal_ok, cal_tot, cal_bad = 0, 0, []
    for w in sents:
        if len(re.findall(r"[\u4e00-\u9fff]", w)) < 12 or w[-1] not in _SENT_TAIL:
            continue
        if len(re.findall(r"[\u4e00-\u9fff]", w)) / len(w) < 0.5:
            continue
        cal_tot += 1
        good, why = judge_calibrated(w, calib)
        cal_ok += int(good)
        if not good:
            cal_bad.append({"sentence": w, "reason": why})
    return {"n": full_tot, "passed": full_ok,
            "pass_rate": round(full_ok / full_tot, 4) if full_tot else float("nan"),
            "reject_reasons": dict(full_reasons.most_common()),
            "full_note": "① 全套判据：低是**预期内**的 —— 「≥12 汉字」比任意真实句子更严",
            "calibration_only_n": cal_tot, "calibration_only_passed": cal_ok,
            "calibration_only_rate": round(cal_ok / cal_tot, 4) if cal_tot else float("nan"),
            "calibration_only_rejects": cal_bad[:8],
            "target": 0.95,
            "note": "② 那一档才是尺子的体检报告：**阈值取自语料自己**，真实句子应 ≈95% 通过"}


def judge(sentence: str, variant: str) -> tuple[bool, str]:
    """成句判据的第 ``variant`` 档；返回 ``(是否成句, 否决理由)``。"""
    if not SC.is_complete_sentence(sentence):
        return False, "v1: 不足 12 汉字 / 未以句末标点收尾 / 有 ≥3 字重复"
    if variant == "v1":
        return True, ""
    if max_ngram_repeat(sentence, 2) >= 3:
        return False, "v2: 某个 2-gram 出现 ≥3 次"
    if variant == "v2":
        return True, ""
    if len(sentence) and len(re.findall(r"[\u4e00-\u9fff]", sentence)) / len(sentence) < 0.6:
        return False, "v3: 汉字占比 <60%"
    return True, ""


def split_first_sentence(text: str) -> str:
    """输出的第一句（含句末标点）；一句都切不出来时返回整段。"""
    t = text.strip()
    parts = [p for p in _SENT_SPLIT.split(t) if p.strip()]
    return parts[0].strip() if parts else t


def score_output(text: str, calib: dict | None = None) -> dict:
    """一条输出 → 三档绝对尺子 + **校准尺子**下的三个判据 + 原始量。"""
    t = text.strip()
    first = split_first_sentence(t)
    sents = [p for p in _SENT_SPLIT.split(t) if p.strip()]
    out = {
        "chars": len(t),
        "first_sentence": first,
        "first_sentence_cjk": len(re.findall(r"[\u4e00-\u9fff]", first)),
        "repeated": PT.has_repetition(t),
        "punct_only": (len(set(t)) == 1 and t[:1] in _SENT_TAIL) if t else False,
    }
    for v in CRITERIA:
        out[f"first_ok_{v}"] = judge(first, v)[0]
        out[f"any_ok_{v}"] = any(judge(p, v)[0] for p in sents)
        out[f"bare_ok_{v}"] = judge(t, v)[0]
    out["reject_reason"] = judge(first, "v3")[1]
    if calib is not None:
        out["first_ok_cal"] = judge_calibrated(first, calib)[0]
        out["any_ok_cal"] = any(judge_calibrated(p, calib)[0] for p in sents)
        out["bare_ok_cal"] = judge_calibrated(t, calib)[0]
        out["cal_reason"] = judge_calibrated(first, calib)[1]
    return out


def eval_prefixes(notes_dir, cont_data_path, *, k: int = 12, seed: int = 20261007,
                  min_prefix: int = 60, max_prefix: int = 200) -> dict:
    """评测前缀：取自**整篇留出**的笔记，并机械核对与训练数据零重叠。"""
    import random

    rng = random.Random(seed)
    train = json.loads(pathlib.Path(cont_data_path).read_text(encoding="utf-8"))
    train_sh: set[str] = set()
    for x in train["sft"]:
        train_sh |= SN.shingles(SN.normalise(x["prompt"]) + SN.normalise(x["answer"]), 12)
    out, hits = [], 0
    for note in NP.load_notes(notes_dir):
        if note.name not in SN.HELDOUT_NOTES:
            continue
        sents = [s for s in SN.split_sentences(note.prose) if s.strip()]
        rng.shuffle(sents)
        for i, _s in enumerate(sents):
            if len(out) >= k:
                break
            prefix = "".join(sents[max(0, i - 3):i])[-max_prefix:]
            if len(prefix) < min_prefix:
                continue
            if SN.shingles(SN.normalise(prefix), 12) & train_sh:
                hits += 1
                continue
            out.append({"family": "续写（留出笔记）", "source": note.name, "prefix": prefix,
                        "prompt": SC.CONT_TEMPLATES[0].format(prefix=prefix)})
    return {"prompts": out[:k], "train_shingles": len(train_sh),
            "rejected_by_overlap": hits, "n": len(out[:k])}


def measure(model, bundle, prompts: list[dict], *, n_tokens: int, device: str,
            calib: dict | None = None, seed: int | None = 20261007,
            eos_id: int | None = None,
            stop_tail_ids: set[int] | None = None) -> list[dict]:
    """每条题面 × 四个解码档跑一遍，记**原始输出**、全部判据、**停止位置与停止原因**。

    ⚠️ **`seed` 不许传 None**：`t0.3`/`t0.8` 两档走 `torch.multinomial`，吃全局 RNG，
    不播种时同权重同题面的成句率能差 **0.0～0.50**（实测最坏 0.3333~0.8333），
    而 `greedy`/`greedy_block3` 两档是 argmax、**天然确定**。
    `seed=None` 只为复刻修复前的坏路径（`--unseeded`），**绝不作正式读数**。
    完整实测表、与「训练侧同 seed 也非逐位复现」的区别：见 `docs/runbook-pilot.md` §7.8。
    """
    import torch

    rows = []
    for p in prompts:
        for mode in MODES:
            if seed is not None:
                torch.manual_seed(seed)
            ids = bundle.encode(p["prompt"])
            budget = max(1, model.config.block_size - n_tokens)
            ids = ids[-budget:]
            toks, banned, stop, kind = decode_blocked(
                model, ids, n_tokens, temperature=mode["temperature"],
                top_p=mode["top_p"], greedy=mode["greedy"], block=mode["block"],
                device=device, eos_id=eos_id, stop_tail_ids=stop_tail_ids)
            text = bundle.decode(toks)
            rows.append({"family": p["family"], "source": p.get("source", ""),
                         "mode": mode["name"], "block": mode["block"],
                         "banned_steps": banned, "stop_pos": stop, "stop_kind": kind,
                         # ⚠️ 生成**正文**里的 token 数（EOS 不进正文）。它是停止位置编号的
                         #    **自证物**：`tail` 应等于 stop_pos、`eos` 应等于 stop_pos-1。
                         #    没有它就只能在脑子里对编号 —— 本轮已经栽过一次差一个 offset。
                         "n_gen_tokens": len(toks),
                         "prompt": p["prompt"],
                         "generated": text, **score_output(text, calib)})
    return rows


def false_kills(rows: list[dict], *, limit: int = 40) -> list[dict]:
    """被 v2/v3 判掉、而 v1 判过的原文 —— **不贴出来，读者会以为模型变差了**。"""
    out = []
    for r in rows:
        if r["first_ok_v1"] and not r["first_ok_v3"]:
            out.append({"mode": r["mode"], "family": r["family"],
                        "first_sentence": r["first_sentence"],
                        "reason": r["reject_reason"]})
        if len(out) >= limit:
            break
    return out


def summarise(rows: list[dict]) -> dict:
    """按（家族 × 解码档）汇总成句率，**三档尺子并报**。数字全部由这里算出。"""
    out: dict[str, dict] = {}
    for key in sorted({(r["family"], r["mode"]) for r in rows}):
        fam, mode = key
        rs = [r for r in rows if r["family"] == fam and r["mode"] == mode]
        n = len(rs)
        cell = {"family": fam, "mode": mode, "n": n,
                "mean_chars": round(sum(r["chars"] for r in rs) / n, 1),
                "mean_first_sentence_cjk": round(
                    sum(r["first_sentence_cjk"] for r in rs) / n, 1),
                "repeated": round(sum(r["repeated"] for r in rs) / n, 4),
                "banned_steps_mean": round(sum(r["banned_steps"] for r in rs) / n, 2)}
        for v in CRITERIA:
            cell[f"sentence_rate_{v}"] = round(
                sum(r[f"any_ok_{v}"] for r in rs) / n, 4)
            cell[f"first_sentence_rate_{v}"] = round(
                sum(r[f"first_ok_{v}"] for r in rs) / n, 4)
            cell[f"bare_sentence_rate_{v}"] = round(
                sum(r[f"bare_ok_{v}"] for r in rs) / n, 4)
        if "stop_pos" in rs[0]:
            cell["stop"] = SE.stop_position_stats(rs)
            cell["stop_kinds"] = dict(collections.Counter(
                r.get("stop_kind", "full") for r in rs))
        if "any_ok_cal" in rs[0]:
            cell["sentence_rate_cal"] = round(sum(r["any_ok_cal"] for r in rs) / n, 4)
            cell["first_sentence_rate_cal"] = round(
                sum(r["first_ok_cal"] for r in rs) / n, 4)
            cell["bare_sentence_rate_cal"] = round(
                sum(r["bare_ok_cal"] for r in rs) / n, 4)
            cell["cal_reject_reasons"] = dict(collections.Counter(
                r["cal_reason"] for r in rs if not r["first_ok_cal"]).most_common())
        out[f"{fam}|{mode}"] = cell
    return out


def _with_dialogue(measure_fn, model, bundle, prompts, args, name, calib=None):
    """对话题面套 ``问：…\\n答：`` 模板；续写题面直接用（与训练同一模板）。"""
    cont = [p for p in prompts if not p["family"].startswith("对话")]
    dia = [{"family": p["family"], "source": "",
            "prompt": "问：{q}\n答：".format(q=p["prefix"])}
           for p in prompts if p["family"].startswith("对话")]
    eos = getattr(args, "eos_id", None)
    gen_seed = getattr(args, "seed_for_measure", args.seed)
    tail = getattr(args, "stop_tail_ids", None)
    rows = measure_fn(model, bundle, cont, n_tokens=args.n_tokens, device=args.device,
                      calib=calib, seed=gen_seed, eos_id=eos, stop_tail_ids=tail)
    rows += measure_fn(model, bundle, dia, n_tokens=args.n_tokens, device=args.device,
                       calib=calib, seed=gen_seed, eos_id=eos, stop_tail_ids=tail)
    return rows


def _cmd_run(args) -> int:
    import torch

    from research.qualitative import resolve_checkpoint
    from research.sample import resolve_tokenizer

    pre = eval_prefixes(args.notes, args.cont_data, k=args.n_prefix, seed=args.seed)
    prompts = list(pre["prompts"])
    for q in SB.DEMO_QUESTIONS:
        prompts.append({"family": "对话（问/答模板）", "source": "", "prefix": q})
    if not prompts:
        raise SystemExit("没有评测题面（检查 --notes/--cont-data）")
    res = {"cont_data": str(args.cont_data), "n_tokens": args.n_tokens,
           # ⚠️ 口径必须**出现在产物里**：换一个句末标点集合就换一批数，读产物的人
           #    不该去翻源码才知道这批用的是哪条规则、哪个集合。
           "stop_rule": "eos_then_tail" if getattr(args, "stop_tail", False) else "eos_only",
           "stop_tail_chars": _SENT_TAIL if getattr(args, "stop_tail", False) else None,
           "seed_for_measure": getattr(args, "seed_for_measure", args.seed),
           "eos_id": getattr(args, "eos_id", None),
           "prompt_audit": {k: v for k, v in pre.items() if k != "prompts"},
           "n_prompts": len(prompts), "modes": [dict(m) for m in MODES],
           "criteria": list(CRITERIA) + ["cal"], "stages": {}}
    # 校准基线：**与该臂训练语料同源**的真实文本（笔记 + 叙事，不用 wiki）。
    body_text = calib_text(args.notes, args.stories)
    calib = calibrate(body_text, LENGTHS, n=args.calib_windows, seed=args.seed)
    res["calibration"] = {"source": f"{args.notes} + {args.stories}",
                          "windows_per_length": args.calib_windows,
                          "thresholds": {str(k): v for k, v in sorted(calib.items())}}
    # ⭐ 尺子的体检报告：真实文本自己跑这套判据，通过率应 ≈95%。
    res["calibration"]["control"] = control_pass_rate(calib, body_text, n=500,
                                                      seed=args.seed + 1)
    print(f"  校准控制检验（真实文本自测）："
          f"{res['calibration']['control']['passed']}/{res['calibration']['control']['n']}"
          f" = {res['calibration']['control']['pass_rate']:.3f}（靶 95%）", flush=True)
    for spec in args.stage:
        name, _, path = spec.partition("=")
        ck = resolve_checkpoint(path)
        if ck is None:
            raise SystemExit(f"找不到 checkpoint：{path}")
        model, meta = PT.load_ckpt(ck, args.device)
        model.eval()
        bundle = resolve_tokenizer(meta)
        # 句末标点停止规则：**每档各自解析一次**，解析不出就当场抛（不静默降级）。
        args.stop_tail_ids = (resolve_stop_tail_ids(bundle) if args.stop_tail else None)
        if args.stop_tail_ids is not None:
            print(f"  [{name}] 句末标点停止：{sorted(args.stop_tail_ids)}", flush=True)
        print(f"  [{name}] {ck.name}", flush=True)
        rows = _with_dialogue(measure, model, bundle, prompts, args, name, calib)
        res["stages"][name] = {"checkpoint": str(ck), "rows": rows,
                               "summary": summarise(rows),
                               "stop_tail_ids": (sorted(args.stop_tail_ids)
                                                 if args.stop_tail_ids else None),
                               "false_kills": false_kills(rows)}
        for k, v in res["stages"][name]["summary"].items():
            print(f"    {k:<26} v1 {v['sentence_rate_v1']:.4f} "
                  f"v3 {v['sentence_rate_v3']:.4f} "
                  f"**cal {v.get('sentence_rate_cal', float('nan')):.4f}**", flush=True)
        del model
        if str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()
    out = pathlib.Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8",
                   newline="\n")
    print(f"  → {out}")
    return 0


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="会说话的机械验收（四档解码 × 三档判据）")
    p.add_argument("--stage", action="append", required=True, help="name=/path/to.pt")
    p.add_argument("--cont-data", required=True, help="训练用的续写数据（算零重叠用）")
    p.add_argument("--notes", required=True, help="笔记目录（留出笔记 + 校准基线）")
    p.add_argument("--stories", default="/root/autodl-tmp/cpt-task/cpt-mix-raw",
                   help="叙事语料目录（校准基线的另一半：与训练语料同源）")
    p.add_argument("--eos-id", type=int, default=None,
                   help="给了就遇该 id 即停，并记录停止位置（-1 = 写满预算）")
    p.add_argument("--stop-tail", action="store_true",
                   help="遇句末标点（。！？…）也停 —— 不训练、不改权重，只改采样器；"
                        "对没有 EOS 的臂它就是「停在第一个句号」")
    p.add_argument("--calib-windows", type=int, default=300,
                   help="每个长度取多少个真实窗口算基线分位")
    p.add_argument("--n-prefix", type=int, default=12)
    p.add_argument("--n-tokens", type=int, default=48)
    p.add_argument("--seed", type=int, default=20261007)
    p.add_argument("--unseeded", action="store_true",
                   help="复刻修复前的坏路径：生成不播种（只为量化离散度，绝不作正式读数）")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-json", required=True)
    args = p.parse_args()
    # ⚠️ **题面选取与校准基线的种子照旧**（换了就不是同一套题）；只把**生成**的种子放掉。
    args.seed_for_measure = None if args.unseeded else args.seed
    args.stop_tail_ids = None
    if args.unseeded:
        print("⚠️ --unseeded：生成不播种，读数不可复现，只用于量化离散度。", flush=True)
    return _cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
