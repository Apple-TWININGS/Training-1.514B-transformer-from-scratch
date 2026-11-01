"""后训练的数据构造：机械、可测、不依赖任何外部标注。

三个阶段各要一种数据，全部从**纯文本**现场造出来：

======================  ==========================================================
阶段                     数据
======================  ==========================================================
继续预训练（CPT）        不需要新格式 —— 直接喂另一份语料（这里用 8 域混合）
SFT                      指令-回答对；模板化，答案**逐字来自原文**
DPO                      同一 prompt 下的 (chosen, rejected)，rejected **流畅但错**
======================  ==========================================================

三条设计原则（都是为了「结论不来自数据造假」）：

1. **答案必须是原文里的连续片段。** 挖空 → 让模型补 → 与原文**逐字**比对。这样一来
   准确率是机械可判的，不需要人来评分，也不会因为「换个说法也算对」而变成印象分。
2. **rejected 必须流畅。** 用**另一条样本的真实答案**（同长度档）当 rejected，而不是
   随机字符或重复串。否则 DPO 学到的只是「别吐乱码」这种表层线索，而我们想量的是
   「它能不能学会偏好的**内容**」—— 那才是「DPO 不给知识」这个主张要面对的检验。
3. **训练集与评测集来自不同文本。** 评测用的留出集从 val 分片解出来（本项目已有），
   造训练数据只能用 train 文本。混了就等于把答案抄进训练集，而准确率会漂亮地虚高 ——
   这类错误在本项目里属于「看起来最像成功的失败」。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402

#: 填空用的占位符。它是**单个字符**，且刻意选一个语料里几乎不出现的符号 ——
#: 用 ``____`` 之类会与正文里的破折号/下划线混淆，而模糊的边界会让「逐字比对」
#: 变得不可信（到底比到哪一位？）。
BLANK = "▢"

#: 句子结束标点：答案片段**以它收尾**，边界才清晰。
_SENT_END = "。！？…；\n"

#: 允许的**答案起点**前一个字符集合（含句读与常见收尾括号）。
#: 为什么起点也要挑：只在末尾对齐时，挖出来可能是 ``IP=PS▢`` → 答案 ``SPACE。``，
#: 这种题目「对」与「错」的边界本身就不清楚，而准确率全靠逐字比对。
_BOUNDARY = "。！？…；：，、\n）】」』”’"

#: SFT 的模板。多条模板是为了避免模型只学会「某一个固定前缀」——
#: 那样格式合规率会很好看，但它学的是模板而不是「回答」这件事。
_SFT_TEMPLATES = (
    "请补全下面这句话。\n{body}\n答：{answer}",
    "根据上文填空：\n{body}\n答案：{answer}",
    "填空：{body}\n{answer}",
)


def chunk_documents(text: str, min_chars: int = 40, max_chars: int = 400) -> list[str]:
    """把长文本切成语义上自洽的片段（优先按空行，其次按句末标点）。

    为什么不能直接按固定字符数切：挖空的答案要**逐字**比对，而片段被从中间切断时，
    答案可能跨越断点 —— 补出来的东西与「原文那一段」对不上，准确率就成了噪声。
    """
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            if len(para) >= min_chars:
                out.append(para)
            continue
        # 长段落：按句末标点攒到 max_chars 就切一刀，不在句中断
        buf = ""
        for piece in re.split(f"(?<=[{_SENT_END}])", para):
            if not piece:
                continue
            if len(buf) + len(piece) > max_chars and len(buf) >= min_chars:
                out.append(buf.strip())
                buf = piece
            else:
                buf += piece
        if len(buf.strip()) >= min_chars:
            out.append(buf.strip())
    return out


def make_cloze(text: str, rng: random.Random, *, answer_chars: int = 6,
               min_prompt_chars: int = 12, require_sentence_end: bool = True) -> dict | None:
    """从一段文本造一条填空：挖掉**连续**的一段，答案是它自己。

    边界规则（两条都满足才出题）：
      * **起点**落在自然边界之后（句读/换行/收尾括号）—— 否则会挖出 ``IP=PS▢``
        这种「对错边界都不清楚」的题目，而准确率完全靠逐字比对；
      * **末尾**推到最近的句末标点（且不超过 ``3×answer_chars``）—— 答案是一个
        完整的语言单位，不是被随机切断的字符串。

    Returns:
        ``{"prompt": 带 ▢ 的文本, "answer": 被挖掉的那一段, "prefix": 挖空前的文本}``，
        或 ``None``（这一片段不适合出题：太短、或找不到干净边界）。
    """
    body = text.strip()
    if len(body) < min_prompt_chars + answer_chars:
        return None

    starts = [i for i in range(1, len(body) - answer_chars)
              if body[i - 1] in _BOUNDARY and i >= min_prompt_chars]
    if not starts:
        return None
    rng.shuffle(starts)
    for start in starts:
        end = min(start + answer_chars, len(body))
        if require_sentence_end:
            cands = [p for ch in _SENT_END if (p := body.find(ch, end)) >= 0]
            if not cands:
                continue
            nxt = min(cands)
            if nxt - start > answer_chars * 3:
                continue
            end = nxt + 1
        answer = body[start:end]
        if not answer or BLANK in answer or len(answer) < 2:
            continue
        return {"prompt": body[:start] + BLANK + body[end:], "answer": answer,
                "prefix": body[:start]}
    return None


def build_cloze_set(text: str, n: int, seed: int = 0, *, answer_chars: int = 6,
                    min_prompt_chars: int = 12) -> list[dict]:
    """从一份文本里造 ``n`` 条填空（不足就是不足，**不重复凑数**）。"""
    rng = random.Random(seed)
    docs = chunk_documents(text)
    rng.shuffle(docs)
    out: list[dict] = []
    for d in docs:
        if len(out) >= n:
            break
        item = make_cloze(d, rng, answer_chars=answer_chars,
                          min_prompt_chars=min_prompt_chars)
        if item is not None:
            item["source"] = d[:40]
            out.append(item)
    return out


def to_sft(items: list[dict], seed: int = 0) -> list[dict]:
    """填空条目 → SFT 训练对（``prompt`` 是要算 loss 之外的部分，``answer`` 是目标）。"""
    rng = random.Random(seed)
    out = []
    for it in items:
        body = it["prompt"]
        # 把占位符还原成自然语言里的「空」，模板才读得通
        body = body.replace(BLANK, "____")
        out.append({
            "prompt": rng.choice(_SFT_TEMPLATES).format(body=body, answer=""),
            "answer": it["answer"],
        })
    return out


def to_dpo(items: list[dict], seed: int = 0, *, length_tolerance: int = 3) -> list[dict]:
    """填空条目 → 偏好对：chosen 是真答案，rejected 是**另一条样本的真答案**。

    ⚠️ rejected 必须流畅且长度相近。用乱码当 rejected 的话，DPO 只需要学会
    「别吐乱码」—— 那个信号与「事实对不对」无关，而我们正是要量后者。
    长度相近则挡掉「挑句子长的」这种捷径。

    候选不够时**退而取最接近的一档**，而不是丢掉这一条：丢多了会把
    「事实正确 vs 流畅错误」这个对比偷偷变成「短答案 vs 长答案」那一小撮样本。
    长度差记在 ``len_gap`` 里，好让分析时能看出用了多少条「不完美配对」。

    ⚠️ **答案字符串相同的候选必须排除。** 语料里同一句话反复出现时（本项目的语料就是
    重复的维基条目），退路很容易挑到一个**逐字相同**的 rejected —— 那一对的偏好信号
    是零，而 DPO 会拿它去推「区分两个一样的字符串」，纯噪声。实测：测试就是这么抓到的。
    """
    rng = random.Random(seed)
    pairs = []
    for i, it in enumerate(items):
        ans = it["answer"]
        others = [j for j in range(len(items)) if j != i and items[j]["answer"] != ans]
        if not others:
            continue
        close = [j for j in others
                 if abs(len(items[j]["answer"]) - len(ans)) <= length_tolerance]
        pool = close or sorted(others, key=lambda j: abs(len(items[j]["answer"])
                                                         - len(ans)))[:3]
        j = rng.choice(pool)
        pairs.append({
            "prompt": it["prompt"].replace(BLANK, "____"),
            "chosen": ans,
            "rejected": items[j]["answer"],
            "len_gap": abs(len(items[j]["answer"]) - len(ans)),
        })
    return pairs


def build_qa_pairs(text: str, n: int, seed: int = 0) -> list[dict]:
    """从维基正文里**机械挖出**问答对 —— 让「对话」这件事有训练数据。

    为什么需要它：填空那套 SFT 数据教出来的是「补全」，不是「回答」。要让它学会
    「问：… 答：…」这个壳，训练数据里就必须真的有问答对。这里不请人写，而是
    利用维基正文自带的两种结构：

    * **日期 → 事件**：``7月31日`` 那一行后面的叙述就是「这一天发生了什么」的答案；
    * **小标题 → 首句**：标题行之后的第一句通常是它的定义。

    两种都是**逐字摘取**，不需要任何外部知识库，也不会把我们的判断混进答案。
    """
    rng = random.Random(seed)
    lines = [ln.strip() for ln in text.split("\n")]
    date_q = re.compile(r"^(\d{1,2}月\d{1,2}日|(1[0-9]{3}|20[0-9]{2})年)")
    out: list[dict] = []

    for i, ln in enumerate(lines[:-1]):
        if len(out) >= n:
            break
        nxt = lines[i + 1]
        if not (10 <= len(nxt) <= 160):
            continue
        m = date_q.match(ln)
        if m:
            out.append({"prompt": f"问：{ln}发生了什么？\n答：", "answer": nxt + "。"})
            continue
        # 小标题 → 首句：短行（≤14 字）且不以句末标点收尾，下一行是像样的句子
        if 2 <= len(ln) <= 14 and ln[-1] not in _SENT_END and len(nxt) >= 12:
            out.append({"prompt": f"问：{ln}是什么？\n答：", "answer": nxt + "。"})
    rng.shuffle(out)
    return out[:n]


def to_multiple_choice(items: list[dict], n_distractors: int = 3,
                       seed: int = 0) -> list[dict]:
    """填空条目 → **多项选择**：真答案 + ``n_distractors`` 个同语料干扰项。

    为什么要有这个（这是「尺子」本身的问题）
    ----------------------------------------
    生成式填空（挖 6 个字、要求逐字复现）在 110M 模型上**分辨力为零**：基座就已经
    在 0.00 的地板上，于是「知识没涨」这个结论只能读作「**没测到涨**」。
    判别式提问对弱模型友好得多 —— 它只要求「选对」，不要求「写对」。

    干扰项取自**另一条样本的真答案**（与 DPO 的 rejected 同一套做法）：它们是真实
    语料里的句子，因此流畅、长度相近、主题相邻 —— 用随机字符串当干扰项的话，
    模型只要会分辨「像不像中文」就能得分，而那与知识无关。

    Returns:
        每个条目加 ``candidates``（已打乱的候选列表）与 ``correct_index``。
        答案不在候选里、或找不到足够的同长度干扰项时**丢弃该条目**（不凑数）。
    """
    rng = random.Random(seed)
    out: list[dict] = []
    for i, it in enumerate(items):
        gold = it["answer"]
        others = [o["answer"] for j, o in enumerate(items)
                  if j != i and o["answer"] != gold]
        if len(others) < n_distractors:
            continue
        # 优先取长度最接近的（挡住「挑最长/最短」这条捷径），再在其中随机
        others.sort(key=lambda a: abs(len(a) - len(gold)))
        pool = others[: max(n_distractors * 4, n_distractors)]
        picks = rng.sample(pool, n_distractors)
        cands = picks + [gold]
        rng.shuffle(cands)
        out.append({**it, "candidates": cands, "correct_index": cands.index(gold)})
    return out


def _cmd_build(args: argparse.Namespace) -> int:
    text = pathlib.Path(args.text).read_text(encoding="utf-8", errors="ignore")
    items = build_cloze_set(text, args.n, seed=args.seed)
    qa = build_qa_pairs(text, args.n, seed=args.seed)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # SFT 数据 = 填空式指令 + 真问答对。**两者都要**：只给填空，学出来的模型只会
    # 「补全」；只给问答，它在留出集填空上会答不上来（我们还想量知识）。
    sft = to_sft(items, args.seed) + [{"prompt": q["prompt"], "answer": q["answer"]}
                                      for q in qa]
    payload = {"cloze": items, "qa": qa, "sft": sft, "dpo": to_dpo(items, args.seed)}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  从 {len(text):,} 字造出：填空 {len(items)}、问答 {len(qa)}、"
          f"SFT {len(sft)}、DPO {len(payload['dpo'])} 对 → {out}")
    for it in items[:1]:
        print(f"  填空例：{it['prompt'][:56]!r} → {it['answer']!r}")
    for q in qa[:2]:
        print(f"  问答例：{q['prompt'][:28]!r} → {q['answer'][:40]!r}")
    return 0


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="后训练数据构造（填空 / SFT / DPO，全机械）")
    p.add_argument("build", nargs="?")
    p.add_argument("--text", required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    return _cmd_build(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
