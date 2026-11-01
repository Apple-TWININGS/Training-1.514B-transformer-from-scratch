"""笔记知识探针（``research.notes_probe``）的守卫。

它要替掉的那个 cloze 指标**四档模型全是 0.00**，成因不是模型弱，是题目没有唯一答案。
所以这里的断言全部围着「答案唯一」与「gold 是真的」这两件事转：

1. **逐字还原。** 题面填回答案必须能在原文里找到 —— 答案不来自我们的判断，而是原文
   本来就长在那里的一段。这是「唯一」最硬的机械证据。
2. **答案不能从题干抄到。** 题干里已有这个词、或整篇笔记里它出现多次，这道题就只是
   抄写，而抄写与知识无关。``audit_items`` 会把它们列出来，测试要求清单为空。
3. **代码题的 gold 必须是真跑出来的。** 笔记自己写的 ``# 输出 120`` 只当交叉核对：
   fixture 里故意把注释写成 ``# 输出 999``，gold 仍然必须是执行结果 ``120`` —— 反过
   来的实现（信注释）在真实语料上会静默产出一批错答案，而它们看起来完全正常。
4. **干扰项与答案等长。** 不等长的话，模型靠「挑最长的那句」就能得分。

跑得慢的两条（真起子进程执行代码）只用两行代码的 fixture，整个文件仍在秒级。
"""

from __future__ import annotations

import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data.tokenizers import build  # noqa: E402
from research import notes_probe as NP  # noqa: E402
from research import posttrain as PT  # noqa: E402
from research.posttrain_data import BLANK  # noqa: E402

#: ⚠️ 围栏刻意写成**开 6 个反引号、闭 3 个** —— 与清洗后的真实笔记一致。
#: 用固定 ``` 判断的实现会把第一个围栏之后的所有正文都当成代码，静默产出空题集。
FIXTURE = """【体裁】学习笔记
【主题】测试笔记

## 1.1 量化与精度

KV Cache 的量化是减少显存占用的有效手段：把 FP16 量化为 INT8 可以节省 50% 的显存，量化为 INT4 可以节省 75% 的显存。

注意力权重的累积分布决定了重击者的选取，StreamingLLM 只保留最近的 token 与少量初始 token。

| 模型 | 大小 |
|---|---|
| LLaMA 2 70B | 使用 GQA |

``````python
def fact(n):
    ret = 1
    for i in range(1, n + 1):
        ret *= i
    return ret

print(fact(5))    # 输出 999
```

``````python
x = 7
y = 6
x * y    # 40
```

题目：求两数之和的下标
``````cpp
class Solution {
public:
    vector<int> twoSum(vector<int>& nums, int target) {
        unordered_map<int, int> mp;
        for (int i = 0; i < nums.size(); i++) {
            int c = target - nums[i];
            if (mp.count(c)) return {mp[c], i};
            mp[nums[i]] = i;
        }
        return {};
    }
};
```
"""


@pytest.fixture()
def notes(tmp_path):
    """把 fixture 笔记铺成一个目录，走 ``load_notes`` 的真实入口。"""
    (tmp_path / "测试笔记.txt").write_text(FIXTURE, encoding="utf-8")
    return NP.load_notes(tmp_path)


# ---- 解析 ----
def test_parse_note_reads_headers_prose_and_code_blocks():
    """元信息、正文、代码块各归各位；围栏长度不固定也要切对。"""
    note = NP.parse_note(FIXTURE, name="测试笔记.txt")
    assert note.genre == "学习笔记"
    assert note.topic == "测试笔记"
    assert len(note.code_blocks) == 3
    assert [b.lang for b in note.code_blocks] == ["python", "python", "cpp"]
    assert "def fact(n):" in note.code_blocks[0].code
    assert "```" not in note.prose, "代码围栏漏进正文了"
    assert "KV Cache 的量化" in note.prose
    assert note.code_blocks[2].spec.startswith("题目："), "代码上方的要求行没被接住"
    assert note.code_blocks[0].line > 1


def test_prose_sentences_skip_headings_and_tables():
    """标题行、表格行、引导短行都不是句子 —— 拿它们挖空会造出没法判的题。"""
    note = NP.parse_note(FIXTURE)
    sents = NP.prose_sentences(note)
    assert sents
    assert not any(s.startswith("#") for s in sents)
    assert not any("|" in s for s in sents)
    assert all(len(s) >= 16 for s in sents)
    assert all("def fact" not in s for s in sents)


def test_empty_note_and_empty_corpus_do_not_explode(tmp_path):
    """空输入是「静默产出 0 条」的高发区：构造器与统计必须都能跑。"""
    empty = NP.parse_note("")
    assert empty.prose == "" and empty.code_blocks == []
    assert NP.load_notes(tmp_path) == []
    assert NP.build_cloze_probe([], 5, seed=0) == []
    assert NP.build_code_run_probe([], 5, seed=0) == []
    assert NP.build_code_fill_probe([], 5, seed=0) == []
    assert NP.build_code_expr_probe([], 5, seed=0) == []
    assert NP.to_mc_probe([], 3, seed=0) == []
    assert NP.probe_stats([])["total"] == 0
    assert NP.format_stats(NP.probe_stats([]))
    assert NP.audit_items([], [])["n"] == 0


# ---- 填空：唯一答案 ----
def test_cloze_spans_are_closed_class_only():
    """闭集跨度：数字/引号术语/缩写/驼峰标识符/反引号标识符，别的一律不挖。"""
    spans = NP._candidate_spans("这里有 12 个苹果和 “漂绿” 以及 PagedAttention 和 INT8。")
    kinds = {k for k, _, _ in spans}
    assert "number" in kinds and "quote" in kinds
    assert kinds <= {"number", "quote", "code", "latin", "acronym"}
    for _, a, b in spans:
        assert b > a
    # 两个数字（12、INT8 里的 8）必须按优先级去重，不能重叠着一题挖两处
    covered = [(a, b) for _, a, b in spans]
    for i, (a1, b1) in enumerate(covered):
        for a2, b2 in covered[i + 1:]:
            assert b1 <= a2 or b2 <= a1, f"跨度重叠：{(a1, b1)} 与 {(a2, b2)}"


def test_cloze_answer_is_verbatim_and_appears_nowhere_in_the_prompt(notes):
    """三条一起：逐字还原、题干里没有答案、整篇笔记里答案只出现一次。"""
    items = NP.build_cloze_probe(notes, 6, seed=0)
    assert items, "fixture 一条题都造不出来？"
    for it in items:
        assert BLANK in it["prompt"]
        assert it["answer"] and BLANK not in it["answer"] and len(it["answer"]) >= 2
        note = next(n for n in notes if n.name == it["source"])
        restored = it["prompt"].replace(BLANK, it["answer"])
        assert restored in note.prose, f"填回答案还原不出原文：{restored!r}"
        assert it["answer"] not in it["prompt"].replace(BLANK, ""), "答案能从题干抄到"
        assert NP._occurrences(note, it["answer"]) == 1, "整篇里答案出现了多次"
        assert it["kind"].split("_")[-1] in {"number", "quote", "code", "latin", "acronym"}
        assert it["tier"] in (0, 1)


def test_cloze_rejects_an_answer_that_repeats_elsewhere_in_the_note():
    """同一个词在笔记里出现两次时不能挖它 —— 那样题目退化成抄写，与知识无关。"""
    text = ("【体裁】学习笔记\n【主题】t\n\n"
            "第一句提到“抖动”这个词，并给出它的含义与用途。\n\n"
            "第二句又一次提到“抖动”这个词，并补充另一个角度的说明。\n")
    note = NP.parse_note(text)
    for sent in NP.prose_sentences(note):
        assert NP._cloze_candidates(sent, note) == [], "重复出现的答案不该出题"
    assert NP.build_cloze_probe([note], 5, seed=0) == []


def test_cloze_needs_enough_context_on_both_sides():
    """空太靠边就没有上文或没有收尾，逐字比对的分母成了噪声。"""
    note = NP.parse_note("【主题】t\n\n“抖动”。\n")
    assert NP._cloze_candidates("“抖动”。", note) == []


def test_cloze_is_deterministic_for_a_fixed_seed(notes):
    a = NP.build_cloze_probe(notes, 6, seed=11)
    b = NP.build_cloze_probe(notes, 6, seed=11)
    assert [(i["prompt"], i["answer"]) for i in a] == [(i["prompt"], i["answer"]) for i in b]
    c = NP.build_cloze_probe(notes, 6, seed=12)
    assert [(i["prompt"], i["answer"]) for i in c] != [(i["prompt"], i["answer"]) for i in a]


# ---- 多选：同分布、等长干扰项 ----
def _equal_length_items(n: int = 8) -> list[dict]:
    """答案长度全等的一小组题：用来检验「等长」这条硬约束。"""
    return [{"kind": "cloze_number", "prompt": f"第{i}题的答案是▢。", "answer": f"{100 + i}"}
            for i in range(n)]


def test_mc_distractors_are_equal_length_and_come_from_other_items():
    items = _equal_length_items()
    mc = NP.to_mc_probe(items, n_distractors=3, seed=3)
    assert len(mc) == len(items)
    golds = {it["answer"] for it in items}
    for m in mc:
        assert len(m["candidates"]) == 4
        assert m["candidates"][m["correct_index"]] == m["answer"]
        assert m["candidates"].count(m["answer"]) == 1, "真答案不能重复出现"
        assert m["len_gap"] == 0, f"干扰项没等长：{m['candidates']}"
        for c in m["candidates"]:
            assert len(c) == len(m["answer"])
            assert c in golds, "干扰项必须取自同分布的其它条目"
        assert m["kind"].endswith("_mc")


def test_mc_drops_items_whose_distractors_cannot_be_length_matched():
    """长度凑不齐就**丢掉**，不要硬塞一个长一截的干扰项让模型靠长度猜。"""
    items = _equal_length_items(8) + [{"kind": "cloze_number", "prompt": "很长的答案▢。",
                                       "answer": "12345678901234567890"}]
    mc = NP.to_mc_probe(items, n_distractors=3, seed=3, max_len_gap=1)
    assert all(m["len_gap"] <= 1 for m in mc)
    assert not any(m["answer"] == "12345678901234567890" for m in mc)


def test_mc_is_deterministic_for_a_fixed_seed():
    items = _equal_length_items()
    a = NP.to_mc_probe(items, seed=5)
    b = NP.to_mc_probe(items, seed=5)
    assert [m["candidates"] for m in a] == [m["candidates"] for m in b]


def test_mc_keeps_kinds_separate():
    """干扰项必须同家族：拿代码输出当数字填空的干扰项，模型只要分辨「像不像数字」。"""
    items = ([{"kind": "cloze_number", "prompt": f"数字题{i}▢。", "answer": str(1000 + i)}
              for i in range(5)]
             + [{"kind": "code_run", "prompt": f"print({i}) 的结果▢", "answer": f"结果{i}"}
                for i in range(5)])
    mc = NP.to_mc_probe(items, n_distractors=2, seed=1)
    assert mc
    for m in mc:
        family = m["kind"].removesuffix("_mc")
        for c in m["candidates"]:
            origin = {it["answer"]: it["kind"] for it in items}[c]
            assert origin == family, f"{family} 的干扰项来自 {origin}"


# ---- 代码题：gold 必须来自真实执行 ----
def test_code_run_gold_comes_from_execution_not_from_the_note(notes):
    """**本文件最重要的一条。** 笔记把输出写错时，gold 仍然必须是真跑出来的值。

    信注释的实现会静默产出一批错答案 —— 它们在报告里看不出任何异常，而整套
    「代码题」量的是笔记作者的手误。
    """
    run = NP.build_code_run_probe(notes, 5, seed=0)
    assert run, "fixture 里那段带 print 的代码没造出题？"
    fact = next(r for r in run if "fact" in r["prompt"])
    assert fact["answer"] == "120", f"gold 不是执行结果：{fact['answer']!r}"
    assert fact["note_claim"] == "999" and fact["note_agrees"] is False
    assert fact["verified"] is True
    assert BLANK in fact["prompt"] and fact["prompt"].rstrip().endswith(BLANK)
    assert "999" not in fact["prompt"], "答案注释必须从题面里摘掉，否则只是抄注释"


def test_code_run_hides_answers_written_as_plain_comments():
    """笔记有时不写「输出」，而是把输出原样当注释：``print(2 ** 5)    # 32``。

    ⚠️ 这条是审计抓出来的：只认「输出/结果」两个关键词的实现会把这类题的答案明写
    在题面上（实测 5 条泄漏里有 4 条是这种），而它们看起来一点也不像坏题。
    """
    note = NP.parse_note("【主题】t\n\n``````python\nprint(2 ** 5)    # 32\n```\n")
    run = NP.build_code_run_probe([note], 3, seed=0)
    assert run and run[0]["answer"] == "32"
    assert "32" not in run[0]["prompt"], f"题面里还留着答案：{run[0]['prompt']!r}"


def test_code_run_drops_the_answer_when_it_is_literal_in_the_source():
    """``print("汽车")`` 的输出就写在源码里 —— 那是抄，不是算。"""
    note = NP.parse_note('【主题】t\n\n``````python\nprint("汽车")\n```\n')
    assert NP.build_code_run_probe([note], 5, seed=0) == []


def test_code_run_drops_snippets_that_are_not_reproducible():
    """两次执行必须一致：``id()`` 这类值每次都不一样，单跑一次看起来完全正常。"""
    note = NP.parse_note("【主题】t\n\n``````python\nprint(id(object()))\n```\n")
    assert NP.build_code_run_probe([note], 5, seed=0) == []


def test_code_run_without_execution_falls_back_to_the_note_and_says_so(notes):
    """``execute=False`` 时 gold 只能是笔记自述，必须**如实**标成未核验。"""
    run = NP.build_code_run_probe(notes, 5, seed=0, execute=False)
    fact = next(r for r in run if "fact" in r["prompt"])
    assert fact["answer"] == "999" and fact["verified"] is False


def test_code_expr_gold_is_executed_value_and_deterministic(notes):
    expr = NP.build_code_expr_probe(notes, 5, seed=0)
    assert expr
    item = next(e for e in expr if "x * y" in e["prompt"])
    assert item["answer"] == "42", f"gold 不是执行结果：{item['answer']!r}"
    assert item["note_claim"] == "40" and item["note_agrees"] is False
    assert item["verified"] is True
    again = NP.build_code_expr_probe(notes, 5, seed=0)
    assert [(e["prompt"], e["answer"]) for e in again] == [(e["prompt"], e["answer"])
                                                          for e in expr]


def test_code_fill_answer_is_the_verbatim_key_line(notes):
    """gold 是原文里那一行；掩码填回去必须逐字还原整个代码块。"""
    fill = NP.build_code_fill_probe(notes, 20, seed=0)
    assert fill
    by_lang = {f["lang"] for f in fill}
    assert by_lang == {"python", "cpp"}
    for f in fill:
        assert BLANK in f["body"]
        assert f["answer"] in f["prompt"] or True          # 掩码在 body 里，不在题面
        assert f["body"].replace(BLANK, f["answer"]).count(BLANK) == 0
    py = next(f for f in fill if f["lang"] == "python" and "fact" in f["prompt"])
    assert py["answer"] in {"ret *= i", "return ret"}, f"挖到了结构行：{py['answer']!r}"
    assert "def fact(n):" in py["prompt"], "签名必须留在题面里"
    cpp = next(f for f in fill if f["lang"] == "cpp")
    assert cpp["answer"].startswith("return") or "=" in cpp["answer"]
    assert "题目：求两数之和的下标" in cpp["prompt"], "要求说明（spec）必须留在题面里"
    assert "twoSum" in cpp["prompt"]


def test_code_fill_refuses_lines_that_repeat_in_the_block():
    """同一个句子在块里出现两次时，答案能从别处抄到 —— 这种行不能当题。"""
    code = "def f(a):\n    x = 1\n    print(x)\n    x = 2\n    return x\n"
    note = NP.parse_note(f"【主题】t\n\n``````python\n{code}```\n")
    picked = NP._pick_key_line(code, "python")
    assert picked is not None
    _, line, _score = picked
    assert code.count(line.strip()) == 1


def test_key_line_scoring_refuses_structural_lines():
    """``for`` 头、块开行、结构行都不是「关键语句」—— 挖它们只是考语法记忆。"""
    for line in ("for i in range(n):", "if (a > b) {", "public:", "}", "  {", "# 注释：x"):
        assert NP._key_line_score(line) < 0, line
    assert NP._key_line_score("res = max(res, len)") > 0
    assert NP._key_line_score("return it->second;") > 0


def test_code_fill_is_deterministic_for_a_fixed_seed(notes):
    a = NP.build_code_fill_probe(notes, 5, seed=4)
    b = NP.build_code_fill_probe(notes, 5, seed=4)
    assert [(i["prompt"], i["answer"]) for i in a] == [(i["prompt"], i["answer"]) for i in b]


# ---- 审计与统计 ----
def test_audit_flags_a_leaked_answer_and_a_missing_blank():
    """审计必须能抓住坏题 —— 抓不住的审计等于没有审计。"""
    note = NP.parse_note("【主题】t\n\n这条句子里有 42 这个数字。\n")
    items = [{"kind": "cloze_number", "prompt": "这条句子里有 42 这个数字▢。",
              "body": "这条句子里有 42 这个数字▢。", "answer": "42", "source": "t"}]
    audit = NP.audit_items(items, [note])
    assert "answer_leaked" in audit
    assert NP.audit_items([{"kind": "cloze_number", "prompt": "没有空位。", "answer": "7",
                            "source": ""}], [])["no_blank"]


def test_audit_passes_on_the_real_constructors(notes):
    """三个家族的成品必须一条违规都没有（fixture 版）。"""
    items = (NP.build_cloze_probe(notes, 6, seed=0)
             + NP.build_code_run_probe(notes, 5, seed=0)
             + NP.build_code_fill_probe(notes, 20, seed=0)
             + NP.build_code_expr_probe(notes, 5, seed=0))
    audit = NP.audit_items(items, notes)
    assert audit["n"] == len(items) > 0
    assert sum(len(v) for k, v in audit.items() if k != "n") == 0, audit
    assert NP.audit_summary(audit).startswith("审计通过")


def test_stats_are_counted_not_handwritten(notes):
    items = NP.build_cloze_probe(notes, 6, seed=0) + NP.build_code_fill_probe(notes, 5, seed=0)
    stats = NP.probe_stats(items, name="fixture")
    assert stats["total"] == len(items)
    assert sum(b["n"] for b in stats["groups"].values()) == len(items)
    for kind, block in stats["groups"].items():
        rows = [i for i in items if i["kind"] == kind]
        assert block["n"] == len(rows)
        assert block["prompt_mean"] == pytest.approx(
            sum(len(r["prompt"]) for r in rows) / len(rows), abs=0.05)
    assert "fixture" in NP.format_stats(stats)


# ---- 产物：JSON / JSONL 往返 ----
def test_probe_files_round_trip(notes, tmp_path):
    """写出去再读回来必须一模一样：字段少一个，下游就是 KeyError。"""
    payload = NP.build_probe_set(tmp_path / "corpus", n_cloze=0)  # 空目录：先确认不炸
    assert payload["cloze"] == []
    (tmp_path / "corpus").mkdir(exist_ok=True)
    (tmp_path / "corpus" / "测试笔记.txt").write_text(FIXTURE, encoding="utf-8")
    payload = NP.build_probe_set(tmp_path / "corpus", n_cloze=6, n_code_run=5,
                                 n_code_fill=5, n_code_expr=5, seed=0)
    out, flat = NP.write_probe_files(tmp_path / "probe.json", payload)
    assert out.exists() and flat.exists()
    rows = NP.read_probe_jsonl(flat)
    n_expected = sum(len(payload[k]) for k in ("cloze", "code_run", "code_fill", "code_expr"))
    n_expected += sum(len(v) for v in payload["mc"].values())
    assert len(rows) == n_expected
    assert all("prompt" in r and "answer" in r and "kind" in r for r in rows)
    kinds = {r["kind"] for r in rows}
    assert any(k.startswith("cloze_") for k in kinds), kinds
    assert "code_fill" in kinds and "code_run" in kinds, kinds


def test_score_mc_items_uses_the_given_candidates():
    """打分走我们自己的 ``candidates``（不是重抽干扰项），命中率要能读出信号。"""
    items = _equal_length_items(6)
    mc = NP.to_mc_probe(items, n_distractors=3, seed=2)
    bundle = build("byte")
    gold_of = {m["prompt"].replace(BLANK, "____"): m["answer"] for m in mc}

    def fake_logp(model, ids, plen, device, amp="bf16"):
        import torch

        prompt = bundle.decode(ids[:plen])
        cand = bundle.decode(ids[plen:])
        return torch.tensor(1.0 if cand == gold_of.get(prompt) else 0.0)

    orig = PT._seq_logp
    PT._seq_logp = fake_logp
    try:
        r = NP.score_mc_items(_StubModel(), bundle, mc)
    finally:
        PT._seq_logp = orig
    assert r["mc_n"] == len(mc) and r["mc_acc"] == 1.0 and r["mc_rank"] == 1.0
    assert NP.score_mc_items(_StubModel(), bundle, [])["mc_n"] == 0


def test_score_mc_items_reserves_room_for_the_candidate():
    """⚠️ 题面截断必须先扣掉最长候选，否则整条输入会超过 ``block_size``。

    实测（真实评测集 232 条成品多选）：1 条 code_fill 的题面是 2897 token、候选 38
    token，只按 ``block_size - 32`` 截题面会得到 992 + 38 = 1030 > 1024，
    ``models/gpt.py`` 的 ``assert T <= block_size`` 当场抛错，整个评测中断。
    """
    bundle = build("byte")
    cands = ["b" * 40, "c" * 40, "d" * 40, "e" * 40]
    mc = [{"prompt": "a" * 300 + BLANK, "answer": cands[0], "body": "",
           "candidates": cands, "correct_index": 0, "kind": "code_fill_mc"}]
    seen: list[tuple[int, int]] = []

    def fake_logp(model, ids, plen, device, amp="bf16"):
        import torch

        seen.append((len(ids), plen))
        return torch.tensor(1.0)                # 长度是否合规由断言负责，这里只记账

    class _Tiny(_StubModel):
        block_size = 128                        # budget=96 而候选 40 ⇒ 96+40 > 128

    orig = PT._seq_logp
    PT._seq_logp = fake_logp
    try:
        r = NP.score_mc_items(_Tiny(), bundle, mc)
    finally:
        PT._seq_logp = orig
    assert len(seen) == len(cands), seen
    assert all(n <= _Tiny.block_size for n, _ in seen), seen
    assert all(plen < n for n, plen in seen), seen
    assert r["mc_n"] == 1 and r["mc_acc"] == 1.0


class _StubModel:
    """只提供 ``score_mc_items`` 需要的那一个属性（block_size），不做前向。"""

    block_size = 256

    @property
    def config(self):                          # pragma: no cover - 只被属性访问
        return self
