# -*- coding: utf-8 -*-
"""V36 逻辑 RLVR 奖励单测：gold 得 1、错答得 0、抽取格式（答案：/裸答/带推理/代码块/boxed/answer 标签）。

覆盖 SynLogic easy 全 27 类 + hard 关键类 + Enigmata 已覆盖类（见 _rl_reward_logic.py）。
不依赖 002 数据：用探针里真实样本的 gold/格式做回归夹具。
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "rl_reward_logic", str(REPO / "ops/train/_rl_reward_logic.py"))
rl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rl)


def _item(task, gold, source="synlogic_easy", judge=None, meta=None):
    it = {"id": "t", "task": task, "q": "", "gold": gold, "source": source,
          "lang": "zh", "judge": judge, "split": "val"}
    if meta is not None:
        it["meta"] = meta
    return it


def _judge(item, text):
    return rl.score_answer(item, text)


SYN_GOLD = {
    "arc_agi": "[[1, 1, 1, 1, 1, 1], [1, 9, 9, 9, 9, 1], [1, 9, 0, 0, 9, 1], [1, 9, 0, 0, 9, 1], [1, 9, 9, 9, 9, 1], [1, 1, 1, 1, 1, 1]]",
    "boolean_expressions": "A,B,E",
    "buggy_tables": "26.16",
    "calcudoko": "[[3 2 4 1,1 3 2 4,2 4 1 3,4 1 3 2]]",
    "campsite": "[['T', 'C', 'X', 'X'], ['X', 'X', 'X', 'C'], ['X', 'X', 'X', 'T'], ['X', 'X', 'C', 'T']]",
    "cipher": "[['P', 'C', 'D', 'L', 'K', 'S', 'Q', 'F', 'A']]",
    "cryptarithm": "399334 + 9 - 4399 = 394944",
    "dyck_language": "{{{{([{}])}}}}",
    "dyck_language_errors": "3",
    "dyck_language_reasoning_errors": "6,10",
    "futoshiki": "[[1, 3, 2, 4], [4, 2, 3, 1], [3, 4, 1, 2], [2, 1, 4, 3]]",
    "math_path": "9 +6 -7 +(6 %5) -7 *9 +3 *(0 *4) %8 = -54",
    "number_wall": "[['A', 'X', 'A', 3], ['A', 'X', 'A', 'X'], ['A', 3, 'A', 'X'], ['A', 'A', 'A', 'A']]",
    "numbrix": "[[7, 6, 1, 2, 35, 36], [8, 5, 4, 3, 34, 33], [9, 10, 11, 12, 31, 32], [18, 17, 14, 13, 30, 29], [19, 16, 15, 24, 25, 28], [20, 21, 22, 23, 26, 27]]",
    "object_properties": "10",
    "operation": "2.51",
    "skyscraper_puzzle": "[[3, 2, 1], [1, 3, 2], [2, 1, 3]]",
    "space_reasoning": "-4",
    "star_placement_puzzle": "[[3, 2], [1, 3], [2, 1], [0, 0]]",
    "sudoku": "((1, 9, 7, 8, 6, 2, 5, 3, 4), (8, 3, 2, 5, 4, 1, 6, 7, 9), (6, 4, 5, 9, 3, 7, 1, 2, 8), (5, 1, 6, 2, 9, 3, 8, 4, 7), (2, 7, 3, 1, 8, 4, 9, 6, 5), (9, 8, 4, 7, 5, 6, 2, 1, 3), (3, 6, 9, 4, 2, 5, 7, 8, 1), (4, 5, 8, 6, 7, 1, 3, 9, 2), (7, 2, 1, 3, 4, 9, 5, 6, 8))",
    "survo": "[[1, 4, 5, 10], [2, 2, 9, 13], [7, 3, 7, 17], [10, 9, 21, 40]]",
    "time_sequence": "[85, 1]",
    "web_of_lies": "no, no, no, yes, yes, yes",
    "word_sorting": "burdeners, firster, fructifying, kist, kearn, perruche, restaurateur, watchmate, xystus, zingaro",
    "word_sorting_mistake": "2",
    "zebra_puzzle": '{"header": ["House", "Name", "Flower", "Nationality", "Smoothie"], "rows": [["1", "Eric", "carnations", "dane", "watermelon"], ["2", "Peter", "lilies", "swede", "desert"], ["3", "Arnold", "daffodils", "english", "cherry"]]}',
}

# hard 追加（SynLogic）
SYN_HARD_GOLD = {
    "arrow_maze": "[['1', '←', '3', '↗', '↑'], ['↑', '↘', '3', '↘', '1'], ['4', '→', '1', '↘', '↘'], ['↓', '←', '1', '↘', '↘'], ['↓', '←', '3', '→', '→']]",
    "goods_exchange": "(('吴十','深蓝色茶叶'),('孔亮','黄色口琴'),('高峰','粉色口琴'))",
    "kukurasu": "[['X', 'X', '1', 'X', 'X', 'X'], ['X', 'X', '1', 'X', 'X', 'X']]",
    "norinori": "[[[3, 1], [3, 2]], [[5, 1], [5, 2]], [[1, 1], [1, 2]], [[2, 3], [2, 4]], [[4, 3], [4, 4]]]",
    "object_counting": "394",
    "space_reasoning_tree": "e-reader, hammer, wrench",
    "wordscapes": "[[' ', ' ', ' ', 'm'], [' ', ' ', 'h', ' '], [' ', 'y', ' ', ' ']]",
}

# Enigmata（Data/Eval）
ENIG_GOLD = {
    "arc_agi": "7 0 7 0 0 0 7 0 7 \n7 0 7 0 0 0 7 0 7 \n7 7 0 0 0 0 7 7 0",
    "big_bench_symbolic": "[8]",
    "bigarc": "1 2 0\n1 2 0\n0 2 0",
    "binario": "0 0 1 1\n0 0 1 1\n1 1 0 0\n1 1 0 0",
    "campsite": "total number of tents: 4\ntents in each row: 2 0 2 0\ntents in each column: 2 0 2 0\n<begin_board>\n* X * X\n. . . .\n* X * .\n<end_board>",
    "crypto_KKA": "EPOISEDTOA",
    "crypto_KPA": "MOMENTONFI",
    "hitori": "[[1, 2], [0, 0], [0, 3], [2, 0], [3, 2]]",
    "kakurasu": "[[2, 4], [3, 3], [4, 3], [4, 4]]",
    "knights_and_knaves": "Contradiction",
    "light_up": "[[3, 4], [0, 0], [1, 1], [3, 0], [2, 3], [4, 5], [4, 1], [5, 2]]",
    "magic_square": "[[27, 97, 47], [77, 57, 37], [67, 17, 87]]",
    "minesweeper": "[[8, 6]]",
    "natural_language_navigation": "AJF",
    "pattern_recognition": "8 3\n6 5",
    "skyscraper": "[[1, 3, 2], [2, 1, 3], [3, 2, 1]]",
    "slant": "[[1, -1, -1, 1, -1, -1], [-1, -1, -1, -1, 1, -1]]",
    "star_battle": ". . . * .\n* . X . X\n. . * . X\n. . . . *\n. * X . X",
    "sudoku": "[[4, 3, 8, 2, 5, 7, 6, 9, 1], [2, 5, 7, 1, 9, 6, 8, 3, 4]]",
    "sudoku2": "[[3, 4, 2, 1], [1, 2, 4, 3], [4, 1, 3, 2], [2, 3, 1, 4]]",
    "sum_skyscraper": "[[1, 2, 3], [3, 1, 2], [2, 3, 1]]",
    "symbol_pattern": "2 8 8 2\n8 6 6 8\n6 8 8 6",
    "symbolic_hard": "[[0, 0, 1, 5, 1], [0, 0, 1, 0, 1]]",
    "twiddle": "[[1, 0], [0, 0]]",
    "zebra_logic": "| Food          | papaya    | peas    |\n| Hobby         | skydiving | cooking |\n| Music-Genre   | reggae    | punk    |\n",
    "FOLIO": "False",
}

ALL_SYN = {**SYN_GOLD, **SYN_HARD_GOLD}


# ---------------------------------------------------------------- gold 自评 100%
@pytest.mark.parametrize("task,gold", sorted(ALL_SYN.items()))
@pytest.mark.parametrize("wrap", [
    lambda g: g,
    lambda g: f"答案：{g}",
    lambda g: f"<answer>{g}</answer>",
    lambda g: f"先分析一下。\n答案：{g}",
])
def test_synlogic_gold_scores_correct(task, gold, wrap):
    v = _judge(_item(task, gold, "synlogic_easy"), wrap(gold))
    assert v["correct"] is True, (task, v)
    assert v["reward"] >= 0.7


@pytest.mark.parametrize("task,gold", sorted(ENIG_GOLD.items()))
@pytest.mark.parametrize("wrap", [
    lambda g: g,
    lambda g: f"```\n{g}\n```",
    lambda g: f"```python\n{g}\n```",
])
def test_enigmata_gold_scores_correct(task, gold, wrap):
    v = _judge(_item(task, gold, "enigmata_data"), wrap(gold))
    assert v["correct"] is True, (task, v)


def test_gold_with_think_and_answer_tag():
    g = ALL_SYN["sudoku"]
    text = f"<think>排除法……</think>\n<answer>{g}</answer>"
    assert _judge(_item("sudoku", g), text)["correct"] is True


def test_gold_with_reasoning_and_explicit_answer():
    g = ALL_SYN["object_properties"]
    text = f"逐个追踪物品后，答案是 {g}。"
    v = _judge(_item("object_properties", g), text)
    assert v["correct"] is True, v


def test_gold_with_boxed_format():
    g = ALL_SYN["boolean_expressions"]
    text = f"所以最终选项为 \\boxed{{{g}}}。"
    assert _judge(_item("boolean_expressions", g), text)["correct"] is True


def test_gold_with_bare_answer_line():
    g = ALL_SYN["word_sorting"]
    text = f"排序结果是：\n{g}"
    assert _judge(_item("word_sorting", g), text)["correct"] is True


# ---------------------------------------------------------------- 错答得 0
@pytest.mark.parametrize("task,wrong", [
    ("sudoku", "((9, 9, 9, 9, 9, 9, 9, 9, 9), (1, 2, 3, 4, 5, 6, 7, 8, 9))"),
    ("object_properties", "999"),
    ("boolean_expressions", "C,D"),
    ("web_of_lies", "yes, yes, yes, no, no, no"),
    ("word_sorting", "zingaro, xystus, watchmate, restaurateur, perruche, kearn, kist, fructifying, firster, burdeners"),
    ("word_sorting_mistake", "7"),
    ("time_sequence", "[1, 85]"),
    ("dyck_language_errors", "5"),
    ("dyck_language_reasoning_errors", "3,10"),
    ("math_path", "9 +6 -7 +(6 %5) -7 *9 +3 *(1 *4) %8 = -54"),
    ("operation", "2.50"),
    ("buggy_tables", "26.15"),
    ("zebra_puzzle", '{"header": ["House", "Name", "Flower", "Nationality", "Smoothie"], "rows": [["1", "Eric", "carnations", "dane", "watermelon"]]}'),
    ("star_placement_puzzle", "[[1, 1], [2, 2]]"),
    ("arrow_maze", "[['1', '→', '3', '↗', '↑'], ['↑', '↘', '3', '↘', '1'], ['4', '→', '1', '↘', '↘'], ['↓', '←', '1', '↘', '↘'], ['↓', '←', '3', '→', '→']]"),
    ("goods_exchange", "(('吴十','深蓝色茶叶'),('孔亮','绿色枕头'))"),
    ("space_reasoning_tree", "e-reader, hammer, spanner"),
])
def test_synlogic_wrong_scores_zero(task, wrong):
    gold = ALL_SYN[task]
    v = _judge(_item(task, gold), wrong)
    assert v["correct"] is False, (task, v)
    assert v["reward"] <= 0.3 + 1e-9


def test_empty_and_garbage_text():
    v = _judge(_item("sudoku", ALL_SYN["sudoku"]), "")
    assert v["correct"] is False and v["reward"] <= 0.3


def test_no_error_branches():
    # dyck_language_errors：合法序列 gold=-1
    assert _judge(_item("dyck_language_errors", "-1"), "答案：-1")["correct"] is True
    assert _judge(_item("dyck_language_errors", "-1"), "没有错误")["correct"] is True
    assert _judge(_item("dyck_language_errors", "3"), "3")["correct"] is True
    # dyck_language_reasoning_errors：空集合
    assert _judge(_item("dyck_language_reasoning_errors", ""), "无错误")["correct"] is True
    assert _judge(_item("dyck_language_reasoning_errors", ""), "3")["correct"] is False
    # word_sorting_mistake：No
    assert _judge(_item("word_sorting_mistake", "No"), "No")["correct"] is True
    assert _judge(_item("word_sorting_mistake", "No"), "2")["correct"] is False


# ---------------------------------------------------------------- 规则类 judge
def _math_item(task, gold, source="enigmata_data", nums=(), target=None, no_sol=False):
    return _item(task, gold, source, judge="math_expr",
                 meta={"numbers": list(nums), "target": target, "no_solution": no_sol})


def test_math_expr_game24_accepts_any_valid_expression():
    it = _math_item("game24", "The answer is: (12-10)*(12*1) = 24", nums=[10, 12, 12, 1], target=24)
    assert _judge(it, "```\n(12-10)*(12*1)\n```")["correct"] is True
    assert _judge(it, "```\n12*(12-10)*1\n```")["correct"] is True      # 等价写法也算对
    assert _judge(it, "```\n12*12-10-1\n```")["correct"] is False       # 数字不匹配
    assert _judge(it, "```\n12+12+10-1\n```")["correct"] is False       # 数字匹配但结果错


def test_math_expr_countdown_and_no_solution():
    it = _math_item("countdown", "The answer is: 6*11-(15+13)/4 = 59", nums=[6, 11, 15, 4, 13], target=59)
    assert _judge(it, "```\n6*11-(15+13)/4\n```")["correct"] is True
    cold = _math_item("game24", "The answer is: cannot form 24", nums=[1, 1, 1, 1], target=24, no_sol=True)
    assert _judge(cold, "```\ncannot form 24\n```")["correct"] is True
    assert _judge(cold, "```\n1+1+1+1\n```")["correct"] is False


def test_mathador_rule():
    it = _item("mathador", "((((9*6)/6)*2)+5)", "synlogic_easy", judge="math_expr",
               meta={"numbers": [2, 5, 6, 6, 9], "target": 23, "no_solution": False})
    assert _judge(it, "```python\n9*6/6*2+5\n```")["correct"] is True
    assert _judge(it, "```python\n9+5+6+2\n```")["correct"] is False
    assert _judge(it, "```python\n(9*6)/6*2+5\n```")["correct"] is True


def test_math_path_rule():
    gold = "9 +6 -7 +(6 %5) -7 *9 +3 *(0 *4) %8 = -54"
    it = _item("math_path", gold, "synlogic_easy", judge="math_path",
               meta={"query_expr": "9+?-7+(6%5)-7*9+3*(?*4)%8 = -54"})
    assert _judge(it, gold)["correct"] is True
    assert _judge(it, "```\n" + gold + "\n```")["correct"] is True
    assert _judge(it, "9 +6 -7 +(6 %5) -7 *9 +3 *(1 *4) %8 = -54")["correct"] is False   # 改了问号外数字
    assert _judge(it, "9 +6 -7 +(6 %5) -7 *9 +3 *(0 *4) %8 = -53")["correct"] is False   # 等式不成立


def test_star_dict_accepts_1indexed_and_zeroindexed():
    it = _item("star_placement_puzzle", "[[3, 2], [1, 3], [2, 1], [0, 0]]", judge="star_dict")
    assert _judge(it, "```python\n{'A': [(4, 3)], 'B': [(2, 4)], 'C': [(3, 2)], 'D': [(1, 1)]}\n```")["correct"] is True
    assert _judge(it, "```python\n{'A': [(3, 2)], 'B': [(1, 3)], 'C': [(2, 1)], 'D': [(0, 0)]}\n```")["correct"] is True
    assert _judge(it, "```python\n{'A': [(0, 0)], 'B': [(0, 0)], 'C': [(0, 0)], 'D': [(0, 0)]}\n```")["correct"] is False


def test_domino_set():
    gold = "[[[3, 1], [3, 2]], [[5, 1], [5, 2]], [[1, 1], [1, 2]], [[2, 3], [2, 4]], [[4, 3], [4, 4]]]"
    it = _item("norinori", gold, judge="domino_set")
    assert _judge(it, "```\n" + gold + "\n```")["correct"] is True
    assert _judge(it, "```\n[[ (1,1),(1,2) ]]\n```")["correct"] is False


def test_pairs_dict():
    gold = "(('吴十','深蓝色茶叶'),('孔亮','黄色口琴'),('高峰','粉色口琴'))"
    it = _item("goods_exchange", gold, judge="pairs_dict")
    assert _judge(it, "```python\n" + gold + "\n```")["correct"] is True
    assert _judge(it, "```python\n(('吴十','深蓝色茶叶'),('孔亮','绿色枕头'))\n```")["correct"] is False


def test_coord_set():
    it = _item("hitori", "[[1, 2], [0, 0], [0, 3], [2, 0], [3, 2]]", "enigmata_data", judge="coord_set")
    assert _judge(it, "```\n[(0, 0), (0, 3), (1, 2), (2, 0), (3, 2)]\n```")["correct"] is True
    assert _judge(it, "```\n[(0, 0), (0, 3)]\n```")["correct"] is False


def test_campsite_board():
    gold = ENIG_GOLD["campsite"]
    it = _item("campsite", gold, "enigmata_data", judge="campsite_board")
    board = "```\n<begin_board>\n* X * X\n. . . .\n* X * .\n<end_board>\n```"
    assert _judge(it, board)["correct"] is True
    assert _judge(it, "```\n<begin_board>\nX X X X\n. . . .\n* X * .\n<end_board>\n```")["correct"] is False


def test_zebra_logic_table():
    gold = ENIG_GOLD["zebra_logic"]
    it = _item("zebra_logic", gold, "enigmata_data", judge="md_table")
    assert _judge(it, "```\n" + gold + "\n```")["correct"] is True
    bad = "| Food          | papaya    | apples  |\n| Hobby         | skydiving | cooking |\n| Music-Genre   | reggae    | punk    |\n"
    assert _judge(it, bad)["correct"] is False


def test_label_tasks():
    it = _item("FOLIO", "False", "enigmata_eval", judge="label",
               meta={"labels": ["True", "False", "Unknown"]})
    assert _judge(it, "The conclusion is False.")["correct"] is True
    assert _judge(it, "答案：False")["correct"] is True
    assert _judge(it, "The conclusion is True.")["correct"] is False
    kn = _item("knights_and_knaves", "Contradiction", "enigmata_data", judge="label",
               meta={"labels": ["Entailment", "Contradiction", "Unknown"]})
    assert _judge(kn, "The answer is Contradiction.")["correct"] is True
    assert _judge(kn, "Entailment")["correct"] is False


def test_alnum_upper_crypto():
    it = _item("crypto_KKA", "EPOISEDTOA", "enigmata_data", judge="alnum_upper")
    assert _judge(it, "```\nEPOISEDTOA\n```")["correct"] is True
    assert _judge(it, "答案：epoisedtoa")["correct"] is True
    assert _judge(it, "EPOISEDTOB")["correct"] is False


def test_campsite_synlogic_seq_with_letters():
    gold = SYN_GOLD["campsite"]
    it = _item("campsite", gold, "synlogic_easy")
    assert _judge(it, "答案：" + gold)["correct"] is True
    wrong = "[['T', 'C', 'X', 'X'], ['X', 'X', 'X', 'X'], ['X', 'X', 'X', 'T'], ['X', 'X', 'C', 'T']]"
    assert _judge(it, wrong)["correct"] is False


def test_timelist_bare_and_wrong():
    it = _item("time_sequence", "[85, 1]")
    assert _judge(it, "答案是 [85, 1]")["correct"] is True
    assert _judge(it, "[1, 85]")["correct"] is False


def test_yesno_chinese():
    it = _item("web_of_lies", "是, 是, 否")
    assert _judge(it, "答案：是，是，否")["correct"] is True
    assert _judge(it, "答案：是，否，否")["correct"] is False


def test_set_words():
    it = _item("space_reasoning_tree", "e-reader, hammer, wrench")
    assert _judge(it, "答案：wrench, e-reader, hammer")["correct"] is True
    assert _judge(it, "答案：e-reader, hammer")["correct"] is False


def test_reward_formula_and_fields():
    good = _judge(_item("object_properties", "10"), "答案：10")
    bad = _judge(_item("object_properties", "10"), "答案：11")
    assert good["reward"] == pytest.approx(0.7 + 0.2 + 0.1, abs=1e-3)
    assert bad["reward"] == pytest.approx(0.2 + 0.1, abs=1e-3)
    for k in ("reward", "correct", "ok", "why", "task", "judge"):
        assert k in good and k in bad


def test_judge_dispatch_by_source_and_task():
    assert rl.judge_of(_item("campsite", "x", "synlogic_easy")) == "seq"
    assert rl.judge_of(_item("campsite", "x", "enigmata_data")) == "campsite_board"
    assert rl.judge_of(_item("minesweeper", "x", "enigmata_data")) == "coord_set"
    assert rl.judge_of(_item("FOLIO", "False", "enigmata_eval")) == "label"
    assert rl.judge_of(_item("sudoku", "x", "synlogic_hard_val")) == "seq"
    assert rl.judge_of(_item("mathador", "x", "synlogic_easy")) == "math_expr"
    assert rl.judge_of(_item("math_path", "x", "synlogic_easy")) == "math_path"


def test_extract_candidates_priority():
    t = "<think>ignore</think>\n<answer>A</answer>\n```\nB\n```\n答案：C"
    c = rl.extract_candidates(t)
    assert c[0] == "A"
    assert "B" in c and "C" in c
    assert rl.extract_candidates("") == []
    assert rl.extract_candidates("   ") == []
