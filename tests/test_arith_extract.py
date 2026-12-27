# -*- coding: utf-8 -*-
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops" / "eval"))

from _arith_extract import extract_answer, extract_gold, same_number  # noqa: E402


def test_vertical_conclusion():
    raw = ("8946 + 3164：\n个位 6+4+0=10，写0进1。\n十位 4+6+1=11，写1进1。\n"
           "百位 9+4+1=14，写4进1。\n千位 8+3+1=12，写2进1。\n"
           "万位 0+0+1=1，写1进0。\n所以是12110。")
    assert extract_answer(raw) == "12110"


def test_answer_marker_and_operand_echo():
    assert extract_answer("8946+3164 的答案是 12110。") == "12110"
    assert extract_answer("26 × 2 + 14 = 52 + 14 == 66") == "66"
    # '所以8/2*1=4' must not win over the explicit '答案是4'
    assert extract_answer("所以8/2*1=4个蓝色高尔夫。答案是4。") == "4"


def test_fallback_last_number():
    assert extract_answer("20×14=280 个。") == "280"
    assert extract_answer("no digits here") == ""


def test_gold_parse_keeps_quotient():
    assert extract_gold("商928余1") == "928"
    assert extract_gold("12110") == "12110"


def test_same_number():
    assert same_number("940", "940.0")
    assert not same_number("6911", "7161")
