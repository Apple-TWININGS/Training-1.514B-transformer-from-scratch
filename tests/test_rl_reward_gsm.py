# -*- coding: utf-8 -*-
"""Unit tests for the GSM8K GRPO rule reward."""
from __future__ import annotations

import sys
import pathlib

PROJECT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from ops.train import _rl_reward_gsm as rw  # noqa: E402


ITEM = {"tag": "gsm8k_train",
        "a": "Natalia sold 48/2 = 24 clips in May. Natalia sold 48+24 = 72 clips altogether. #### 72"}


def test_correct_and_format_bonus():
    sc = rw.score_answer(ITEM, "She sold 48+24 = 72.\n#### 72")
    assert sc["ok"] and sc["format_ok"] and sc["reward"] == 1.1


def test_correct_without_marker_gets_less_than_formatted():
    bare = rw.score_answer(ITEM, "She sold 72.")
    fmt = rw.score_answer(ITEM, "She sold 72.\n#### 72")
    assert bare["ok"] and not bare["format_ok"]
    assert bare["reward"] == 1.0 and fmt["reward"] == 1.1


def test_wrong_answer_gets_only_small_format_reward():
    sc = rw.score_answer(ITEM, "She sold 71.\n#### 71")
    assert not sc["ok"] and sc["format_ok"] and abs(sc["reward"] - 0.1) < 1e-9


def test_no_number_and_bad_gold():
    sc = rw.score_answer(ITEM, "I do not know.")
    assert not sc["ok"] and sc["reward"] == 0.0
    bad = rw.score_answer({"a": "no value"}, "#### 1")
    assert not bad["ok"] and bad["why"] == "bad_gold"


def test_prediction_mirrors_last_number_evaluator():
    # The GSM runner takes the last number in the raw text, not a boxed value.
    sc = rw.score_answer(ITEM, "The answer is 72, but the last number is 71.")
    assert not sc["ok"] and sc["pred"] == 71.0


def test_gold_after_hash_marker():
    assert rw.gold_of({"a": "steps...\n#### 1,072"}) == 1072.0
    assert rw.gold_of({"a": "steps...\n#### 72"}) == 72.0
