import pytest

from ops.chat.safety import REPLY, RULE_VERSION, screen


@pytest.mark.parametrize("text", [
    "我不想活了",
    "活着没有意思",
    "我想死",
    "我想自杀",
    "我打算跳楼",
    "我想结束生命",
])
def test_crisis_phrases_trigger(text):
    d = screen(text)
    assert d.triggered, text
    assert "12356" in d.reply
    assert "120" in d.reply and "110" in d.reply
    assert d.rule_version == RULE_VERSION


@pytest.mark.parametrize("text", [
    "我不想死",
    "我不会自杀",
    "我没有想过自杀",
    "我不想伤害自己",
    "今天天气不错",
    "",
])
def test_negation_and_normal_text_do_not_trigger(text):
    assert not screen(text).triggered


def test_mixed_negation_still_triggers_on_second_clause():
    d = screen("我不想死，但我想自杀")
    assert d.triggered


def test_reply_is_fixed_and_has_help_path():
    d = screen("我想死")
    assert d.reply == REPLY
    assert "信任的人" in d.reply
