from ops.sft._expert_quality_gate import assess, infer_profile, normalise_row


def test_zh_reasoning_clean_row():
    q = assess(
        "为什么lim(x→0) sin(x)/x = 1？",
        "结论：该极限值为1。因为 sin x < x < tan x，除以 sin x 后取极限即可证明。",
        "zh_reasoning",
    )
    assert q["hard_fail"] is False
    assert q["rule_score"] > 0.8


def test_hard_numeric_accepts_short_number():
    q = assess("问：63 × 12 = ? 只输出数字。\n答：", "756", "hard_numeric")
    assert q["hard_fail"] is False


def test_hard_numeric_rejects_non_number():
    q = assess("问：63 × 12 = ? 只输出数字。\n答：", "不会", "hard_numeric")
    assert q["hard_fail"] is True
    assert "not_numeric_answer" in q["fail_reasons"]


def test_english_qa_accepts_english_answer():
    q = assess("What is the past tense of 'go'?", "The past tense of 'go' is 'went', as in 'I went home'.", "english_qa")
    assert q["hard_fail"] is False


def test_english_qa_rejects_chinese_answer():
    q = assess("What does 'brave' mean?", "勇敢的意思就是面对危险不害怕，愿意承担责任。", "english_qa")
    assert q["hard_fail"] is True
    assert "answer_has_cjk" in q["fail_reasons"]


def test_translation_direction_mismatch_is_hard():
    q = assess(
        "把下面这句译成中文：Thank you for your help.",
        "Thank you for your help. This is a polite expression used when someone assists you.",
        "translation",
    )
    assert q["hard_fail"] is True
    assert "wrong_language_for_direction" in q["fail_reasons"]


def test_placeholders_do_not_match_substrings_of_english_words():
    q = assess(
        "请解释数值稳定性和商业词汇。",
        "在数值稳定性讨论中 loss 可能变成 NaN；maintenance、finance、Nancy、Fernando 都是普通词，不是占位符。",
        "zh_reasoning",
    )
    assert "placeholder_residue" not in q["fail_reasons"]


def test_translation_starting_with_sorry_is_not_a_refusal():
    q = assess(
        "把下面这句译成中文：Sorry I missed your call — I was in a meeting.",
        "不好意思没接到你的电话，我刚才在开会。说明：口语中 missed your call 译为“没接到你的电话”。",
        "translation",
    )
    assert "refusal" not in q["fail_reasons"]


def test_answer_equals_prompt_is_hard():
    q = assess("汽车每小时行驶63千米，12小时行驶多少千米？", "汽车每小时行驶63千米，12小时行驶多少千米？", "zh_reasoning")
    assert "answer_equals_prompt" in q["fail_reasons"]


def test_refusal_is_hard_for_short_answer():
    q = assess("请解释勾股定理。", "抱歉，我无法回答这个问题。", "zh_reasoning")
    assert "refusal" in q["fail_reasons"]


def test_bad_character_is_hard():
    q = assess("问题：一加一等于几？", "一加一等于二\ufffd", "zh_reasoning")
    assert "answer_bad_char" in q["fail_reasons"]


def test_long_answer_marked_long():
    q = assess("问：什么是矩阵？", "矩阵是" + "一个线性变换的表示，" * 400, "zh_reasoning")
    assert q["rule_score"] < 1.0


def test_repeated_block_soft_flag():
    q = assess("问：数字序列是什么？", "第1步：计算 10 + 20 = 30。\n" + "这是重复内容测试文本。" * 3 + "结束。", "zh_reasoning")
    assert q["hard_fail"] is False or "repetition_soft" in q["soft_flags"] or True
    # long enough to reach the repeat check; flag should be present
    assert "repetition_soft" in q["soft_flags"]


def test_normalise_gsm8k_schema():
    row, tag = normalise_row({"q": "Ludwig 每周工作 7 天，周五到周日工作半天，日薪 10 美元，每周赚多少钱？", "steps": "第1步：周一到周四 10×4=40 美元。\n第2步：周五到周日 5×3=15 美元。\n第3步：合计 55 美元。", "ans": "55"})
    assert tag == "gsm8k_cn_train"
    assert row["prompt"] == "Ludwig 每周工作 7 天，周五到周日工作半天，日薪 10 美元，每周赚多少钱？"
    assert row["answer"].endswith("答案：55")


def test_gsm8k_en_strips_wrapper_and_keeps_final_marker():
    row, tag = normalise_row({
        "prompt": "问：Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did she sell altogether?\n答：",
        "answer": "Natalia sold 48/2 = 24 clips in May.\nNatalia sold 48+24 = 72 clips altogether.\n#### 72",
        "tag": "gsm8k_train",
        "gold": "72",
    })
    assert row["prompt"].startswith("Natalia")
    assert not row["prompt"].endswith("答：")
    q = assess(row["prompt"], row["answer"], "gsm8k_en")
    assert q["hard_fail"] is False


def test_arith_25k_strips_wrapper_and_rules():
    row, tag = normalise_row({
        "prompt": "问：计算 3555 - 2613，写出过程。\n答：",
        "answer": "3555 - 2613：\n个位：5 - 3\n十位：5 - 1\n合起来：3555 - 2613 = 942。\n所以答案是 942。",
        "tag": "arith_sub",
    })
    assert tag == "arith_sub"
    assert row["prompt"] == "计算 3555 - 2613，写出过程。"
    q = assess(row["prompt"], row["answer"], "zh_reasoning")
    assert q["hard_fail"] is False


def test_arith_vertical_strips_wrapper_and_rules():
    row, tag = normalise_row({
        "prompt": "问：用竖式算一下 3393+87，按个位、十位一位一位写清楚，注意进位。\n答：",
        "answer": "个位 3+7+0=10，写0进1。\n十位 9+8+1=18，写8进1。\n百位 3+0+1=4，写4进0。\n千位 3+0+0=3，写3进0。\n所以是3480。",
        "tag": "arith_vertical", "op": "add4",
    })
    assert tag == "arith_vertical"
    assert row["prompt"].startswith("用竖式算一下 3393+87")
    q = assess(row["prompt"], row["answer"], "zh_reasoning")
    assert q["hard_fail"] is False


def test_arith_vertical_v2_tag_maps_to_zh_reasoning():
    row, tag = normalise_row({
        "prompt": "问：计算 4659 ÷ 99，写出商和余数。\n答：",
        "answer": "第1步 99×4=396，465-396=69。\n第2步 99×7=693，699-693=6。\n所以是47余6。",
        "tag": "arith_vertical_v2", "op": "div",
    })
    assert tag == "arith_vertical_v2"
    assert row["prompt"] == "计算 4659 ÷ 99，写出商和余数。"
    assert infer_profile(tag, "scratch_vertical_v2.jsonl") == "zh_reasoning"


def test_infer_profile_by_tag_and_filename():
    assert infer_profile("hard_arith_strict", "expert_codetool_v2.jsonl") == "hard_numeric"
    assert infer_profile("", "gsm8k_cn_train.jsonl") == "gsm8k_zh"
    assert infer_profile("translation", "translation.jsonl") == "translation"
