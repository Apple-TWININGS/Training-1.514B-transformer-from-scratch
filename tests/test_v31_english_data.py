# -*- coding: utf-8 -*-
"""Tests for the V31 English + translation domain data builder.

Three layers:
  * pure helper tests (note stripping, body extraction, direction / language
    validation, MCQ option / answer consistency, EvalScreen exact + near);
  * an end-to-end mini build on synthetic tiny sources (no large .cache data
    needed) that exercises cleaning, generation, dedup, leak screening and the
    summary / sample outputs;
  * consistency checks on the small local summary + samples produced by the
    002 build (rows / tokens / translation share / leak audit).
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import random
import types

ROOT = pathlib.Path(__file__).resolve().parents[1]
# 2026-12-31：002 构建产物里保留两个小文件到仓库内（docs/data/v31_english/），CI 没有 .cache。
OUT = ROOT / "docs/data/v31_english"

EVAL_REL = [
    "docs/bench/expert_probes_v26/all.jsonl",
    "docs/bench/expert_suite_v23.jsonl",
    "docs/bench/general140_v24.jsonl",
    "docs/bench/bench300-v3-1123.json",
    "dist/20261122/bench/tool_125.json",
    "dist/20261122/bench/supp_200.json",
]


def _load(name: str, rel: str):
    p = ROOT / rel
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _builder():
    return _load("en_v31_builder_t", "ops/sft/_build_v31_english_data.py")


def _banks():
    return _load("en_v31_banks_t", "ops/sft/_v31_english_banks.py")


def _write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ===========================================================================
# pure helpers
# ===========================================================================
def test_norm_prompt_and_shingles():
    m = _builder()
    assert m.norm_prompt("Hello, World! 你好！") == "helloworld你好"
    assert m.norm_prompt(None) == ""
    sh = m.shingles("abcdefghij", 8)
    assert sh == {"abcdefgh", "bcdefghi", "cdefghij"}
    assert m.shingles("short") == set()


def test_clean_translation_answer_strips_notes():
    m = _builder()
    # 说明：… tail (the gated style)
    assert m.clean_translation_answer(
        "Thank you for your reply. 说明：商务邮件中“及时回复”用 prompt reply 更自然。", True
    ) == "Thank you for your reply."
    # trailing Chinese parenthetical explanation
    assert m.clean_translation_answer(
        "The API returns a 429 status code when the rate limit is exceeded.（技术文档中 rate limit 译“速率限制”。）",
        True,
    ) == "The API returns a 429 status code when the rate limit is exceeded."
    # bare Chinese explanation after the English sentence
    assert m.clean_translation_answer(
        "We look forward to your reply. 商务邮件中“期待”用 look forward to 比 expect 更自然。", True
    ) == "We look forward to your reply."
    # en->zh: 说明 tail
    assert m.clean_translation_answer(
        "合同自双方签字之日起生效。说明：合同条款常用 shall 表义务。", False
    ) == "合同自双方签字之日起生效。"
    # en->zh: trailing parenthetical explanation
    assert m.clean_translation_answer(
        "合同自双方签字之日起生效。（合同条款常用 shall 表义务，prior written notice 译“事先书面通知”。）", False
    ) == "合同自双方签字之日起生效。"
    # en->zh genuine translation may contain 说明 / 说明书 and must be kept
    keep = "如需进一步说明，请告知我们。"
    assert m.clean_translation_answer(keep, False) == keep
    assert m.clean_translation_answer("请阅读说明书后再操作。", False) == "请阅读说明书后再操作。"
    # no note: untouched
    src = "The meeting has been moved to Friday afternoon."
    assert m.clean_translation_answer(src, True) == src


def test_extract_body_and_direction():
    m = _builder()
    assert m.detect_direction("把下面这句译成英文：今天天气很好。") == "zh2en"
    assert m.detect_direction("请把下面这句译成英文：今天天气很好。") == "zh2en"
    assert m.detect_direction("译成英文：今天天气很好。") == "zh2en"
    assert m.detect_direction("把下面这句译成中文：The weather is nice today.") == "en2zh"
    assert m.detect_direction("Translate into Chinese: 'Please confirm the payment date.'") == "en2zh"
    assert m.detect_direction("Translate the following sentence into English: 我们明天开会。") == "zh2en"
    assert m.detect_direction("What is the capital of France?") is None

    assert m.extract_body("把下面这句译成英文：今天天气很好。") == "今天天气很好。"
    assert m.extract_body("把下面这句译成中文：The weather is nice today.") == "The weather is nice today."
    assert m.extract_body("把「风险可控」翻成英文。") == "风险可控"
    assert m.extract_body("Translate into Chinese: 'Please confirm the payment date.'") == "Please confirm the payment date."
    assert m.extract_body("把下面这段英文翻译成中文：The museum is closed. It reopens on Monday.") == (
        "The museum is closed. It reopens on Monday."
    )


def test_validate_translation_language_and_length():
    m = _builder()
    ok, _ = m.validate_translation("把下面这句译成英文：今天天气很好。", "The weather is nice today.", "今天天气很好。", "zh2en")
    assert ok
    ok, reason = m.validate_translation(
        "把下面这句译成英文：今天天气很好。", "今天天气非常好，很适合出门散步。", "今天天气很好。", "zh2en"
    )
    assert not ok and reason == "lang_mix"
    ok, reason = m.validate_translation("把下面这句译成中文：The weather is nice today.", "The weather is nice today.", "The weather is nice today.", "en2zh")
    assert not ok and reason == "lang"
    ok, _ = m.validate_translation(
        "把下面这句译成中文：The weather is nice today.", "今天天气非常好，很适合出门散步。", "The weather is nice today.", "en2zh"
    )
    assert ok
    long_ans = "This is a very long translation. " * 9
    ok, reason = m.validate_translation("把下面这句译成英文：今天天气很好。", long_ans, "今天天气很好。", "zh2en")
    assert not ok and reason == "ans_too_long"
    ok, reason = m.validate_translation("把下面这句译成英文：今天天气很好。", "The weather is {placeholder}.", "今天天气很好。", "zh2en")
    assert not ok and reason == "bad_text"
    # interlinear bilingual output must be rejected for en->zh
    ok, reason = m.validate_translation(
        "把下面这句译成中文：I think those things are just illusory.",
        "这些都是很虚幻的 I think those things are just illusory.",
        "I think those things are just illusory.",
        "en2zh",
    )
    assert not ok


def test_eval_screen_exact_and_near():
    m = _builder()
    s = m.PromptScreen(
        [
            ("probes", "What is the capital of Australia?"),
            ("supp", "把下面这句译成英文：请把附件发给我。"),
            ("supp", "把「风险可控」翻成英文。"),
            ("supp", "Please confirm the payment date."),
        ],
        near=0.70,
    )
    assert s.check("What is the capital of Australia?")[0] == "exact"
    # eval prompt fully contained in a longer candidate -> near
    v, sc = s.check("What is the capital of Australia? Answer in English.")
    assert v == "near" and sc == 1.0
    assert s.check("把下面这句译成英文：请把附件发给我。")[0] == "exact"
    v, _ = s.check("请把下面这句译成英文：请把附件发给我。")
    assert v == "near"
    # short eval prompt caught by substring even though it has < 8 shingles
    assert s.check("把「风险可控」翻成英文。")[0] == "exact"
    assert s.check("请把「风险可控」翻成英文。")[0] == "near"
    # a different country is NOT flagged (legit new QA item)
    assert s.check("Which city is the capital of Canada?")[0] is None
    # a different translation body is not flagged
    assert s.check("把下面这句译成英文：请把报告发给我。")[0] is None


def test_mcq_variants_consistent():
    m = _builder()
    rng = random.Random(7)
    for _ in range(30):
        opts = ["alpha", "beta", "gamma", "delta"]
        correct = rng.choice(opts)
        variants = m.mcq_variants(rng, "Choose the best word:", opts, correct, orders=3)
        assert len(variants) == 3
        prompts = set()
        for prompt, letter in variants:
            assert prompt.endswith("Answer with the letter only.")
            assert letter in "ABCD"
            prompts.add(prompt)
            parts = prompt.split(" A. ")[1].split(". Answer with the letter only.")[0]
            # option text for the answer letter is the correct one
            for i, lab in enumerate("ABCD"):
                pass
            # parse options A-D by markers
            import re
            found = dict(re.findall(r"([ABCD])\. (.*?)(?=(?: [ABCD]\. )|\. Answer with the letter only\.)", prompt))
            assert len(found) == 4
            assert found[letter] == correct
        assert len(prompts) == 3
    # invalid option sets are rejected
    assert m.mcq_variants(rng, "q:", ["a", "b", "c"], "a") == []
    assert m.mcq_variants(rng, "q:", ["a", "a", "b", "c"], "a") == []


# ===========================================================================
# bank consistency
# ===========================================================================
def test_translation_pair_bank_quality():
    B = _banks()
    assert len(B.PAIRS) >= 300
    rng = random.Random(3)
    for zh, en, grp in B.PAIRS:
        assert grp in {"biz", "tech", "life"}
        assert len(zh.strip()) >= 4 and len(en.strip()) >= 10
        assert any("\u4e00" <= c <= "\u9fff" for c in zh), zh
        assert sum(c.isascii() and c.isalpha() for c in en) >= 10, en
        assert zh[-1] in "。！？", zh
        assert en[-1] in ".!?", en
        assert "说明" not in en and "作为AI" not in en
    # prompt templates can all format a body
    for tmpl in B.ZH2EN_SINGLE + B.ZH2EN_PARA + B.ZH2EN_QUOTE:
        assert "{body}" in tmpl and tmpl.format(body="X")
    for tmpl in B.EN2ZH_SINGLE + B.EN2ZH_PARA + B.EN2ZH_QUOTE:
        assert "{body}" in tmpl and tmpl.format(body="X")


def test_vocab_bank_and_mcq_items():
    m = _builder()
    B = _banks()
    words = [e[0] for e in B.VOCAB]
    assert len(words) == len(set(words)) and len(words) >= 270
    for word, syn, ant, grp, pos, gloss in B.VOCAB:
        assert syn and ant and gloss
        assert syn != ant and syn != word and ant != word
        assert pos in {"adj", "verb"}
    items_by_cat = m._vocab_items(random.Random(1))
    total = 0
    for cat, items in items_by_cat.items():
        assert items, cat
        total += len(items)
        for q, opts, correct in items:
            assert len(set(opts)) == 4, (cat, q, opts)
            assert correct in opts, (cat, q, opts)
            assert "___" not in q or cat in ("vocab_gap", "vocab_morph")
    assert total >= 8000  # capacity before option-order multiplication
    assert {"vocab_syn", "vocab_ant", "vocab_def", "vocab_gap", "vocab_person",
            "vocab_usage", "vocab_morph"} <= set(items_by_cat)


def test_grammar_banks_quality():
    B = _banks()
    for q, c, w1, w2, w3 in B.G_FIXED + B.G_FIXED_EXTRA:
        assert "___" in q, q
        assert len({c, w1, w2, w3}) == 4, (q, c, w1, w2, w3)
        assert all(x.strip() for x in (c, w1, w2, w3))
    for c, w1, w2, w3 in B.G_CORRECT:
        assert len({c, w1, w2, w3}) == 4
        assert c[0].isupper()
    assert len(B.G_FIXED) + len(B.G_FIXED_EXTRA) >= 200
    assert len(B.G_CORRECT) >= 50
    assert len(B.G_VERBS) >= 30 and len(B.G_SUBJ) >= 12


def test_qa_items_and_arithmetic_answers():
    m = _builder()
    B = _banks()
    items = m._qa_items(random.Random(1))
    by_q = {q: a for q, a, _w in items}
    assert len(items) >= 20000, len(items)  # capacity for the 15k QA target
    assert by_q["The capital of France is ___."] == "Paris."
    assert by_q["Which city is the capital of Japan?"] == "Tokyo."
    assert by_q["What is 12 multiplied by 13?"] == "156."
    assert by_q["What is 2 raised to the power of 10?"] == "1024."
    assert by_q["Solve for x: 3x + 5 = 20."] == "5."
    assert by_q["Which is larger: 0.8 or 0.7?"] == "0.8."
    assert by_q["How many minutes are there in 3 hours?"] == "180."
    assert by_q["What is half of 48?"] == "24."
    assert by_q["What is 144 divided by 12?"] == "12."
    assert by_q["What is 9 squared?"] == "81."
    assert by_q["What is 20% of 240?"] == "48."
    assert by_q["What is the past tense of 'go'?"] == "went."
    assert by_q["What is the plural of 'child'?"] == "children."
    # arithmetic: verify a random slice of multiplication items
    mult = [(q, a) for q, a, w in items if w == "qa_arith" and "multiplied by" in q]
    assert mult
    for q, a in mult[:50]:
        import re
        x, y = map(int, re.search(r"What is (\d+) multiplied by (\d+)\?", q).groups())
        assert int(a.rstrip(".")) == x * y
    # all answers are short English strings
    for q, a, w in items[:2000]:
        assert a and len(a) <= 200
        assert sum(1 for ch in a if "\u4e00" <= ch <= "\u9fff") == 0


# ===========================================================================
# end-to-end mini build on synthetic tiny sources
# ===========================================================================
def _mini_sources(tmp: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    repo = tmp / "repo"
    gated = tmp / "gated"
    # fake eval prompts (same six files as the real builder)
    _write_jsonl(repo / EVAL_REL[0], [
        {"id": "en-x", "subject": "english", "skill": "translation",
         "q": "把下面这句译成英文：请把附件发给我。", "answer": ""},
        {"id": "en-y", "subject": "english", "skill": "qa",
         "q": "What is the capital of Australia? Answer in English.", "answer": ""},
    ])
    _write_jsonl(repo / EVAL_REL[1], [{"q": "计算：1 + 1 =？只输出数字。", "answer": "2"}])
    _write_jsonl(repo / EVAL_REL[2], [{"q": "What is the capital of New Zealand? Answer in English.", "want": "Wellington"}])
    for rel, rows in [
        (EVAL_REL[3], [{"q": "中国最长的河流是哪条？", "want": "长江"}]),
        (EVAL_REL[4], [{"q": "明天上海会下雨吗？", "want": "x"}]),
        (EVAL_REL[5], [{"q": "What is the capital of Australia?", "want": "Canberra"}]),
    ]:
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    _write_jsonl(gated / "translation.gated.jsonl", [
        {"prompt": "把下面这句译成英文：今天天气很好。",
         "answer": "The weather is nice today. 说明：口语中常用 nice 表示天气好。", "tag": "translation"},
        {"prompt": "把下面这句译成中文：Please call me when you arrive at the station.",
         "answer": "你到车站后请给我打电话。说明：when 引导时间状语从句。", "tag": "translation"},
        # exact eval prompt -> must be dropped
        {"prompt": "把下面这句译成英文：请把附件发给我。", "answer": "Please send me the attachment.", "tag": "translation"},
        # near copy of an eval prompt -> must be dropped
        {"prompt": "把下面这句译成英文：请把附件发给我吧。", "answer": "Please send me the attachment.", "tag": "translation"},
        # > 220 chars after cleaning -> must be dropped
        {"prompt": "把下面这句译成英文：这是一句很长的测试句子。",
         "answer": ("This is a deliberately long translation that should be rejected because it exceeds the "
                    "two hundred and twenty character limit set for the 610 translation evaluation items. "
                    "It keeps going and going until the length check finally fails for sure. " * 2), "tag": "translation"},
    ])
    _write_jsonl(gated / "english_vocab.gated.jsonl", [
        {"prompt": "「地址」这个词有哪些常见含义？", "answer": "短答案。", "tag": "english_vocab"},
        {"prompt": "「地址」这个词有哪些常见含义？",
         "answer": "address 至少有三类常见含义：地址、处理、致辞。这是一条更长的解释。", "tag": "english_vocab"},
    ])
    _write_jsonl(gated / "english_grammar.gated.jsonl", [
        {"prompt": "现在完成时和一般过去时有什么区别？",
         "answer": "现在完成时强调过去动作对现在的影响，一般过去时只陈述过去发生的事。", "tag": "english_grammar"},
    ])
    _write_jsonl(gated / "english_qa.gated.jsonl", [
        {"prompt": "What is the capital of Australia? Answer in English.",
         "answer": "Canberra is the capital of Australia.", "tag": "english_qa"},
        {"prompt": "What does the word 'brave' mean?",
         "answer": "Brave means showing courage when facing danger.", "tag": "english_qa"},
    ])
    _write_jsonl(gated / "english_syn_clean.gated.jsonl", [
        {"prompt": "The word 'abundant' is closest in meaning to: A. scarce B. plentiful C. fragile D. rapid. Answer with the letter only.",
         "answer": "B", "tag": "english_syn", "skill": "vocab"},
    ])
    sft = tmp / "sft_translation.jsonl"
    _write_jsonl(sft, [
        {"prompt": "把下面这句译成英文：今天天气很好。", "answer": "The weather is nice today. 说明：重复行。",
         "tag": "v5_replay", "src_tag": "translation_clean"},
        {"prompt": "把下面这段中文翻译成英文：\n今天天气不错。", "answer": "The weather is quite nice today.",
         "tag": "v5_replay", "src_tag": "translation"},
        {"prompt": "把下面这段英文翻译成中文：\nI think those things are just illusory.",
         "answer": "这些都是很虚幻的 I think those things are just illusory.",
         "tag": "v5_replay", "src_tag": "translation"},
    ])
    return repo, gated, sft


def _mini_args(tmp: pathlib.Path, repo: pathlib.Path, gated: pathlib.Path, sft: pathlib.Path,
               out: pathlib.Path, seed: int = 20261229) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        gated_dir=str(gated), sft_mix=str(sft),
        tokenizer=str(tmp / "no_such_tokenizer.json"),
        out_dir=str(out), repo_root=str(repo), seed=seed, near=0.70,
        translation_synth=400, syn_vocab=80, syn_grammar=160, syn_qa=60,
    )


def test_mini_build_end_to_end(tmp_path):
    m = _builder()
    repo, gated, sft = _mini_sources(tmp_path)
    out = tmp_path / "out"
    summary = m.build(_mini_args(tmp_path, repo, gated, sft, out))

    main = _read_jsonl(out / "english_v31.gated.jsonl")
    assert len(main) == summary["rows_total"] > 500
    for r in main:
        assert set(r) == {"prompt", "answer", "tag", "skill", "src"}
        assert r["tag"] == "english_v31"
        assert r["skill"] in {"translation", "vocab", "grammar", "qa"}
        assert r["prompt"].strip() and r["answer"].strip()

    # exact + near eval prompts are gone
    texts = [r["prompt"] for r in main]
    assert "把下面这句译成英文：请把附件发给我。" not in texts
    assert "把下面这句译成英文：请把附件发给我吧。" not in texts
    assert "What is the capital of Australia? Answer in English." not in texts
    assert summary["eval_screen"]["after"]["exact"] == 0
    assert summary["eval_screen"]["after"]["near_ge_near"] == 0
    assert summary["eval_screen"]["after"]["max_containment"] < 0.70

    # prompt dedup: normalized prompts unique
    norms = [m.norm_prompt(p) for p in texts]
    assert len(norms) == len(set(norms))
    assert summary["dedup"]["duplicate_prompts_after"] == 0

    # gated translation cleaning: 说明 stripped, short answer kept, long/eval dropped
    by_prompt = {r["prompt"]: r for r in main}
    row = by_prompt["把下面这句译成英文：今天天气很好。"]
    assert row["answer"] == "The weather is nice today."
    assert row["src"] == "translation_gated"
    assert "说明" not in row["answer"]
    assert "请把附件发给我" not in json.dumps(main, ensure_ascii=False)
    assert "这是一句很长的测试句子" not in json.dumps(main, ensure_ascii=False)

    # SFT-10.2: duplicate row merged; clean "这段" extra kept; interlinear noise dropped
    assert any(r["src"] == "translation_sft102" for r in main)
    assert not any("illusory" in r["prompt"] for r in main)

    # vocab duplicate prompt: the longer answer wins
    vrow = [r for r in main if r["src"] == "vocab_explain"][0]
    assert "更长的解释" in vrow["answer"]

    # new rows: translation synth and syn MCQ / QA present; translation direction language ok
    assert any(r["src"] == "translation_syn" for r in main)
    assert any(r["src"] == "syn_vocab" for r in main)
    assert any(r["src"] == "syn_grammar" for r in main)
    assert any(r["src"] == "syn_qa" for r in main)
    for r in main:
        if r["skill"] != "translation":
            continue
        d = m.detect_direction(r["prompt"])
        assert d in {"zh2en", "en2zh"}, r["prompt"]
        assert len(r["answer"]) <= 220
        cjk = sum(1 for c in r["answer"] if "\u4e00" <= c <= "\u9fff")
        if d == "zh2en":
            assert cjk == 0, r["answer"]
        else:
            assert cjk >= 4, r["answer"]
    # grammar MCQ answers are single letters and point at an option
    for r in main:
        if r["src"] == "syn_grammar":
            assert r["answer"] in "ABCD"
            assert "Answer with the letter only." in r["prompt"]
        if r["src"] == "syn_vocab":
            assert r["answer"] in "ABCD"
            assert r["prompt"].count("Answer with the letter only.") == 1

    # summary / sample files
    assert (out / "english_v31.summary.json").is_file()
    for name in ("translation", "english_vocab", "english_grammar", "english_qa", "english_syn"):
        assert (out / f"{name}.gated.jsonl").is_file()
    samples = _read_jsonl(out / "english_v31.samples.jsonl")
    assert 3 <= len(samples) <= 6
    assert all(s["tag"] == "english_v31" for s in samples)
    assert summary["files"]["translation"]["rows"] == sum(1 for r in main if r["skill"] == "translation")
    assert summary["translation"]["token_share_of_domain"] >= 0.30

    # deterministic given the same seed
    out2 = tmp_path / "out2"
    summary2 = m.build(_mini_args(tmp_path, repo, gated, sft, out2))
    main2 = _read_jsonl(out2 / "english_v31.gated.jsonl")
    assert [(r["prompt"], r["answer"]) for r in main] == [(r["prompt"], r["answer"]) for r in main2]
    assert summary2["rows_total"] == summary["rows_total"]


# ===========================================================================
# real summary + samples (from the 002 build, kept small and local)
# ===========================================================================
def test_real_summary_and_samples():
    sp = OUT / "english_v31.summary.json"
    assert sp.is_file(), f"missing {sp}; the 002 build summary must be kept locally"
    s = json.loads(sp.read_text(encoding="utf-8"))
    assert s["tag"] == "english_v31"
    assert s["eval_screen"]["files"] == EVAL_REL
    # scale targets of the V31 English arm: expanded syn (~5M tokens) + translation
    # (~5M tokens), domain ~10-11M tokens / ~200k rows
    assert 185_000 <= s["rows_total"] <= 215_000, s["rows_total"]
    assert 10_000_000 <= s["tokens_total"] <= 11_800_000, s["tokens_total"]
    # translation >= 30% of domain tokens (~45-47% in the expanded plan), plenty new
    tr = s["translation"]
    assert tr["token_share_of_domain"] >= 0.30, tr["token_share_of_domain"]
    assert 0.40 <= tr["token_share_of_domain"] <= 0.55, tr["token_share_of_domain"]
    assert tr["rows"] >= 25_000, tr["rows"]
    assert tr["rows"] >= 55_000, tr["rows"]
    assert tr["new_synth_rows"] >= 20_000, tr["new_synth_rows"]
    assert tr["over_220_chars"] == 0
    assert tr["zh2en_answer_with_cjk_rows"] == 0
    assert tr["zh2en_note_tail_rows"] == 0
    # leak audit after the built pool: nothing exact / near >= 0.70 left
    audit = s["eval_screen"]["after"]
    assert audit["exact"] == 0
    assert audit["near_ge_near"] == 0
    assert audit["near_ge_090"] == 0
    assert audit["max_containment"] < 0.70
    assert s["dedup"]["duplicate_prompts_after"] == 0
    assert s["quality"]["bad_text_rows"] == 0
    assert s["quality"]["empty_rows"] == 0
    # composition: translation, vocabulary, grammar and QA all expanded
    sk = s["skills"]
    for k in ("translation", "vocab", "grammar", "qa"):
        assert sk[k]["rows"] > 0, k
    assert sk["translation"]["rows"] >= 55_000
    assert sk["vocab"]["rows"] >= 28_000
    assert sk["grammar"]["rows"] >= 75_000
    assert sk["qa"]["rows"] >= 12_000
    # expanded syn block ~5M tokens
    assert s["groups"]["syn_mcq_qa"]["tokens"] >= 4_500_000, s["groups"]["syn_mcq_qa"]
    assert 0.40 <= s["groups"]["syn_mcq_qa"]["token_share"] <= 0.55
    for src in ("translation_gated", "translation_sft102", "translation_syn",
                "vocab_explain", "grammar_explain", "qa_explain",
                "syn_vocab", "syn_grammar", "syn_qa"):
        assert s["sources"][src]["rows"] > 0, src
    # files / tokens are internally consistent
    assert sum(v["rows"] for v in s["files"].values()) == s["rows_total"]
    assert sum(v["tokens"] for v in s["files"].values()) == s["tokens_total"]
    assert s["tokens_total"] == sum(v["tokens"] for v in sk.values())
    assert sum(v["rows"] for v in s["groups"].values()) == s["rows_total"]
    assert sum(v["tokens"] for v in s["groups"].values()) == s["tokens_total"]

    sm = OUT / "english_v31.samples.jsonl"
    assert sm.is_file()
    samples = _read_jsonl(sm)
    assert 3 <= len(samples) <= 6
    for r in samples:
        assert r["tag"] == "english_v31"
        assert set(r) == {"prompt", "answer", "tag", "skill", "src"}
        assert r["prompt"].strip() and r["answer"].strip()
    tr_samples = [r for r in samples if r["skill"] == "translation"]
    assert tr_samples
    for r in tr_samples:
        assert "说明" not in r["answer"]
        assert len(r["answer"]) <= 220
