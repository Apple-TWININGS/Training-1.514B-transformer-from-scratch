"""``research/calibrate.py`` 的报告逻辑测试。

不跑训练 —— 只测「拿到一组实测数字之后，它说了什么」。
报告是这个工具唯一的产出，而它产出的建议会被人照着改配置（甚至进论文），
所以措辞的**分支**必须有测试：说错了比不说更糟。
"""

from __future__ import annotations

from research.calibrate import format_report


def _row(**kw) -> dict:
    base = {
        "tier": "L", "steps": 60, "batch": 32, "seq_len": 1024, "vocab_pad": 32000,
        "tokenizer": "char", "corpus": "corpus/pilot-v1", "device": "cuda",
        "non_embedding": 85_056_000, "model_vocab_size": 32_000,
        "flops_per_token": 771.0e6, "tokens_seen": 1_966_080, "wall_s": 11.5,
        "tokens_per_s": 170_900.0, "measured_tflops": 131.8,
        "assumed_tflops": 55.0, "ratio": 131.8 / 55.0,
    }
    base.update(kw)
    return base


def test_gpu_measurement_recommends_updating_the_config():
    text = format_report(_row())
    assert "131.8" in text
    assert "2.40" in text, "应报告实测/假设的倍数"
    assert "ASSUMED_TFLOPS['L']" in text, "应给出具体该改哪一行"
    assert "budget --write" in text, "应告诉人改完要重新生成文档"
    assert "短测" in text, "必须声明这是短测，不能直接落配置"


def test_cpu_measurement_must_not_recommend_a_value():
    """CPU 上测出的数字不能拿来改 GPU 配置。

    这条护栏来自实测：`--device cpu` 跑出来 0.2 TFLOPS，
    而第一版报告会建议 `ASSUMED_TFLOPS['S'] = 0` —— 那个 0 会一路进到
    成本表与论文的算力披露里。
    """
    text = format_report(_row(measured_tflops=0.2, ratio=0.2 / 30.0, assumed_tflops=30.0))
    assert "不要拿这个数去改配置" in text
    assert "ASSUMED_TFLOPS['L'] =" not in text, (
        f"CPU 测出来也在给配置赋值建议 —— 这正是要防的：\n{text}"
    )
    assert "--device cuda" in text, "应直接告诉人该怎么做"


def test_pessimistic_assumption_is_flagged_as_pessimistic():
    """假设值偏保守时要说清「成本表高估了」——否则人会以为预算不够而放弃实验。"""
    text = format_report(_row(measured_tflops=131.8, ratio=2.40))
    assert "高估" in text


def test_optimistic_assumption_is_flagged_as_shortfall():
    """假设值偏乐观更危险：按它排预算会不够。"""
    text = format_report(_row(measured_tflops=20.0, ratio=20.0 / 55.0,
                              assumed_tflops=55.0))
    assert "低估" in text or "不够" in text


def test_extrapolation_uses_the_measured_number():
    """外推必须用**实测**吞吐，不能偷偷用假设值。"""
    text = format_report(_row(), tokens_per_run=1_998_848_000, n_runs=18, price=5.59)
    assert "按实测外推" in text
    assert "¥" in text
    # 131.8 TFLOPS 下的 L 档：约 3.2 卡时/run
    assert "3.2" in text or "3.3" in text, f"外推结果不对：\n{text}"


def test_no_extrapolation_without_input():
    text = format_report(_row())
    assert "按实测外推" not in text, "没给 token 数就不该瞎猜成本"


# ---------------------------------------------------------------------------
# --from-results：从真实 run 反推吞吐
# ---------------------------------------------------------------------------
def _write_jsonl(tmp_path, rows) -> "object":
    import json
    p = tmp_path / "results.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                 encoding="utf-8")
    return p


def _row_json(variant: str, tokens: int = 1_000_000, wall: float = 10.0,
              flops: float = 7.71e14) -> dict:
    return {
        "run_id": f"{variant}-0", "variant": variant, "seed": 0,
        "val_bpb": 3.0, "tokens_seen": tokens, "wall_s": wall, "flops": flops,
    }


def test_from_results_computes_throughput(tmp_path):
    from research.calibrate import from_results

    p = _write_jsonl(tmp_path, [_row_json("char"), _row_json("byte")])
    r = from_results(p)

    assert r["n_runs"] == 2
    assert r["tokens_seen"] == 2_000_000
    assert r["wall_s"] == 20.0
    assert abs(r["tokens_per_s"] - 100_000.0) < 1e-6
    # 1.542e15 FLOPs / 20 s = 77.1 TFLOPS
    assert abs(r["measured_tflops"] - 77.1) < 0.1, r["measured_tflops"]


def test_from_results_handles_bad_lines(tmp_path, capsys):
    """半行（被回收的那次留下的）不该让整批结果作废，但必须被报出来。"""
    import json

    from research.calibrate import from_results

    p = tmp_path / "r.jsonl"
    p.write_text(
        json.dumps(_row_json("char")) + "\n"
        + '{"run_id": "half", "wall_s": 3.0\n'   # 截断的半行
        + json.dumps(_row_json("byte")) + "\n",
        encoding="utf-8",
    )
    r = from_results(p)
    assert r["n_runs"] == 2, "坏行应被跳过"
    assert "损坏" in capsys.readouterr().err, "坏行必须报出来，不能静默丢"


def test_from_results_rejects_an_empty_file(tmp_path):
    import pytest

    from research.calibrate import from_results

    p = tmp_path / "empty.jsonl"
    p.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        from_results(p)


def test_from_results_reports_per_variant(tmp_path):
    """按分词器拆开 —— 等算力协议下本该基本相等，偏离就是信号。"""
    from research.calibrate import format_results_report, from_results

    rows = [
        _row_json("char", tokens=1_000_000, wall=10.0),
        _row_json("byte", tokens=1_000_000, wall=40.0),   # 慢 4 倍
    ]
    text = format_results_report(from_results(_write_jsonl(tmp_path, rows)))
    assert "char" in text and "byte" in text
    assert "本该基本相等" in text, "应把「本该相等」这个判据说出来"


def test_from_results_report_states_the_caveat(tmp_path):
    """必须说清这个数含评测开销 —— 否则会被当成纯训练 TFLOPS 引用。"""
    from research.calibrate import format_results_report, from_results

    text = format_results_report(from_results(_write_jsonl(tmp_path, [_row_json("char")])))
    assert "评测" in text and "付费" in text
