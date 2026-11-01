"""``research/results`` 里后训练 report 产物的对账。

守的是本仓库**已经中过一次**的形状：一个数被文档引用了，却没有任何产物能复现它 ——
``classics-mix`` CPT 的 ``first_loss = 4.4669`` 就长期只活在训练机的
``/root/autodl-tmp/posttrain-classics/`` 与聊天记录里。产物现在进库了，
这个测试负责让它**不能悄悄变**：清单里的 md5 与磁盘上的字节逐位对账。

清单本身由 ``research/assemble_posttrain_reports.py`` 从字节算出，不是手写的。
"""

from __future__ import annotations

import hashlib
import json
import pathlib

PROJECT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "research" / "results"
MANIFEST = RESULTS / "posttrain-reports-manifest.json"

#: 这些产物必须一直在清单里 —— 少一份就说明有人「顺手清理」了别人的证据。
REQUIRED = {
    "posttrain-report-cpt-classics-mix.json",   # 承载 first_loss = 4.4669
    "posttrain-report-0-base.json",
    "posttrain-report-1-cpt-mdmix.json",
    "posttrain-report-2-sft.json",
    "posttrain-report-3-dpo.json",
}


def _manifest() -> dict:
    assert MANIFEST.is_file(), f"清单不在：{MANIFEST}"
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_every_listed_artifact_exists_and_matches_its_hash():
    """清单里的每一份都必须在盘上，且 md5 逐位相同。"""
    bad = []
    for e in _manifest()["files"]:
        p = RESULTS / e["file"]
        if not p.is_file():
            bad.append(f"{e['file']}: 不在盘上")
            continue
        raw = p.read_bytes()
        if hashlib.md5(raw).hexdigest() != e["md5"]:
            bad.append(f"{e['file']}: md5 与清单不符（字节被改过）")
        if len(raw) != e["bytes"]:
            bad.append(f"{e['file']}: 字节数 {len(raw)} != 清单 {e['bytes']}")
    assert not bad, "后训练 report 产物对不上账：\n  " + "\n  ".join(bad)


def test_the_manifest_states_where_every_number_came_from():
    """清单必须写明机器、生产者、取回命令 —— 缺一项它就只是一堆哈希。"""
    m = _manifest()
    for key in ("machine", "producer", "fetch"):
        assert m.get(key), f"清单缺 {key}"
    assert "nma1" in m["machine"] or "A800" in m["machine"], "机器没写清"
    assert "posttrain" in m["producer"], "生产者没写清"
    for e in m["files"]:
        assert e["remote"].startswith("/root/autodl-tmp/"), e


def test_the_classics_cpt_report_really_carries_the_quoted_first_loss():
    """**这条测试就是那个洞的封口**：README 引用的 4.4669 必须能从库里复算出来。

    它同时钉住口径：这是 ``first_loss``（前 10 个 step 的均值），不是日志第一条
    （前 50 步窗口均值）—— 两者混用正是那个「阈值差点杀掉好 run」的成因。
    """
    r = json.loads((RESULTS / "posttrain-report-cpt-classics-mix.json").read_text(encoding="utf-8"))
    assert r["stage"] == "cpt" and r["steps"] == 376, r
    assert round(r["first_loss"], 4) == 4.4669, r["first_loss"]
    assert r["final_loss"] < r["first_loss"], "正常 CPT 的末值应当低于首值"
    assert r["panel"]["val_bpb"] > 0


def test_the_required_artifacts_are_all_listed():
    """必需产物一份都不能从清单里消失（那等于把证据悄悄删掉）。"""
    listed = {e["file"] for e in _manifest()["files"]}
    assert REQUIRED <= listed, f"清单缺了必需产物：{sorted(REQUIRED - listed)}"
