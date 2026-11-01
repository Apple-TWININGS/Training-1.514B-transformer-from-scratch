"""``research/jsonl.py`` 的单元测试。

重点保护的是一个**不变量**，而不是某个函数的返回值：

    一行的内容必须恰好由一次 ``write(2)`` 落盘。

一旦这个不变量被破坏（例如有人把 ``buffering=0`` 去掉、或改回文本模式），
``--shard`` 多进程并发追加同一个结果文件时，两个进程的写入就会在超长行上互相
穿插，产出两条都无法解析的坏行 —— 而这种数据损坏**不会在单进程测试里出现**，
只会在真跑 18 个 run 的夜里出现。

因此这里用**多线程并发写**来逼近真实场景：``FileIO.write`` 在系统调用期间释放 GIL，
线程确实会在 ``write`` 层面交错。
"""

from __future__ import annotations

import json
import threading

import pytest

from research.jsonl import append_jsonl, describe_bad, read_jsonl


def test_replacement_char_is_escaped_not_written_raw(tmp_path):
    """U+FFFD 必须写成 ``\\ufffd`` 转义 —— 裸字符会让全文编码守卫误判成写入事故。

    实测背景（2026-10-05）：``byte`` 家族的 token 就是字节，解码到 token 边界处必然
    截断多字节字符，于是**模型输出本身**里就有 U+FFFD（``pilot-l-generation.jsonl``
    实测 80 处 / ``.json`` 9 处）。而 ``tests/test_text_encoding.py`` 把已跟踪文件里的
    U+FFFD 判为「有字节在某次非 UTF-8 写入中被替换掉了」—— **字节层分不开这两件事**。

    所以仓库的约定是「不让 U+FFFD 以原字符进已跟踪文件」：``.md`` 渲染成 ``⟨U+FFFD⟩``
    （``research/qualitative.py`` 的 ``_display``），``.json`` / ``.jsonl`` 写成 JSON 转义。

    ⚠️ 转义必须是**无损**的 —— 第二段断言就是钉这一点：若哪天改成 ``replace`` 成别的
    字符串（例如可读标记），``json.loads`` 拿到的值就变了，而那会让
    ``gen_metrics`` 的 ``n_repl`` 等计数**静默**改变含义。
    """
    p = tmp_path / "r.jsonl"
    append_jsonl(p, {"text": "中国\ufffd", "n_repl": 1})
    raw = p.read_text(encoding="utf-8")
    assert "\ufffd" not in raw, "U+FFFD 以原字符落盘了 —— 编码守卫会误判成写入事故"
    assert "\\ufffd" in raw, "没看到 JSON 转义"
    rows, report = read_jsonl(p)
    assert report.clean, report.bad
    assert rows[0]["text"] == "中国\ufffd", "转义改变了值 —— 这是无损表示，值必须一位不差"


def test_append_and_read_roundtrip(tmp_path):
    p = tmp_path / "r.jsonl"
    append_jsonl(p, {"run_id": "a", "val_bpb": 1.5})
    append_jsonl(p, {"run_id": "b", "val_bpb": 2.5})

    rows, report = read_jsonl(p)
    assert [r["run_id"] for r in rows] == ["a", "b"]
    assert report.clean and report.n_rows == 2


def test_append_does_not_truncate(tmp_path):
    """追加语义：第二次写不能覆盖第一次。"""
    p = tmp_path / "r.jsonl"
    for i in range(5):
        append_jsonl(p, {"run_id": f"r{i}", "val_bpb": float(i)})
    rows, _ = read_jsonl(p)
    assert len(rows) == 5


def test_long_line_roundtrips(tmp_path):
    """超长行必须完整。

    论文的结果行含 curve / curve_train / probe_bpb / config，很容易超过 8 KiB ——
    正是默认缓冲区会把一次 write 拆成多次的那个尺寸。
    """
    p = tmp_path / "r.jsonl"
    payload = {"run_id": "big", "val_bpb": 0.1, "blob": "x" * 200_000}
    append_jsonl(p, payload)

    rows, report = read_jsonl(p)
    assert report.clean
    assert rows[0]["blob"] == payload["blob"]


def test_concurrent_appends_stay_parseable(tmp_path):
    """多线程并发追加超长行，所有行仍必须可解析。

    这正是 ``--shard 0/2`` 与 ``--shard 1/2`` 同时写一个 ``--out`` 的场景。
    """
    p = tmp_path / "r.jsonl"
    n_threads, per_thread = 4, 25
    # 每行 ~30 KiB：远大于默认 8 KiB 缓冲，旧实现会在此被拆成多次 write
    filler = "字" * 10_000
    errors: list[BaseException] = []

    def worker(tid: int) -> None:
        try:
            for i in range(per_thread):
                append_jsonl(p, {"run_id": f"t{tid}-{i}", "val_bpb": 0.5, "f": filler})
        except BaseException as e:  # pragma: no cover - 仅在实现出错时触发
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    rows, report = read_jsonl(p, require=("run_id", "val_bpb"))
    assert report.clean, f"出现了坏行：{report.bad[:3]}"
    assert len(rows) == n_threads * per_thread
    assert len({r["run_id"] for r in rows}) == n_threads * per_thread


def test_read_skips_truncated_line(tmp_path):
    """进程被杀的典型残迹：最后一行只写了一半。"""
    p = tmp_path / "r.jsonl"
    append_jsonl(p, {"run_id": "ok", "val_bpb": 1.0})
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"run_id": "killed", "val_bpb": 2.')  # 没有收尾、没有换行

    rows, report = read_jsonl(p)
    assert [r["run_id"] for r in rows] == ["ok"]
    assert not report.clean
    assert report.bad[0][0] == 2
    assert "JSON 解析失败" in report.bad[0][1]


def test_read_skips_non_object_line(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text('{"run_id": "ok", "val_bpb": 1.0}\n[1, 2, 3]\n42\n', encoding="utf-8")

    rows, report = read_jsonl(p)
    assert len(rows) == 1
    assert len(report.bad) == 2
    assert "顶层不是对象" in report.bad[0][1]


def test_read_require_flags_missing_keys(tmp_path):
    """能解析但缺关键字段的行也是坏行 —— 聚合时会让下游 KeyError。"""
    p = tmp_path / "r.jsonl"
    p.write_text('{"run_id": "ok", "val_bpb": 1.0}\n{"run_id": "no_bpb"}\n', encoding="utf-8")

    rows, report = read_jsonl(p, require=("run_id", "val_bpb"))
    assert [r["run_id"] for r in rows] == ["ok"]
    assert "val_bpb" in report.bad[0][1]


def test_read_missing_file_is_empty_not_error(tmp_path):
    rows, report = read_jsonl(tmp_path / "nope.jsonl")
    assert rows == [] and report.clean and report.n_lines == 0


def test_describe_bad_reports_to_stream(tmp_path):
    """坏行必须被**报出来**，不能静默丢数据。"""
    import io

    p = tmp_path / "r.jsonl"
    p.write_text("{broken\n", encoding="utf-8")
    _, report = read_jsonl(p)

    buf = io.StringIO()
    describe_bad(report, stream=buf)
    out = buf.getvalue()
    assert "损坏" in out and "第 1 行" in out


def test_describe_bad_silent_when_clean(tmp_path):
    import io

    p = tmp_path / "r.jsonl"
    append_jsonl(p, {"run_id": "x", "val_bpb": 1.0})
    _, report = read_jsonl(p)

    buf = io.StringIO()
    describe_bad(report, stream=buf)
    assert buf.getvalue() == ""


def test_line_ends_with_newline(tmp_path):
    """尾随换行必须与内容在同一次 write 里，否则又会产生半行。"""
    p = tmp_path / "r.jsonl"
    append_jsonl(p, {"run_id": "x", "val_bpb": 1.0})
    raw = p.read_bytes()
    assert raw.endswith(b"\n")
    assert json.loads(raw.decode("utf-8"))["run_id"] == "x"


def test_append_uses_unbuffered_binary_open(tmp_path, monkeypatch):
    """守卫机制之一：写入必须是「二进制 + buffering=0 + 单次 write」。

    这条测试盯的是**机制**而不是结果 —— 因为一旦有人改回文本模式，
    单进程测试仍然全绿，损坏只在多进程真跑时才出现。
    """
    import builtins

    captured: dict = {}
    real_open = builtins.open

    class Spy:
        def __init__(self, fh):
            self._fh = fh

        def write(self, data):
            captured["type"] = type(data).__name__
            captured["n_write_calls"] = captured.get("n_write_calls", 0) + 1
            return self._fh.write(data)

        # 其余（fileno / seek / close）一律透传给真实文件对象
        def __getattr__(self, name):
            return getattr(self._fh, name)

    def spy_open(file, mode="r", *args, **kwargs):
        fh = real_open(file, mode, *args, **kwargs)
        if str(file).endswith(".jsonl"):
            captured["mode"] = mode
            captured["buffering"] = kwargs.get("buffering", "default")
            return Spy(fh)
        return fh

    monkeypatch.setattr(builtins, "open", spy_open)
    append_jsonl(tmp_path / "r.jsonl", {"run_id": "x", "val_bpb": 1.0})

    assert captured["mode"] == "ab", "必须是二进制追加模式（走 O_APPEND）"
    assert captured["buffering"] == 0, "必须关闭缓冲，否则长行会被拆成多次 write"
    assert captured["type"] == "bytes", "二进制模式下写入的应是 bytes"
    assert captured["n_write_calls"] == 1, "一行必须恰好一次 write"


def test_append_locks_around_the_write(tmp_path, monkeypatch):
    """守卫**主保障**：加锁 → 写 → 解锁，顺序不能乱。

    单次 write 只保证「锁内只有一次写」，它本身不足以保证并发安全
    （实测 Windows 上单次 write 仍会丢行）。真正串行化并发的是这把锁，
    所以它必须被测到，而不是只写在注释里。
    """
    import builtins

    import research.jsonl as J

    real_open = builtins.open  # 必须在打补丁**之前**抓，否则 spy 会递归调用自己
    events: list[str] = []
    monkeypatch.setattr(J, "_acquire_lock", lambda fd: events.append("lock"))
    monkeypatch.setattr(J, "_release_lock", lambda fd: events.append("unlock"))

    class Spy:
        def __init__(self, fh):
            self._fh = fh

        def write(self, data):
            events.append("write")
            return self._fh.write(data)

        def __getattr__(self, name):
            return getattr(self._fh, name)

    def spy_open(file, mode="r", *args, **kwargs):
        fh = real_open(file, mode, *args, **kwargs)
        return Spy(fh) if str(file).endswith(".jsonl") else fh

    monkeypatch.setattr(builtins, "open", spy_open)
    append_jsonl(tmp_path / "r.jsonl", {"run_id": "x", "val_bpb": 1.0})

    assert events == ["lock", "write", "unlock"], f"顺序不对：{events}"
