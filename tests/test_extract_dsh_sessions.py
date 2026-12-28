# -*- coding: utf-8 -*-
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("dx", ROOT / "ops/sft/_extract_dsh_sessions.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_sanitize_dsh_excerpt():
    m = _load()
    s = m.san(
        "ssh -i D:/from-laptop/.ssh/a800 root@connect.nma1.seetacloud.com -p 20639; "
        "password=hunter2 token=sk-abcdef1234567890 gh_abc; C:\\Users\\夜神月GSK\\file.txt; "
        "IP 10.20.30.40 Bearer abcdef1234567890",
        1000,
    )
    for bad in ("seetacloud", ".ssh", "a800", "夜神月", "sk-abcdef", "hunter2", "Bearer abcdef", "10.20.30.40"):
        assert bad not in s, (bad, s)
    assert "user" in s and "<host>" in s and "<key>" in s and "<ip>" in s


def test_forbidden_pattern_rejects_secrets():
    m = _load()
    assert m.FORBID.search("ssh-rsa AAAA") is not None
    assert m.FORBID.search("D:/x/.ssh/a800") is not None
    assert m.FORBID.search("connect.nma1.seetacloud.com") is not None
    assert m.FORBID.search("用一个普通的 JSON 调用 get_weather") is None
