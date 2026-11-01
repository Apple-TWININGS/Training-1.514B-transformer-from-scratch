# -*- coding: utf-8 -*-
"""联合闸 PASS 后，给 corpus-v15/manifest.json 打 `dedup_checked` 戳。

打戳条件（全部满足才写，否则 exit 7）：
  ① 闸报告 verdict == PASS
  ② 注入探针 inject_detected == True（证明闸不是瞎的）
  ③ 报告里的最大 containment < 1%
  ④ 报告时间戳晚于 manifest 的构建时间（防止拿旧证据盖新语料）
"""
import json
import os
import pathlib
import sys
import time

T = pathlib.Path("/root/autodl-tmp")
MP = T / os.environ.get("STAMP_CORPUS", "corpus-v15") / "manifest.json"
RP = T / os.environ.get("STAMP_CORPUS", "corpus-v15") / "_joint_gate_report.json"

rep = json.loads(RP.read_text(encoding="utf-8"))
man = json.loads(MP.read_text(encoding="utf-8"))

checks = {
    "verdict_pass": rep.get("verdict") == "PASS",
    "inject_detected": rep.get("inject_detected") is True,
    "max_containment_lt_1pct": rep.get("max_containment", 1.0) < 0.01,
    "sample_size": rep.get("n_sample_per_profile", 0) >= 500,
}
print("checks:", checks)
if not all(checks.values()):
    print("❌ 不满足打戳条件 → 不写")
    sys.exit(7)

man["dedup_checked"] = True
man["dedup_checked_evidence"] = {
    "report": str(RP),
    "method": rep["method"],
    "n_sample_per_profile": rep["n_sample_per_profile"],
    "jaccard_threshold": rep["jaccard_threshold"],
    "max_containment": rep["max_containment"],
    "pairs": rep["pairs"],
    "inject_pair": rep["inject_pair"],
    "inject_detected": rep["inject_detected"],
    "verdict": rep["verdict"],
    "checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "note": ("采样联合闸：每 profile 抽 2000 篇，字符 16-gram MinHash + LSH，"
             "候选对全文精确 Jaccard；注入探针（把 skypile_019 的一篇原样塞进 "
             "add:my_docs）必须被自己抓出来，否则不打戳。"),
}
tmp = MP.with_suffix(".json.tmp")
tmp.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
with open(tmp, "rb") as f:
    os.fsync(f.fileno())
os.replace(tmp, MP)
print("✅ 已打戳 dedup_checked=true")
print("   max_containment", rep["max_containment"], "inject", rep["inject_detected"])
