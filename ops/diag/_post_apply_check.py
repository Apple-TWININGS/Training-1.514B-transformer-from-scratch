# -*- coding: utf-8 -*-
"""落位后自检：config 可解析、权重表已是 v14.17、采样器补丁在位、offsets 就位。"""
import json
import pathlib
import subprocess
import sys

import yaml

R = []


def chk(name, cond, detail=""):
    R.append((cond, name, detail))
    print(("  [OK]   " if cond else "  [FAIL] ") + name + (("  " + detail) if detail else ""))


print("=== config ===")
try:
    d = yaml.safe_load(pathlib.Path("<HOME>/repo/config-1_5b.yaml").read_text(encoding="utf-8"))
    chk("config YAML 可解析", True)
    chk("meta.quota = v14.17", d["meta"]["quota"] == "v14.17", d["meta"]["quota"])
    chk("train.tokens = 31e9", d["train"]["tokens"] == 31_000_000_000,
        str(d["train"]["tokens"]))
    chk("decay.math = 1.5", d["train"]["mix"]["decay"]["math"] == 1.5)
    chk("decay.instr_seed = 3.0", d["train"]["mix"]["decay"]["instr_seed"] == 3.0)
    chk("stages = 0.75,0.93", str(d["train"]["stages"]) == "0.75,0.93")
except Exception as e:
    chk("config YAML 可解析", False, repr(e))

print("\n=== 权重表 ===")
try:
    p = json.loads(pathlib.Path("<HOME>/v21/v21_profiles_v3.json").read_text(encoding="utf-8"))
    chk("条数 100", len(p) == 100, str(len(p)))
    chk("zh_extra 已复活", p["zh_extra"]["masked_tokens"] == 358004927,
        str(p["zh_extra"]["masked_tokens"]))
    chk("news 已复活", p["news"]["masked_tokens"] == 235004146,
        str(p["news"]["masked_tokens"]))
    chk("megamath = 3338.4M", p["megamath"]["masked_tokens"] == 3338425637)
    chk("md_math = 2.79M", p["md_math"]["masked_tokens"] == 2790252)
    chk("带来源标记", p["megamath"].get("masked_tokens_source", "").startswith("measured"),
        str(p["megamath"].get("masked_tokens_source")))
except Exception as e:
    chk("权重表可解析", False, repr(e))

print("\n=== 采样器补丁 ===")
src = pathlib.Path("<HOME>/repo/ops/corpus/_masked_sampler.py").read_text(encoding="utf-8")
chk("有 _mask_slice", "_mask_slice" in src)
chk("有 _off_cache", "_off_cache" in src)
chk("旧写法已移除", "if mask is not None and len(mask) >= len(starts):" not in src)
sys.path.insert(0, "<HOME>/repo")
try:
    import ops.corpus._masked_sampler as M
    chk("模块可 import", True)
    chk("MaskedSampler 有 _mask_slice", hasattr(M.MaskedSampler, "_mask_slice"))
except Exception as e:
    chk("模块可 import", False, repr(e))

print("\n=== 掩码偏移表 ===")
offs = list(pathlib.Path("<HOME>/v21/masks").glob("*/offsets.json"))
chk("offsets.json 数量 = 43", len(offs) == 43, str(len(offs)))
modes = {}
for f in offs:
    m = json.loads(f.read_text(encoding="utf-8"))["mode"]
    modes[m] = modes.get(m, 0) + 1
chk("模式分布 global35/mismatch7/single1", modes == {"global": 35, "mismatch": 7,
                                                    "single_shard": 1}, str(modes))

print("\n=== 备份 ===")
for f in ("<HOME>/v21/v21_profiles_v3.v1416.json",
          "<HOME>/repo/config-1_5b.yaml.v1416",
          "<HOME>/repo/ops/corpus/_masked_sampler.py.bak20261106"):
    chk("备份存在 " + f, pathlib.Path(f).is_file())

bad = [x for x in R if not x[0]]
print("\n结论：OK %d · FAIL %d" % (len(R) - len(bad), len(bad)))
sys.exit(1 if bad else 0)
