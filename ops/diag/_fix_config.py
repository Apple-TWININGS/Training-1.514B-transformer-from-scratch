# -*- coding: utf-8 -*-
"""修 config：从 v1416 备份恢复，再整段替换 quota_note（原值是两行标量，不能只换首行）。"""
import pathlib

import yaml

P = pathlib.Path("<HOME>/repo/config-1_5b.yaml")
BAK = pathlib.Path("<HOME>/repo/config-1_5b.yaml.v1416")

s = BAK.read_text(encoding="utf-8")
d = yaml.safe_load(s)
assert d["meta"]["quota"] == "v14.16", d["meta"]["quota"]
print("备份文件可解析，quota =", d["meta"]["quota"])

#: 1) 版本号
old_q = "  quota: v14.16"
assert s.count(old_q) == 1
s = s.replace(old_q, "  quota: v14.17")

#: 2) quota_note 是两行标量，整段替换
old_note_start = "  quota_note: 'v14.16:"
i = s.find(old_note_start)
assert i >= 0, "没找到 quota_note"
j = s.find("'", i + len(old_note_start))
j = s.find("\n", j)
old_block = s[i:j]
print("待替换原文（%d 字符）：\n%s" % (len(old_block), old_block))

new_block = (
    "  quota_note: 'v14.17: profiles_v3 换成实测口径（全局篇偏移 + 亚64 token 过滤）。'\n"
    "    #: 相对 v14.16 变了 14 条：megamath 750->3338M、md_math 14.6->2.8M、\n"
    "    #: math_numina 356.8->58.4M、novel 149.3->510.4M、zh_extra 0->358M、\n"
    "    #: news 0->235M、dl_code 4501->2698M 等；桶内最高轮数 12.95 -> 0.68。\n"
    "    #: v14.16 的说明见 config-1_5b.yaml.v1416 与 git 历史"
)
s = s[:i] + new_block + s[j:]
P.write_text(s, encoding="utf-8")

d2 = yaml.safe_load(P.read_text(encoding="utf-8"))
assert d2["meta"]["quota"] == "v14.17", d2["meta"]["quota"]
assert d2["train"]["tokens"] == 31_000_000_000, d2["train"]["tokens"]
assert d2["train"]["mix"]["decay"]["math"] == 1.5
assert d2["train"]["mix"]["decay"]["instr_seed"] == 3.0
assert d2["model"]["d"] == 2304
print("\n✅ config 修复并校验通过")
print("   quota = %s · tokens = %,d · decay.math = %s · decay.instr_seed = %s"
      .replace("%,d", "{:,}").format(
          d2["meta"]["quota"], d2["train"]["tokens"],
          d2["train"]["mix"]["decay"]["math"],
          d2["train"]["mix"]["decay"]["instr_seed"]))
print("   quota_note =", str(d2["meta"]["quota_note"])[:80], "...")
