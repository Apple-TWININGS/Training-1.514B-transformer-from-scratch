# -*- coding: utf-8 -*-
"""把 533 道 bench 按「能不能靠换题解决」分成四类，并单独核对 regs 的设计性质。

分类规则（可证伪，写死在代码里）：
  A 题面被见过   prompt 侧重叠 ≥50%           -> 必须换题
  B 开卷同源     src 属于 regs                -> 需核对 SFT 里是"原文"还是"原文+问答"
  C 知识题       prompt <50% 且 answer ≥30%   -> 保留，报告注明"偏高估"
  D 假阳性       其余                          -> 不动

额外：对 C/D 里 5-gram ≤10 的短题打 `short` 标记，提示人工看一眼。
"""
import json
import pathlib

N = 5
detail = json.loads(pathlib.Path("/root/_sft_leak_detail.json").read_text(encoding="utf-8"))

A, B, C, D = [], [], [], []
for x in detail:
    x = dict(x)
    x["short"] = x["ngram"] <= 10
    src = x["src"]
    if src.endswith("regs"):
        B.append(x)
    elif x["r_prompt"] >= 0.50:
        A.append(x)
    elif x["r_answer"] >= 0.30:
        C.append(x)
    else:
        D.append(x)

def show(name, rows):
    print("\n=== %s：%d 题 ===" % (name, len(rows)))
    for x in sorted(rows, key=lambda y: -y["ratio"])[:30]:
        print("  %4.0f%% (p%2.0f%%/a%2.0f%%) n=%-3d %-22s %s"
              % (100 * x["ratio"], 100 * x["r_prompt"], 100 * x["r_answer"],
                 x["ngram"], x["src"].split("/")[0] + " " + str(x["qid"]),
                 x["q"][:46]))

show("A 题面被见过 → 必须换题", A)
show("B 开卷同源（regs） → 核对 SFT 是原文还是问答", B)
show("C 知识题 → 保留但要标注", C)
show("D 假阳性 → 不动", D)

#: ── 核对 regs：SFT 里 id_regs 的条目到底是"原文"还是"原文+问答" ──
print("\n\n=== regs 核查：SFT 里 id_regs 条目形态 ===")
d = json.loads(pathlib.Path("/root/autodl-tmp/sft/pair_v9.json").read_text(encoding="utf-8"))
regs = [it for it in d["sft"] if it.get("tag") == "id_regs"]
print("id_regs 条数 =", len(regs))
for it in regs[:3]:
    print("  prompt:", str(it.get("prompt"))[:140].replace("\n", " "))
    print("  answer:", str(it.get("answer"))[:140].replace("\n", " "))
    print()

out = {"A_must_swap": A, "B_regs_openbook": B, "C_knowledge": C, "D_false_positive": D,
       "counts": {"A": len(A), "B": len(B), "C": len(C), "D": len(D)}}
pathlib.Path("/root/_bench_audit_v1.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("汇总：", out["counts"])
print("写出 /root/_bench_audit_v1.json")
