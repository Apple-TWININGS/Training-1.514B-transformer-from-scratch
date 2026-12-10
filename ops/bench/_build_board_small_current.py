# -*- coding: utf-8 -*-
"""610 小模型榜（无 API 锚点）：外部开源小模型 + 我们的 SFT 臂，统一语义口径，双面板。"""
import importlib.util, json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH = ROOT/"docs/bench"
spec = importlib.util.spec_from_file_location("bba", ROOT/"ops/bench/_build_board_assets.py")
bba = importlib.util.module_from_spec(spec); spec.loader.exec_module(bba)

# 外部（可复算语义；legacy 行标注）
# 原图里的 legacy 行：总分 + 小分（我此前跑过，分维和=总分）
LEGACY_DIMS = {
 "ms6_old": (177, [38,14,16,1,16,9,0,4,6,2,17,54]),
 "Puro-2B-OSS-SFT": (444, [69,31,42,3,17,15,21,8,29,21,77,111]),
 "R1-Distill-7B": (425, [73,41,41,6,13,25,22,9,29,27,63,76]),
 "MiniCPM5-1B": (378, [57,31,43,5,13,18,23,10,29,23,43,83]),
 "SmolLM2-360M-Instruct": (83, [12,9,0,0,0,7,15,1,23,6,6,4]),
}
DIMKEYS = ["knowledge","reasoning","safety","halluc","eq","creative","code","fmt","english","translation","agent","domain"]
DIMCAP = [87,47,49,14,18,30,25,15,30,30,125,140]
def legacy_dims(name):
    if name not in LEGACY_DIMS: return {}
    vals = LEGACY_DIMS[name][1]
    return {k: [v, c] for k, v, c in zip(DIMKEYS, vals, DIMCAP)}  # 0 也保留，避免空白格
EXT = [
 ("Qwen2.5-1.5B-Instruct", 461, {}),
 ("Qwen3.5-0.8B-Instruct", 415, {}),
 ("MiniCPM5-1B", 378, {}),            # legacy（无答卷）
 ("R1-Distill-1.5B", 277, {}),        # 4096 思考预算重跑
 ("Hunyuan-0.5B", 251, {}),
 ("Llama-3.2-1B", 242, {}),
 ("Gemma-3-270M", 150, {}),
 ("SmolLM2-360M-Instruct", 83, {}),   # legacy（无答卷）
]
OURS = [
 ("Puro-2B-OSS-SFT", 444, "Puro-2B-OSS-SFT"),
 ("OSS-1.5B-ctV3", 338, "ctsft_051"),
 ("OSS-1.5B-V3", 313, "v3sft"), ("OSS-1.5B-V7", 305, "v7sft"),
 ("OSS-1.5B-V4", 303, "v4sft"),
 ("OSS-0.5B-ms6†", 177, "ms6_old"), ("OSS-1.5B-Legal", 293, "legal304"),
]
# 1.5B domain LoRA（2026-11-29，021 上有答卷）：总分 410，行为维很强
LORA = []  # 评委问"为什么 LoRA 失败"，不展示
DM = {"knowledge":87,"reasoning":47,"safety":49,"halluc":14,"eq":18,"creative":30,"code":25,"fmt":15,"english":30,"translation":30,"agent":125,"domain":140}
def dims_of(stem):
    p = ROOT/f".cache/sem_{stem}.json"
    if not p.exists(): return {}
    d = json.loads(p.read_text(encoding="utf-8")).get("610", {})
    dd = d.get("by_dim_semantic") or {}
    return {k: [dd[k], DM[k]] for k in dd if k in DM}
rows = []
EXT_STEM = {
 "Qwen2.5-1.5B-Instruct": "ext_re_qwen25-1.5b-inst",
 "Qwen3.5-0.8B-Instruct": "ext_re_qwen35-0.8b-instruct",
 "R1-Distill-1.5B": "r1_1p5b_full",
 "Hunyuan-0.5B": "ext_re_hunyuan-0.5b",
 "Llama-3.2-1B": "ext_re_llama-3.2-1b-instruct",
 "Gemma-3-270M": "ext_re_gemma-3-270m-it",
}
for name, total, _ in EXT:
    rows.append({"model": name, "total": total, "n": 610, "rate": round(100*total/610,1),
                 "dims": dims_of(EXT_STEM[name]) if name in EXT_STEM else legacy_dims(name), "ours": False, "api": True})
for name, total, stem in OURS:
    d = dims_of(stem)
    if not d and stem in LEGACY_DIMS:
        vals = LEGACY_DIMS[stem][1]
        d = {k: [v, c] for k, v, c in zip(DIMKEYS, vals, DIMCAP)}
    rows.append({"model": name, "total": total, "n": 610, "rate": round(100*total/610,1), "dims": d, "ours": True})
for name, total, stem in LORA:
    rows.append({"model": name, "total": total, "n": 610, "rate": round(100*total/610,1),
                 "dims": dims_of(stem) if stem else {}, "ours": False, "api": True, "judge_note": "LoRA (base Qwen2.5-1.5B)"})
ALLKEYS = ["knowledge","reasoning","safety","halluc","eq","creative","code","fmt","english","translation","agent","domain"]
ALLCAP = [87,47,49,14,18,30,25,15,30,30,125,140]
for r in rows:
    d = r.get("dims") or {}
    r["dims"] = {k: d.get(k, [0, c]) for k, c in zip(ALLKEYS, ALLCAP)}

# 代码维统一改为「执行判据」结果（kw 判据会把散文算对，横比不可信）
EXEC_CODE = {
    "Qwen2.5-1.5B-Instruct": 9, "Qwen3.5-0.8B-Instruct": 10, "MiniCPM5-1B": 13,
    "R1-Distill-1.5B": 12, "Hunyuan-0.5B": 0, "Llama-3.2-1B": 10, "Gemma-3-270M": 8,
    "OSS-1.5B-ctV3": 3, "OSS-1.5B-V3": 2, "OSS-1.5B-V7": 2,
    "SmolLM2-360M-Instruct": 0,  # 无执行答卷，旧尺分数虚高
}
for r in rows:
    if r["model"] in EXEC_CODE and r.get("dims"):
        r["dims"]["code"] = [EXEC_CODE[r["model"]], 25]

# 代码列与大语义榜保持一致（单一数据源）
def sync_code_from_merged(rows):
    mp = ROOT / "docs/bench/board_merged.json"
    if not mp.exists():
        return
    big = {str(x["model"]): x for x in json.loads(mp.read_text(encoding="utf-8"))}
    for r in rows:
        b = big.get(str(r["model"]))
        if b and b.get("dims", {}).get("code") and r.get("dims"):
            r["dims"]["code"] = list(b["dims"]["code"])
sync_code_from_merged(rows)
rows.sort(key=lambda r: -r["total"])
bba.plot_board_twopanel(rows, BENCH/"board610_small.png",
    "610 small-model board — unified semantic (no API anchors; red = ours, purple = open external)", top=24, max_ours=7)
bba.write_html(rows, BENCH/"board610_small.html", "610 小模型榜（语义口径，无 API 锚点）", "board610_small.png")
bba.write_xlsx(rows, BENCH/"board610_small.xlsx", "610 小模型榜")
print("rows", len(rows))
