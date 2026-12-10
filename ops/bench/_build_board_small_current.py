# -*- coding: utf-8 -*-
"""610 小模型榜（无 API 锚点）：外部开源小模型 + 我们的 SFT 臂，统一语义口径，双面板。"""
import importlib.util, json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH = ROOT/"docs/bench"
spec = importlib.util.spec_from_file_location("bba", ROOT/"ops/bench/_build_board_assets.py")
bba = importlib.util.module_from_spec(spec); spec.loader.exec_module(bba)

# 外部（可复算语义；legacy 行标注）
EXT = [
 ("Qwen2.5-1.5B-Instruct", 483, {}),
 ("Qwen3-1.7B", 480, {}),
 ("Qwen3.5-0.8B-Instruct", 413, {}),
 ("R1-Distill-7B", 425, {}),          # 4096 思考预算（legacy 协议）
 ("Qwen2.5-0.5B-Instruct", 377, {}),
 ("MiniCPM5-1B", 378, {}),            # legacy
 ("MiniCPM4-0.5B", 345, {}),
 ("R1-Distill-1.5B", 277, {}),        # 4096 预算重跑
 ("Hunyuan-0.5B", 243, {}),
 ("Llama-3.2-1B", 238, {}),
 ("Gemma-3-270M", 147, {}),
 ("SmolLM2-360M-Instruct", 99, {}),
 ("OLMo-1B", 45, {}),
]
OURS = [
 ("OSS-1.5B-V3", 313, "v3sft"), ("OSS-1.5B-V7", 305, "v7sft"), ("OSS-1.5B-V4", 303, "v4sft"),
 ("OSS-1.5B-Legal304", 293, "legal304"), ("OSS-1.5B-t2r", 292, "t2r"),
 ("OSS-1.5B-safety305", 291, "safety305"), ("OSS-1.5B-295", 289, "295-chatfix"),
 ("OSS-1.5B-V6", 271, "v6sft"), ("OSS-1.5B-V5", 266, "v5sft"),
]
DM = {"knowledge":87,"reasoning":47,"safety":49,"halluc":14,"eq":18,"creative":30,"code":25,"fmt":15,"english":30,"translation":30,"agent":125,"domain":140}
def dims_of(stem):
    p = ROOT/f".cache/sem_{stem}.json"
    if not p.exists(): return {}
    d = json.loads(p.read_text(encoding="utf-8")).get("610", {})
    dd = d.get("by_dim_semantic") or {}
    return {k: [dd[k], DM[k]] for k in dd if k in DM}
rows = []
EXT_STEM = {
 "Qwen2.5-1.5B-Instruct": "ext_qwen25_1p5b", "Qwen3-1.7B": "ext_qwen3_1p7b",
 "Qwen3.5-0.8B-Instruct": "ext_qwen35-0.8b-instruct", "Qwen2.5-0.5B-Instruct": "ext_qwen25-0.5b-inst",
 "MiniCPM4-0.5B": "ext_minicpm4-0.5b", "R1-Distill-1.5B": "ext_r1-distill-1.5b",
 "Hunyuan-0.5B": "ext_hunyuan-0.5b", "Llama-3.2-1B": "ext_llama-3.2-1b-instruct",
 "Gemma-3-270M": "ext_gemma-3-270m-it", "OLMo-1B": "ext_olmo-1b",
}
for name, total, _ in EXT:
    rows.append({"model": name, "total": total, "n": 610, "rate": round(100*total/610,1),
                 "dims": dims_of(EXT_STEM[name]) if name in EXT_STEM else {}, "ours": False})
for name, total, stem in OURS:
    rows.append({"model": name, "total": total, "n": 610, "rate": round(100*total/610,1), "dims": dims_of(stem), "ours": True})
rows.sort(key=lambda r: -r["total"])
bba.plot_board_twopanel(rows, BENCH/"board610_small.png",
    "610 small-model board — unified semantic (no API anchors; external open models + our 1.5B arms)", top=24, max_ours=9)
bba.write_html(rows, BENCH/"board610_small.html", "610 小模型榜（语义口径，无 API 锚点）", "board610_small.png")
bba.write_xlsx(rows, BENCH/"board610_small.xlsx", "610 小模型榜")
print("rows", len(rows))
