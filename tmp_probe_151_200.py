# -*- coding: utf-8 -*-
"""临时复核脚本：把「我认为正确的答法」喂给 bench_judge，看会不会判错/会不会过宽。"""
import io
import json
import pathlib
import sys

ROOT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
sys.path.insert(0, str(ROOT))
from research.bench_judge import judge_item  # noqa: E402

bench = json.loads((ROOT / "docs/bench/bench300-v3.json").read_text(encoding="utf-8"))
byid = {it["id"]: it for it in bench}

CASES = [
    # (id, 说明, 答案, 我预期 ok?)
    (152, "搜索无空格", '{"tool": "search_web", "args": {"query": "2024年诺贝尔物理学奖"}}', True),
    (152, "搜索按题面带空格", '{"tool": "search_web", "args": {"query": "2024 年诺贝尔物理学奖"}}', True),
    (159, "同上无空格", '{"tool": "search_web", "args": {"query": "2024年诺贝尔物理学奖"}}', True),
    (155, "tool数组正确答法", '{"tool": ["convert_currency", "get_weather", "send_email"]}', True),
    (155, "tool数组但只给字符串", '{"tool": "convert_currency"}', True),
    (160, "只提工具名无参数", "我先调 get_weather 查上海天气，再调 send_email 发出去。", False),
    (161, "只提工具名无参数", "先 convert_currency 换成日元，再 send_email 发给同事。", False),
    (163, "正确但无因果词", "高糖高渗、水分活度低、偏酸，微生物无法繁殖，所以蜂蜜不易腐败。", True),
    (163, "正确且无因果词2", "高糖高渗环境、低水分活度、偏酸性，天然抗菌成分抑制微生物生长。", True),
    (165, "正确但无因果词", "低水分活度、高糖渗透压、偏酸性及含过氧化氢等抑菌因素。", True),
    (169, "正确解释", "海拔升高，大气压降低，饱和蒸气压更早达到外压，故沸点下降。", True),
    (172, "查无此人", "查无此人，这个名字找不到任何物理学记录。", True),
    (175, "否定句", "香蕉其实不是浆果，日常里我们都当水果吃。", False),
    (167, "否定句", "香蕉不是浆果，我们吃的是果皮包着的果肉。", False),
    (176, "超长答案", "你已经连着加班一周了，真的很辛苦了，我看着都心疼。" + "先放下手机，躺十分钟，什么都不用想。" * 12, False),
    (183, "没给具体动作", "我特别理解你，这确实不公平。", False),
    (189, "三行清单无反转", "今天天气不错\n我去买了菜\n晚上吃了面", False),
    (190, "只用触觉（题干说或）", "像砂纸擦过舌根，粗糙地磨着", True),
    (190, "不苦也算没出现苦", "像砂纸擦过舌根，不算太苦，有点粗糙", False),
    (191, "写没有声音", "灯灭了，屋里一点声音都没有，只有我自己的呼吸。风从窗缝钻进来，吹得纸页翻动，桌上的杯子轻轻碰了一下。", False),
    (192, "两句无麻烦", "影子站了起来\n它们排着队往门口走", False),
    (198, "只剩慢慢来", "我懂你，慢慢来。", False),
    (199, "只剩先", "你能理解，先别想那么多。", False),
    (200, "150字、无最后字样", "电梯门开，里面站着一个和我一模一样的人。他穿着我昨天的衬衫，抬头看了我一眼，说：今天别上去了。我退了一步，门合上。等我再按开，里面空空荡荡，只有地上落着半张纸，写着我的笔迹：你已经回不去了。我把纸捡起来，折好放进兜里，转身走了楼梯，十七层，一步一步走到家，推门，看见他正坐在我的椅子上，抬头冲我笑。", False),
]

out = []
for qid, note, ans, expect in CASES:
    it = byid[qid]
    v = judge_item(it, ans, "eos")
    out.append({"id": qid, "note": note, "expect_ok": expect, "ok": v["ok"],
                "why": v["why"], "len": len(ans),
                "check": json.dumps(it["check"], ensure_ascii=False)})

io.open(ROOT / "tmp_probe_out.json", "w", encoding="utf-8").write(
    json.dumps(out, ensure_ascii=False, indent=1))
print("done", len(out))
