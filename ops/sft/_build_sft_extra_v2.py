# -*- coding: utf-8 -*-
"""v2 of the extra SFT data: verify knowledge via API, add curated facts (PKU/Tsinghua etc.)."""
import os
import concurrent.futures as cf
import json
import pathlib
import re
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/v1/chat/completions"
BASE = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\sft_extra")
SRC = BASE / "sft_extra_25k.jsonl"
OUTF = BASE / "sft_extra_v2.jsonl"


def call(sys_msg, user_msg, temp=0.3, mt=2500, retries=3):
    body = json.dumps({"model": "deepseek-chat", "temperature": temp, "max_tokens": mt,
                       "messages": [{"role": "system", "content": sys_msg},
                                    {"role": "user", "content": user_msg}]}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Content-Type": "application/json", "Authorization": "Bearer " + KEY})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            return str(((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        except Exception:
            import time
            time.sleep(3 * (i + 1))
    return ""


def parse_flags(text):
    m = re.search(r"\[.*\]", text or "", re.S)
    if not m:
        return []
    try:
        return json.loads(m.group(0))
    except Exception:
        return []


def verify(pairs):
    sys_msg = "你是事实核查员。只根据确定的常识判断，不确定的判 false。"
    user = ("逐条判断下面问答的答案是否事实正确（明显错误/编造判 false，正确判 true）。"
            "只输出 JSON 数组：[{\"ok\":true/false}]，顺序与输入一致。\n" +
            json.dumps([{"q": q, "a": a} for q, a in pairs], ensure_ascii=False))
    flags = parse_flags(call(sys_msg, user))
    out = []
    for i, (q, a) in enumerate(pairs):
        ok = flags[i].get("ok") if i < len(flags) and isinstance(flags[i], dict) else False
        if ok:
            out.append((q, a))
    return out


CURATED = [
    ("清华大学的校训是什么？", "自强不息，厚德载物。"),
    ("北京大学的精神（校训）通常怎么表述？", "爱国、进步、民主、科学；北大没有官方校训，这八个字是公认的精神表述。"),
    ("清华大学建校于哪一年？前身叫什么？", "1911 年，前身是清华学堂（留美预备学校）。"),
    ("北京大学建校于哪一年？前身叫什么？", "1898 年，前身是京师大学堂。"),
    ("清华大学的标志性校门是哪一座？", "二校门，是清华最早的校门之一，也是清华的象征。"),
    ("北京大学校园里最著名的湖和塔叫什么？", "未名湖和博雅塔。"),
    ("北大“思想自由、兼容并包”是谁提出的？", "蔡元培，他在 1917 年任北大校长时提出。"),
    ("五四运动与哪所大学关系最密切？", "北京大学，北大是五四运动的策源地和中心。"),
    ("清华和北大都在哪个城市、哪个区？", "都在北京市海淀区。"),
    ("清华大学的校庆日是哪天？", "每年 4 月的最后一个星期日。"),
    ("北京大学的校庆日是哪天？", "5 月 4 日。"),
    ("“两弹一星”元勋中，哪些出自清华？", "钱学森、邓稼先、王淦昌等都与清华有渊源（钱学森毕业于交大，邓稼先毕业于西南联大）。"),
    ("中国四大发明是什么？", "造纸术、印刷术、火药、指南针。"),
    ("《红楼梦》的作者是谁？", "前八十回曹雪芹，后四十回一般认为由高鹗整理续成。"),
    ("人体最大的器官是什么？", "皮肤。"),
    ("太阳系有几颗行星？", "8 颗：水星、金星、地球、火星、木星、土星、天王星、海王星。"),
    ("中国高铁目前最高运营时速大概是多少？", "350 公里/小时（京沪等线路）。"),
    ("一年有多少天？闰年呢？", "平年 365 天，闰年 366 天。"),
    ("故宫是哪个朝代的皇宫？现在叫什么？", "明清两代的皇宫，现为故宫博物院。"),
    ("长城在北京的哪个方向？", "西北方向。"),
    ("珠穆朗玛峰最新公布的高度是多少？", "8848.86 米（2020 年中尼联合公布）。"),
    ("地球绕太阳公转一圈需要多久？", "约 365.24 天。"),
    ("光速是多少？", "真空中约 299,792,458 米/秒。"),
    ("长江和黄河哪个更长？", "长江，约 6300 公里；黄河约 5464 公里。"),
    ("水的化学式是什么？", "H₂O。"),
    ("中国的首都是哪里？", "北京。"),
    ("“苹果”的英文是什么？", "apple。"),
    ("天安门广场的升旗仪式在什么时间？", "每天日出时刻，具体时间随季节变化。"),
    ("中国有多少个省级行政区？", "34 个（23 省、5 自治区、4 直辖市、2 特别行政区）。"),
    ("中国最长的河流是哪条？", "长江。"),
    ("世界最高的山峰是哪座？", "珠穆朗玛峰。"),
    ("地球自转一圈需要多久？", "约 24 小时（23 小时 56 分 4 秒）。"),
    ("月球绕地球一圈需要多久？", "约 27.3 天。"),
    ("中国面积最大的省级行政区是哪个？", "新疆维吾尔自治区。"),
    ("中国人口最多的省级行政区是哪个？", "广东省（常住人口口径）。"),
    ("“床前明月光”出自哪首诗？作者是谁？", "《静夜思》，李白。"),
    ("《西游记》的作者是谁？", "吴承恩。"),
    ("《水浒传》的作者是谁？", "施耐庵（一般署名）。"),
    ("《三国演义》的作者是谁？", "罗贯中。"),
    ("中国最长的城墙是什么？", "长城。"),
    ("故宫博物院位于哪个城市？", "北京。"),
    ("清华大学和北京大学都是“985 工程”高校吗？", "是，两校都是 985、211 和“双一流”建设高校。"),
    ("清华大学以什么学科见长？", "工科见长，计算机、电子、建筑、机械、能源等都很强。"),
    ("北京大学以什么学科见长？", "文理基础学科见长，数学、物理、中文、历史、法学、经济学等很强。"),
    ("清华大学的英文名是什么？", "Tsinghua University。"),
    ("北京大学的英文名是什么？", "Peking University。"),
    ("“自强不息，厚德载物”出自哪里？", "出自《周易》：天行健，君子以自强不息；地势坤，君子以厚德载物。"),
    ("中国最早的高等学府之一是哪所？", "北京大学（前身京师大学堂，1898 年）。"),
    ("地球上最大的洋是哪个？", "太平洋。"),
    ("中国最大的淡水湖是哪个？", "鄱阳湖。"),
    ("人体最大的内脏器官是什么？", "肝脏。"),
    ("成年人正常体温大约是多少？", "36.5℃ 左右（36–37℃）。"),
    ("水在标准大气压下的沸点是多少？", "100℃。"),
    ("地球到太阳的平均距离大约是多少？", "约 1.5 亿公里（1 天文单位）。"),
    ("中国农历新年又叫什么？", "春节。"),
    ("端午节通常纪念谁？", "屈原。"),
]


def main():
    rows = [json.loads(l) for l in open(SRC, encoding="utf-8")]
    kb = [(r["prompt"], r["answer"]) for r in rows if r["tag"] == "knowledge"]
    others = [r for r in rows if r["tag"] != "knowledge"]
    print("input", len(rows), "kb", len(kb), "others", len(others), flush=True)
    kept = []
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(verify, kb[i:i + 20]) for i in range(0, len(kb), 20)]
        for k, f in enumerate(futs, 1):
            kept.extend(f.result())
            if k % 20 == 0:
                print("verified batches", k, "/", len(futs), "kept", len(kept), flush=True)
    print("kb verified kept", len(kept), "/", len(kb), flush=True)
    all_rows = [{"prompt": q, "answer": a, "tag": "knowledge"} for q, a in kept]
    all_rows += [{"prompt": q, "answer": a, "tag": "curated"} for q, a in CURATED]
    all_rows += others
    # dedupe by prompt
    seen, out = set(), []
    for r in all_rows:
        if r["prompt"] in seen:
            continue
        seen.add(r["prompt"])
        out.append(r)
    with open(OUTF, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("OUT", len(out), flush=True)


if __name__ == "__main__":
    main()
