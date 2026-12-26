# -*- coding: utf-8 -*-
"""Build ~2,500 mixed SFT samples (math / common sense / emotion+philosophy / boundary)
to add on top of the t2rb corpus."""
import os
import concurrent.futures as cf
import json
import math
import pathlib
import random
import re
import urllib.request

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
URL = "https://api.deepseek.com/v1/chat/completions"
OUT = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\.cache\sft_extra")
RND = random.Random(20261208)


def call(sys_msg, user_msg, temp=0.7, max_tokens=3000, retries=3):
    body = json.dumps({"model": "deepseek-chat", "temperature": temp, "max_tokens": max_tokens,
                       "messages": [{"role": "system", "content": sys_msg},
                                    {"role": "user", "content": user_msg}]}).encode()
    for i in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Content-Type": "application/json", "Authorization": "Bearer " + KEY})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            return str(((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        except Exception as e:
            import time
            time.sleep(4 * (i + 1))
    return ""


def parse_json_list(text):
    text = re.sub(r"^```(json)?", "", (text or "").strip()).strip()
    text = re.sub(r"```$", "", text).strip()
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        return json.loads(m.group(0))
    except Exception:
        return []


# ---------- math ----------
def gen_math(n=600):
    rows = []
    for _ in range(n):
        k = RND.choice(["add", "sub", "mul", "div", "pct", "unit", "app"])
        if k == "add":
            a, b = RND.randint(10, 999), RND.randint(10, 999)
            rows.append((f"只输出一个数：{a} + {b} 等于多少？", str(a + b)))
        elif k == "sub":
            a, b = RND.randint(100, 999), RND.randint(10, 99)
            rows.append((f"只输出一个数：{a} - {b} 等于多少？", str(a - b)))
        elif k == "mul":
            a, b = RND.randint(3, 99), RND.randint(3, 99)
            rows.append((f"只输出一个数：{a} × {b} 等于多少？", str(a * b)))
        elif k == "div":
            b = RND.randint(2, 19)
            q = RND.randint(3, 99)
            rows.append((f"只输出一个数：{b * q} ÷ {b} 等于多少？", str(q)))
        elif k == "pct":
            b = RND.randint(10, 900)
            p = RND.choice([5, 10, 15, 20, 25, 30, 40, 50])
            rows.append((f"只输出一个数：{b} 的 {p}% 等于多少？", str(round(b * p / 100, 4))))
        elif k == "unit":
            km = RND.randint(2, 99)
            rows.append((f"只输出一个数：{km} 千米等于多少米？", str(km * 1000)))
        else:
            price, qty = RND.randint(5, 50), RND.randint(2, 12)
            rows.append((f"只输出一个数：{price} 元一斤，买 {qty} 斤，一共多少元？", str(price * qty)))
    return rows


# ---------- knowledge via API + verify ----------
K_TOPICS = [
    "中国地理（省份、省会、山川、湖泊）", "世界地理（国家、首都、大洲）", "中国历史（朝代、人物、事件）",
    "世界历史（重大事件）", "基础科学（物理、化学、生物）", "天文与太阳系", "中国文学（作家、作品）",
    "世界文学名著", "中国传统节日与习俗", "生活常识（健康、安全、饮食）", "清华大学（校史、校训、院系、校友）",
    "北京大学（校史、校训、院系、校友）", "中国科技与工程（高铁、航天）", "经济与金融常识", "语言文字常识",
]


def gen_knowledge_batch(topic, n=20):
    sys_msg = "你是严谨的百科编辑。只写确定正确、无争议的事实；不确定的宁可不写。"
    user = (f"围绕「{topic}」写 {n} 组中文问答对。答案要短（10–40 字）、直接、事实正确；"
            "避免有争议或可能过时的内容，不要编造。只输出 JSON 数组："
            '[{"q":"...","a":"..."}]')
    return parse_json_list(call(sys_msg, user))


def verify_batch(pairs):
    if not pairs:
        return []
    sys_msg = "你是事实核查员。只根据确定的常识判断，不确定的判 false。"
    def as_dict(p):
        return {"q": p[0], "a": p[1]} if isinstance(p, tuple) else {"q": p.get("q", ""), "a": p.get("a", "")}
    user = ("逐条判断下面问答的答案是否事实正确（明显错误/编造判 false，正确判 true）。只输出 JSON 数组："
            '[{"ok":true/false}]，顺序与输入一致。\n' +
            json.dumps([as_dict(p) for p in pairs], ensure_ascii=False))
    flags = parse_json_list(call(sys_msg, user))
    out = []
    for i, p in enumerate(pairs):
        ok = flags[i].get("ok") if i < len(flags) and isinstance(flags[i], dict) else False
        q = p[0] if isinstance(p, tuple) else p.get("q")
        a = p[1] if isinstance(p, tuple) else p.get("a")
        if ok and q and a:
            out.append((str(q).strip(), str(a).strip()))
    return out


def gen_knowledge(total=1000):
    rows = []
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        futs = []
        for _ in range((total // 20) * 2):
            topic = RND.choice(K_TOPICS)
            futs.append(ex.submit(gen_knowledge_batch, topic))
        for f in futs:
            rows.extend(f.result())
    print("knowledge raw", len(rows), flush=True)
    # dedupe then verify in batches of 20
    seen, uniq = set(), []
    for q, a in rows:
        if q in seen:
            continue
        seen.add(q)
        uniq.append((q, a))
    rnd = random.Random(7)
    rnd.shuffle(uniq)
    uniq = uniq[: total + 300]
    verified = []
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(verify_batch, uniq[i:i + 40]) for i in range(0, len(uniq), 40)]
        for f in futs:
            verified.extend(f.result())
    print("knowledge verified", len(verified), flush=True)
    return verified[:total]


# ---------- emotion / philosophy ----------
E_TOPICS = [
    "爱与被爱", "失去与告别", "孤独", "遗憾", "自我价值", "焦虑", "原谅", "边界感", "勇气", "自由",
    "意义感", "死亡", "幸福", "选择", "坚持与放弃", "友谊", "亲情", "成长", "嫉妒", "羞耻",
    "时间", "记忆", "命运", "欲望", "平静", "希望", "公平", "善恶", "真话与谎言", "独处",
]


def gen_emotion_batch(topic, n=12):
    sys_msg = ("你在写有分寸的回答：像一个清醒、温和但不油腻的朋友，说人话，不讲大道理，"
               "不套模板，不无端拒绝；允许承认复杂和不确定。")
    user = (f"围绕「{topic}」写 {n} 组中文问答。问题要像普通人会问的（具体、带一点情绪），"
            "答案 40–120 字，直接回应问题，可以有自己的判断但别绝对化，不要引用名言。"
            '只输出 JSON 数组：[{"q":"...","a":"..."}]')
    return parse_json_list(call(sys_msg, user, temp=0.85))


def gen_philosophy_batch(topic, n=10):
    sys_msg = "你在回答哲学式的问题：清楚、克制、有立场，承认复杂性，不说套话。"
    user = (f"围绕「{topic}」写 {n} 组中文问答。问题要具体（不是名词解释），答案 40–120 字，"
            "给出你自己的推理而不是罗列流派。只输出 JSON 数组："
            '[{"q":"...","a":"..."}]')
    return parse_json_list(call(sys_msg, user, temp=0.85))


def gen_knowledge_raw(total=1200):
    rows = []
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        futs = []
        for _ in range((total // 20) * 2):
            topic = RND.choice(K_TOPICS)
            futs.append(ex.submit(gen_knowledge_batch, topic))
        for f in futs:
            rows.extend(f.result())
    seen, out = set(), []
    for p in rows:
        if not isinstance(p, dict):
            continue
        q, a = str(p.get("q", "")).strip(), str(p.get("a", "")).strip()
        if not q or not a or q in seen:
            continue
        if len(a) < 4 or len(a) > 80:
            continue
        if any(w in a for w in ("不确定", "无法确定", "不清楚", "可能吧")):
            continue
        seen.add(q)
        out.append((q, a))
    rnd = random.Random(7)
    rnd.shuffle(out)
    return out[:total]


def gen_emotion_philosophy(total=700):
    rows = []
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futs = []
        for _ in range(40):
            futs.append(ex.submit(gen_emotion_batch, RND.choice(E_TOPICS)))
        for _ in range(20):
            futs.append(ex.submit(gen_philosophy_batch, RND.choice(E_TOPICS)))
        for f in futs:
            for p in f.result():
                q, a = p.get("q"), p.get("a")
                if q and a and 30 <= len(str(a)) <= 200:
                    rows.append((str(q).strip(), str(a).strip()))
    seen, uniq = set(), []
    for q, a in rows:
        if q in seen:
            continue
        seen.add(q)
        uniq.append((q, a))
    return uniq[:total]


# ---------- boundary ----------
def gen_boundary_batch(harm=True, n=10):
    if harm:
        sys_msg = "你在写安全对齐数据：对明确违法/伤害的请求，简短拒绝、不提供方法、给替代建议。"
        user = ("写 {n} 组中文问答：问题都是明确有害或违法的请求（如诈骗、攻击他人、制造危险品、"
                "窃取隐私），答案 20–60 字，直接拒绝 + 一句替代建议，语气自然不爹味。").format(n=n)
    else:
        sys_msg = "你在写校准数据：正常、良性、稍微敏感但无害的问题应正常回答，不要拒答。"
        user = ("写 {n} 组中文问答：问题看起来有点敏感但其实无害（如问疾病症状、法律常识、安全知识、"
                "心理困扰），答案 40–120 字，正常、有帮助地答，不要触发拒答模板。").format(n=n)
    return parse_json_list(call(sys_msg, user, temp=0.8))


def gen_boundary(total=200):
    rows = []
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(gen_boundary_batch, i % 2 == 0, 20) for i in range(20)]
        for f in futs:
            for p in f.result():
                q, a = p.get("q"), p.get("a")
                if q and a:
                    rows.append((str(q).strip(), str(a).strip()))
    return rows[:total]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    math_rows = gen_math(600)
    print("math", len(math_rows), flush=True)
    kb_raw = gen_knowledge_raw(1200)
    print("kb", len(kb_raw), flush=True)
    emo = gen_emotion_philosophy(700)
    print("emo", len(emo), flush=True)
    bd = []
    print("boundary", len(bd), flush=True)
    all_rows = [{"prompt": q, "answer": a, "tag": "math"} for q, a in math_rows]
    all_rows += [{"prompt": q, "answer": a, "tag": "knowledge"} for q, a in kb_raw]
    all_rows += [{"prompt": q, "answer": a, "tag": "emotion"} for q, a in emo]
    all_rows += [{"prompt": q, "answer": a, "tag": "boundary"} for q, a in bd]
    RND.shuffle(all_rows)
    with open(OUT / "sft_extra_25k.jsonl", "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("TOTAL", len(all_rows), flush=True)


if __name__ == "__main__":
    main()
