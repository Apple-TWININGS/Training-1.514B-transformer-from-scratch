# -*- coding: utf-8 -*-
"""生产版格式约束专项核查（只读）：字数上下限 / 条数 / 只输出，以及遵守率。

上一版把 "不少于 1500 字" 误匹配成 "少于 1500 字" 的上限约束，导致"遵守率 0.07%"是假数，
这里把上限/下限拆开，分别统计。
"""
import json
import re
import sys

UP = re.compile(r"(不超过|不多于|至多|最多|限)\s*(\d{1,5})\s*(?:个)?(?:字|汉字|字符)")
UP2 = re.compile(r"(\d{1,5})\s*(?:个)?(?:字|汉字|字符)\s*(?:以内|之内|以下)")
LOW = re.compile(r"(不少于|至少|不低于)\s*(\d{1,5})\s*(?:个)?(?:字|汉字|字符)")
LOW2 = re.compile(r"(\d{1,5})\s*(?:个)?(?:字|汉字|字符)\s*(?:以上)")
CNT = re.compile(r"(?:分|列|写|给|输出|用)\s*(\d{1,2})\s*(?:点|条|项|个要点|个方面|句|行)")
ONLY = re.compile(r"(只输出|仅输出|不要解释|无需解释|不要任何解释|直接给出答案|不要分析)")
NUM = re.compile(r"(?m)^\s*(?:\d{1,2}\s*[、.．)）]|[-*•]\s)")
PERIOD = re.compile(r"[。！？!?]")


def run(path, name):
    d = json.loads(open(path, "rb").read().decode("utf-8"))
    rows = d["sft"]
    n = len(rows)
    up_n = up_ok = low_n = low_ok = cnt_n = cnt_ok = 0
    only_n = only_len = 0
    up_fail_ex = []
    for r in rows:
        u = r.get("prompt") or ""
        a = r.get("answer") or ""
        la = len(a)
        m = UP.search(u) or UP2.search(u)
        if m:
            up_n += 1
            lim = int(m.group(2)) if m.re is UP else int(m.group(1))
            if la <= lim * 1.1 + 10:
                up_ok += 1
            elif len(up_fail_ex) < 5:
                up_fail_ex.append([u[:60], la, lim])
        m2 = LOW.search(u) or LOW2.search(u)
        if m2:
            low_n += 1
            lim2 = int(m2.group(2)) if m2.re is LOW else int(m2.group(1))
            if la >= lim2 * 0.9:
                low_ok += 1
        m3 = CNT.search(u)
        if m3:
            k = int(m3.group(1))
            if 2 <= k <= 20:
                cnt_n += 1
                if abs(len(NUM.findall(a)) - k) <= 0:
                    cnt_ok += 1
        if ONLY.search(u):
            only_n += 1
            only_len += la
    res = {"name": name, "n": n,
           "upper_limit_n": up_n, "upper_ok": up_ok,
           "upper_ok_share": round(up_ok / max(up_n, 1) * 100, 2),
           "lower_limit_n": low_n, "lower_ok": low_ok,
           "lower_ok_share": round(low_ok / max(low_n, 1) * 100, 2),
           "count_constraint_n": cnt_n, "count_exact_ok": cnt_ok,
           "count_ok_share": round(cnt_ok / max(cnt_n, 1) * 100, 2),
           "only_output_n": only_n,
           "only_output_avg_len": round(only_len / max(only_n, 1), 1),
           "upper_fail_examples": up_fail_ex}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__":
    out = {}
    for p, nm in [("/root/autodl-tmp/sft/pair_industrial_fmt_rules_c50k.json", "industrial"),
                  ("/root/autodl-tmp/sft/pair_code_fmt.json", "code")]:
        out[nm] = run(p, nm)
        sys.stdout.flush()
    json.dump(out, open("/tmp/sft_audit/fmt_check.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
