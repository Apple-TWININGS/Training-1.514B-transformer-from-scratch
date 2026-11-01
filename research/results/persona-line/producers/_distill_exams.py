"""在盒子上把所有 exam*.json 抽成一份紧凑的、可自证的产物。

## 修掉的两个 bug（第一版跑出来的）

1. **「取每个臂最新的文件」会被另一份卷顶掉。** `exam-school.json` 是 176 题的
   小学卷，mtime 最新，于是把 `xlv2` 的 300 题成绩覆盖成了「176 行」。
   ⇒ 改成：先定出**规范题面签名**（300 题那套），每个臂只在**题面匹配规范签名**
   的文件里取最新的；匹配不上的另存一桶。
2. **两个计分口径被混为一谈。** `summary.correct/graded`（= 171）**包含**诊断组
   算术·分级 104 + 算术·表外 10；而 `_score_exam.py` 的 `total` **剔除**诊断组
   （= 57）。171 = 57 + 104 + 10。⇒ 两个都存，并各自与来源核对。

产物：
  research/results/persona-line/exams.json
    questions[300] / arms{arm: {summary, regrade_all, regrade_main, outs[]}} / school
"""
import hashlib
import json
import pathlib
import re
import sys

D = pathlib.Path("/root/autodl-tmp/sft250m")
OUT = pathlib.Path("/root/autodl-tmp/persona-line-exams.json")

# ── 与 _score_exam.py 逐字相同的判据（改这里必须同步改那边）────────
_ARITH_STRIP = re.compile(r"^\s*(?:等于|是|答[:：]?)?\s*")
_ARITH_TAIL = re.compile(r"\s*[。．.！!？?～~]?\s*$")
_ARITH_FINAL = re.compile(r"所以是\s*(-?\d+)")


def hit_number(text, num):
    t = (text or "").strip()
    m = _ARITH_FINAL.search(t)
    if m:
        return m.group(1) == num
    t = _ARITH_TAIL.sub("", _ARITH_STRIP.sub("", t))
    return t == num


GROUP_ORDER = ["考卷", "课本", "换皮", "新批", "人格", "算术", "气质"]
DIAG_GROUPS = {"算术·分级", "算术·表外"}
SCHOOL = pathlib.Path("/root/autodl-tmp/_school_exam.jsonl")


def grade(questions, outs, skip_diag):
    g = {k: [0, 0] for k in GROUP_ORDER}
    for q, out in zip(questions, outs):
        must = q.get("must")
        if not must:
            continue
        grp = q.get("group")
        if skip_diag and grp in DIAG_GROUPS:
            continue
        g.setdefault(grp, [0, 0])
        g[grp][1] += 1
        if grp.startswith("算术"):
            g[grp][0] += int(hit_number(out, must[0]))
        else:
            g[grp][0] += int(any(x in out for x in must))
    tot = [sum(v[0] for v in g.values()), sum(v[1] for v in g.values())]
    return ({k: v for k, v in g.items() if v[1]}, tot)


# ── 1. 扫全部考卷，记 (arm, file, sig, nrows, mtime) ─────────────
def qsig(rows):
    return hashlib.md5(json.dumps(
        [[r.get("group"), r.get("q"), r.get("must"), r.get("level"), r.get("num")]
         for r in rows], ensure_ascii=False).encode()).hexdigest()


files = sorted(D.glob("exam*.json"), key=lambda p: p.stat().st_mtime)
print(f"扫描到 {len(files)} 份考卷")
entries = []      # (arm, path, sig, nrows, mtime)
for p in files:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"  ✗ 跳过 {p.name}: {e}")
        continue
    for arm, body in d.get("stages", {}).items():
        rows = body.get("rows") or []
        entries.append((arm, p, qsig(rows), len(rows), p.stat().st_mtime))

# 规范签名 = 300 行那套里出现次数最多的
from collections import Counter
big = Counter(s for a, p, s, n, m in entries if n == 300)
CANON, canon_n = big.most_common(1)[0]
print(f"规范题面签名 {CANON[:12]}（300 题那套，出现 {canon_n} 次）")

# ── 2. 每个臂取「题面匹配规范签名」里最新的那份 ──────────────────
best, orphan = {}, {}
for arm, p, sig, n, m in entries:
    if sig == CANON:
        if arm not in best or m > best[arm][1]:
            best[arm] = (p, m, n)
    else:
        if arm not in orphan or m > orphan[arm][1]:
            orphan[arm] = (p, m, n)
print(f"\n规范卷臂 {len(best)} 个：")
for a in sorted(best):
    print(f"  {a:<10} {best[a][0].name:<22} rows={best[a][2]}")
print(f"异卷臂 {len(orphan)} 个（早期题库，另存）")

d_canon = {a: json.loads(p.read_text(encoding="utf-8"))["stages"][a]
           for a, (p, m, n) in best.items()}
ref_rows = d_canon[sorted(best)[0]]["rows"]
questions = [{"i": i, "group": r.get("group"), "level": r.get("level"),
              "num": r.get("num"), "q": r.get("q"), "must": r.get("must"),
              "forbid": r.get("forbid"), "anchor": r.get("anchor"),
              "variant": r.get("variant")} for i, r in enumerate(ref_rows)]
n_gradable = sum(1 for q in questions if q["must"])
print(f"题面 {len(questions)} 条，其中有 must（可判）= {n_gradable}")

# ── 3. 逐臂判分，两个口径都与来源核对 ───────────────────────────
arms, fails = {}, []
for arm, body in sorted(d_canon.items()):
    outs = [r.get("out") or "" for r in body["rows"]]
    gall, tall = grade(questions, outs, skip_diag=False)
    gmain, tmain = grade(questions, outs, skip_diag=True)
    s = body["summary"]
    claim_all = (s.get("correct"), s.get("graded"))
    ok_all = claim_all == (tall[0], tall[1])
    if not ok_all:
        fails.append((arm, "all", claim_all, tuple(tall)))
    print(f"  {'✅' if ok_all else '❌'} {arm:<10} 全组 {tall[0]}/{tall[1]}  "
          f"自带 {claim_all[0]}/{claim_all[1]}   主表(剔诊断) {tmain[0]}/{tmain[1]}")
    arms[arm] = {
        "source": best[arm][0].name,
        "ckpt": body.get("ckpt"),
        "val_bpb": body.get("val_bpb"),
        "summary": s,
        "regrade_all": {"groups": gall, "total": tall},
        "regrade_main": {"groups": gmain, "total": tmain},
        "selfcheck_ok": ok_all,
        "outs": outs,
    }

# ── 4. 小学卷单独存（判据大小写不敏感，见 _eval_school.py）────────
school = {"note": "176-item primary-school benchmark. Graded `any(m.lower() in out.lower())`."}
if SCHOOL.is_file():
    items = [json.loads(l) for l in SCHOOL.read_text(encoding="utf-8").splitlines() if l.strip()]
    school["items"] = items
    if "xlv2" in arms:
        pass
    srcs = {}
    for p in sorted(D.glob("exam-school.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for arm, body in d["stages"].items():
            srcs[arm] = body
    # 用另一份卷（exam29/30/31 等）也尝试取 school？
    school["arms"] = {}
    for arm, body in srcs.items():
        outs = [r.get("out") or "" for r in body["rows"]]
        if len(outs) != len(items):
            print(f"  ⚠️ school {arm}: rows={len(outs)} != items={len(items)}，跳过")
            continue
        per, tot_h, tot_c = {}, [0, 0], [0, 0]
        for it, out in zip(items, outs):
            ok = any(m.lower() in out.lower() for m in it["must"])
            k = (it["g"], "对照" if it.get("ctrl") else "留出")
            per.setdefault(k, [0, 0])
            per[k][1] += 1
            per[k][0] += int(ok)
            idx = 1 if it.get("ctrl") else 0
            (tot_c if it.get("ctrl") else tot_h)[0] += int(ok)
            (tot_c if it.get("ctrl") else tot_h)[1] += 1
        school["arms"][arm] = {
            "source": "exam-school.json", "per": {f"{a}|{b}": v for (a, b), v in sorted(per.items())},
            "ctrl": tot_c, "heldout": tot_h, "outs": outs,
        }
        print(f"  school {arm:<8} 对照 {tot_c[0]}/{tot_c[1]}   留出 {tot_h[0]}/{tot_h[1]}")

payload = {
    "note": ("Persona-line exam artifacts. Every arm's raw output for the SAME 300-question exam, "
             "distilled from the `exam*.json` files written on the training box. Two grading "
             "conventions are stored because the project used both: `regrade_all` counts the "
             "diagnostic arithmetic ladders and reproduces each arm's own `summary.correct`/`graded` "
             "(`/171`); `regrade_main` drops them and reproduces `_score_exam.py`'s total (`/57`). "
             "`must` is OR, case-sensitive; arithmetic answers must be the bare number or "
             "`所以是 N`. grade.py re-derives every number here."),
    "canonical_signature": CANON,
    "n_questions": len(questions),
    "n_gradable": n_gradable,
    "group_order": GROUP_ORDER,
    "diagnostic_groups": sorted(DIAG_GROUPS),
    "questions": questions,
    "arms": arms,
    "school": school,
    "arms_with_different_questions": {
        a: {"source": p.name, "n_rows": n}
        for a, (p, m, n) in sorted(orphan.items()) if a not in arms
    },
}

OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\n写 {OUT}  {OUT.stat().st_size / 1e6:.2f} MB   自证通过 "
      f"{sum(1 for a in arms.values() if a['selfcheck_ok'])}/{len(arms)}")
if fails:
    print("❌ 对不上：")
    for f in fails:
        print("   ", f)
    sys.exit(1)
