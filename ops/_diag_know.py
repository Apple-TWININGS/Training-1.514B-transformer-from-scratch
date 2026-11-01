import json
import pathlib
import sys

R = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
sys.path.insert(0, str(R))
from research.bench_judge import judge_item, trained_qids  # noqa: E402

fin = {it["id"]: it for it in json.loads((R / "docs/bench/bench_final.json").read_text(encoding="utf-8"))}
mid = {it["id"]: it for it in json.loads((R / "docs/bench/bench200.json").read_text(encoding="utf-8"))}
core = {q: it for q, it in mid.items() if q not in trained_qids()}

recs = {}
for rel in ("docs/bench/m500l_s11/final_M500L_S11.jsonl", "docs/bench/m500l_s11/bench_M500L_S11.jsonl"):
    p = R / rel
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                recs.setdefault(r["qid"], r)

for label, pool in (("期末", fin), ("期中", core)):
    qs = [q for q in pool if pool[q]["dim"] in ("knowledge", "know", "know2")]
    ok = [q for q in qs if q in recs and judge_item(pool[q], recs[q]["text"], recs[q].get("stop_why", "eos"))["ok"]]
    print(f"\n===== {label} knowledge: {len(ok)}/{len(qs)} =====")
    shown = 0
    for q in qs:
        if q not in recs:
            continue
        j = judge_item(pool[q], recs[q]["text"], recs[q].get("stop_why", "eos"))
        if j["ok"]:
            continue
        shown += 1
        print(f"\n[{shown}] qid={q} {pool[q]['q'][:70]}")
        print(f"    期望: {json.dumps(pool[q].get('check'), ensure_ascii=False)[:130]}")
        print(f"    S11（{len(recs[q]['text'])}字）: {recs[q]['text'][:110]}")
        print(f"    判错: {j.get('why')}")
        if shown >= 5:
            break
