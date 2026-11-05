"""OPD（On-Policy Distillation）数据生成：学生答 → 教师修 → 训回去。

为什么这样做（2026-11-05 抽检结论）
----------------------------------
· DeepSeek 在合同风险上**实质正确且比我们的 gold 更全**（C04 gold 1 条，DeepSeek 5 条且全成立）
· 但**风险等级标准不一致**（gold 判"中"，DeepSeek 判"高"）→ 直接训会学成"什么都标高风险"
· 所以本脚本的关键设计：**保留教师的"风险识别"，但强制风险等级按我们的 rubric**

⚠️ 本文不自动运行。等 45B 主训练产出 ckpt 后手动执行。

流程
----
① `--stage gen`   ：加载我们的模型，对样本池逐条生成（学生策略下的真实输出）
② `--stage fix`   ：把学生输出送 DeepSeek 修正（teacher），产出对照
③ `--stage pack`  ：合成 SFT 训练集（学生问题 + 教师答案）

为什么必须「先学生生成再教师修」，而不是直接拿教师答案训：
  学生实际会犯的错才需要修。直接训教师答案 = 普通 SFT，
  学不到"从错误到正确"的路径（OPD 的核心价值）。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import pathlib
import re
import time
import urllib.error
import urllib.request

API = "https://api.deepseek.com/chat/completions"

#: ── 教师的 system prompt ──
#: 关键：把"风险等级按我的 rubric"写死，避免教师按自己的标准全标高
TEACHER_SYS = """你是中资企业印尼冶炼项目的法务顾问。你的任务是**修正一个初级分析员的合同风险报告**。

输出要求（严格）：
1. 只输出 JSON 数组，每项字段：culprit / risk / level / 依据 / evidence
2. **level 只能取「高」「中」「低」三者之一**，判定标准如下（必须遵守）：
   - **高**：可能导致重大经济损失（>合同额 10%）或使合同目的无法实现，且无其他条款兜底
   - **中**：会造成执行困难或成本增加，但有其他条款可部分缓解
   - **低**：形式瑕疵，不影响实质权利
   ⚠️ 一个条款最多标 2 个「高」。超出说明你在滥用等级。
3. `依据` 要写具体（法规名+条号，或"商业常识（说明理由）"）
4. `evidence` 必须是原文片段，不得改写
5. 如果初级分析员漏掉了重要风险，补上；如果它编造了原文没有的内容，删掉
6. 不要输出 JSON 以外的任何文字"""

#: 学生在合同任务时的指令（与 bench_100_v1 的 contract 题型一致）
STUDENT_SYS = "你是合同风险分析助手。只输出 JSON 数组，每项含 culprit/risk/level/依据/evidence。"


def teacher_fix(key: str, prompt: str, student_out: str, model: str) -> str:
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": TEACHER_SYS},
            {"role": "user", "content":
                f"【合同条款】\n{prompt}\n\n"
                f"【初级分析员的报告】\n{student_out}\n\n"
                f"请修正后只输出 JSON 数组。"},
        ],
        "temperature": 0.2, "max_tokens": 2000,
        "response_format": {"type": "json_object"},
    }).encode()
    for att in range(3):
        try:
            req = urllib.request.Request(API, data=body, headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read().decode())
            return d["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503) and att < 2:
                time.sleep(2 ** att * 2)
                continue
            return f"__ERR__HTTP{exc.code}"
        except Exception as exc:
            if att == 2:
                return f"__ERR__{type(exc).__name__}"
            time.sleep(2 ** att)
    return "__ERR__"


#: ── ① 学生生成 ───────────────────────────────────────────
def stage_gen(a) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import sys
    sys.path.insert(0, "/root/repo")
    from research.pretrain500 import GPT500          #: 我们的模型定义

    cfg = __import__("yaml").safe_load(open(a.config, encoding="utf-8"))
    m = cfg["model"]
    model = GPT500(vocab=m["vocab"], d=m["d"], n_layer=m["n_layer"],
                   n_head=m["n_head"], n_kv=m["n_kv"], hidden=m["hidden"],
                   max_seq=m["max_seq"], modern=m.get("modern", True),
                   tie=cfg.get("tie", True)).cuda().eval().to(torch.bfloat16)
    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(blob["model"], strict=True)   #: 必须 strict，别再吞架构不匹配
    tok = AutoTokenizer.from_pretrained(a.tokenizer)

    pool = [json.loads(l) for l in open(a.pool, encoding="utf-8") if l.strip()]
    print(f"样本池 {len(pool)} 条 → 生成中")
    out = pathlib.Path(a.out).with_suffix(".student.jsonl")
    n = 0
    with out.open("w", encoding="utf-8") as fh, torch.inference_mode():
        for it in pool:
            msgs = [{"role": "system", "content": STUDENT_SYS},
                    {"role": "user", "content": it["q"]}]
            try:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                text = f"{STUDENT_SYS}\n\n{it['q']}\n\n"
            ids = tok(text, return_tensors="pt", truncation=True,
                      max_length=m["max_seq"] - a.max_new).to("cuda")
            g = model.generate(**ids, max_new_tokens=a.max_new, do_sample=False,
                               repetition_penalty=1.15, no_repeat_ngram_size=3,
                               pad_token_id=tok.pad_token_id or 1)
            ans = tok.decode(g[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            fh.write(json.dumps({"q": it["q"], "student": ans,
                                 "id": it.get("id")}, ensure_ascii=False) + "\n")
            n += 1
            if n % 200 == 0:
                print(f"  {n}/{len(pool)}", flush=True)
    print(f"→ {out}（{n} 条）")
    return 0


#: ── ② 教师修正 ───────────────────────────────────────────
def stage_fix(a) -> int:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        print("缺 DEEPSEEK_API_KEY")
        return 2
    src = pathlib.Path(a.out).with_suffix(".student.jsonl")
    rows = [json.loads(l) for l in src.open(encoding="utf-8") if l.strip()]
    print(f"待修正 {len(rows)} 条 · 并发 {a.concurrency}")

    out = pathlib.Path(a.out).with_suffix(".pair.jsonl")
    done = set()
    if out.is_file():
        for l in out.open(encoding="utf-8"):
            try:
                done.add(json.loads(l)["id"])
            except Exception:
                pass
        print(f"  已有 {len(done)} 条，跳过")
    todo = [r for r in rows if r.get("id") not in done]

    n = 0
    with out.open("a", encoding="utf-8") as fh, \
         cf.ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = {ex.submit(teacher_fix, key, r["q"], r["student"], a.teacher): r
                for r in todo}
        for f in cf.as_completed(futs):
            r = futs[f]
            t = f.result()
            if t.startswith("__ERR__"):
                continue
            fh.write(json.dumps({"id": r["id"], "q": r["q"],
                                 "student": r["student"], "teacher": t},
                                ensure_ascii=False) + "\n")
            fh.flush()
            n += 1
            if n % 200 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    print(f"→ {out}（新增 {n} 条）")
    return 0


#: ── ③ 打包成 SFT ─────────────────────────────────────────
def stage_pack(a) -> int:
    src = pathlib.Path(a.out).with_suffix(".pair.jsonl")
    rows = [json.loads(l) for l in src.open(encoding="utf-8") if l.strip()]
    print(f"待打包 {len(rows)} 条")

    LEVEL = re.compile(r'"(高|中|低)"')
    kept, drop_level, drop_json, drop_high = 0, 0, 0, 0
    out = pathlib.Path(a.out).with_suffix(".sft.jsonl")
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            t = r["teacher"].strip()
            #: 必须是合法 JSON 数组
            try:
                arr = json.loads(t) if t.startswith("[") else json.loads(t).get("risks") or []
                if not isinstance(arr, list) or not arr:
                    drop_json += 1
                    continue
            except Exception:
                drop_json += 1
                continue
            #: level 必须合法
            lv = [x.get("level") for x in arr if isinstance(x, dict)]
            if not lv or any(v not in ("高", "中", "低") for v in lv):
                drop_level += 1
                continue
            #: 一个条款最多 2 个「高」
            if lv.count("高") > 2:
                drop_high += 1
                continue
            fh.write(json.dumps({"prompt": r["q"],
                                 "answer": json.dumps(arr, ensure_ascii=False),
                                 "tag": "opd_contract", "src": "opd_deepseek"},
                                ensure_ascii=False) + "\n")
            kept += 1
    print(f"→ {out}（保留 {kept}）")
    print(f"  剔除：JSON 非法 {drop_json} · level 不合法 {drop_level} "
          f"· 「高」超 2 个 {drop_high}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["gen", "fix", "pack"])
    ap.add_argument("--config", default="/root/repo/config-1_5b.yaml")
    ap.add_argument("--ckpt", default="/root/autodl-tmp/ckpt_main/latest.pt")
    ap.add_argument("--tokenizer", default="/root/autodl-tmp/tokenizer65k")
    ap.add_argument("--pool", default="/root/repo/docs/sft/opd_pool_contract.jsonl")
    ap.add_argument("--out", default="/root/autodl-tmp/sft/opd_contract")
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--teacher", default="deepseek-chat")
    ap.add_argument("--concurrency", type=int, default=6)
    a = ap.parse_args()
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    return {"gen": stage_gen, "fix": stage_fix, "pack": stage_pack}[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
