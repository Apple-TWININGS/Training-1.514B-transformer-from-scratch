#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Read-only profile of UltraData-SFT-2605 shards we have NOT used yet.

This script never downloads, writes, or deletes datasets / weights.  It only
reads the local raw shards under ``.cache/ultradata_sft2605/raw`` and writes one
JSON stats file per shard to ``--out-dir`` (default: system temp, NOT the repo).

What it measures, per shard (all row counts are exact for that shard):
  * turn structure, empties, exact token percentiles with our 65k tokenizer;
  * language mix (CJK/Latin) and a traditional-Chinese heuristic (unambiguous
    traditional-only character markers derived with OpenCC t2s);
  * `source` / `domain` / `think_type` tag distributions;
  * heuristic quality flags: refusal, placeholder / AI self-reference,
    answer-echo, token-level degeneration, repeated lines, missing terminal
    punctuation, long answers;
  * prompt-side eval overlap (normalized exact + char 8-gram containment,
    both directions) against the 610-v3en board, CMMLU-11,582, IFEval-541,
    GSM8K-1,319, ASDiv-500, DeepMind-500, BFCL-v3-simple-400 and the 200 WMT23
    prompts (if a WMT23 jsonl is supplied);
  * answer-side exact/near overlap against the eval answers that are long
    enough to be meaningful (GSM8K solutions, WMT23 references);
  * overlap screening skips any text longer than 20,000 characters (counted as
    ``eval.skipped_long_rows``); prompt/answer token stats still cover those rows;
  * expected retention under the project's existing UltraData filter
    (same thresholds as ops/sft/_build_ultradata_if_subset.py).

Heuristics are conservative, not semantic judgements.  Token counts for
answers longer than 120,000 characters are lower bounds (only the first
60,000 chars are tokenized) and are flagged as ``capped``.
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import pathlib
import random
import re
import sys
import time

from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]

NGRAM = 8
MAX_ENCODE_CHARS = 120_000
ENCODE_PREFIX_CHARS = 60_000

REFUSAL_RE = re.compile(
    r"(?i)\b(i'?m sorry|i am sorry|i apologi[sz]e|i cannot|i can'?t|"
    r"i won'?t be able|cannot fulfill|cannot comply|cannot assist|"
    r"as an ai|as a language model|i'?m unable|i am unable)\b|"
    r"抱歉|对不起|无法(?:提供|回答|满足|完成|协助|确认)|"
    r"不能(?:提供|回答|满足|协助)|作为(?:一个|一名)?(?:AI|人工智能|语言模型)"
)
PLACEHOLDER_RE = re.compile(
    r"(?i)\b(TODO|TBD|lorem ipsum|placeholder|\[insert[^\]]*\]|"
    r"your (?:answer|response) here|as an ai language model)\b|"
    r"待补充|此处省略|占位|（略）|\(略\)|答案[：:]\s*略"
)
THINK_TAG_RE = re.compile(r"</?think>|<\|(?:think|/think)\|>")
# Unambiguous traditional-only characters (verified with OpenCC t2s: t2s(ch) != ch).
# A row is flagged when it contains at least one of these.  Approximate but fast.
TRAD_MARKERS = (
    "們個這說時會對為與從來麼樣問題學國際發現經過讓還沒號裡後進開關應當實產業務動員"
    "專資訊網軟體電腦團隊訓練測驗評環歷藝術醫療藥銀價購買賣場歡謝請雖結決庫處認覺"
    "該夠續轉換連線頁檔設選擇輸顯權確刪儲載匯備項內統錯誤幫冊課習範試報計數據圖較"
    "滿調釋義濟財銷領導溝協劃執監風險優點議論參獻錄聲語譯簡臺灣門韓羅蘭奧麥臘紐亞"
    "歐區衛農遊運貿稅預債貸貨脹額長競爭創標準規質機變戰願觀戶誠績遷離職勞條災傷勢"
    "營蹟築館書樂戲劇視廣聞雜誌紙倉鏈虛擬幣塊約類識薦雲邊緣聯隱護養製無車遙繪氣減"
    "補貼積廈颱嘯難緊揮種篩檢級診掛箋齡綱證鐵郵鋼華潔僱臨兒費獎輔鳳興園魯閣墾陽"
)
MCQ_RE = re.compile(r"(?m)(?:^|\n)\s*[A-D][\.、．\):：]\s*\S")
END_PUNCT = tuple(".。!！?？\"”'’`)]}）】」』…*")

SHARDS = [
    ("IF_think", "IF_think_part-01-of-20.jsonl"),
    ("Knowledge_no_think", "Knowledge_no_think_part-01-of-80.jsonl"),
    ("Knowledge_think", "Knowledge_think_part-01-of-50.jsonl"),
    ("Chinese-general_no_think", "Chinese-general_no_think_part-01-of-50.jsonl"),
    ("Chinese-general_think", "Chinese-general_think_part-01-of-50.jsonl"),
    ("Math_no_think", "Math_no_think_part-001-of-300.jsonl"),
    ("Code_think", "Code_think_part-001-of-279.jsonl"),
    # Optional: not in the official gated repo checkout; these filenames are the
    # shard names of the public third-party mirror
    # fxmeng/UltraData-SFT-2605-no-think-8k-32k.  Only used with --raw-dir pointing
    # at a directory holding those shards (non-authoritative sample).  The official
    # repo uses data/no_think/{Multi-lang-Math,Multi-lang-Knowledge}/**.
    ("Multi-lang-Math_no_think", "Multi-lang-Math_no_think_part-01-of-55.jsonl"),
    ("Multi-lang-Knowledge_no_think", "Multi-lang-Knowledge_no_think_part-01-of-50.jsonl"),
]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def shingles(s: str, n: int = NGRAM) -> set[str]:
    t = re.sub(r"\s+", "", str(s))
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


def pct(values: list[int], ps=(0.5, 0.9, 0.99)) -> dict:
    if not values:
        return {}
    s = sorted(values)
    out = {f"p{int(p * 100)}": s[min(len(s) - 1, int(len(s) * p))] for p in ps}
    out["max"] = s[-1]
    return out


def has_cjk(s: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", s))


def lang_class(s: str) -> str:
    han = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    lat = sum(1 for ch in s if ("a" <= ch.lower() <= "z"))
    if han + lat < 5:
        return "other"
    r = han / (han + lat)
    if r >= 0.15:
        return "zh"
    if r >= 0.01:
        return "mixed"
    return "en"


def longest_run(ids: list[int]) -> int:
    best = cur = 1
    for i in range(1, len(ids)):
        if ids[i] == ids[i - 1]:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best if ids else 0


def encode_capped(tok: Tokenizer, text: str) -> tuple[list[int], bool]:
    if len(text) > MAX_ENCODE_CHARS:
        return tok.encode(text[:ENCODE_PREFIX_CHARS]).ids, True
    return tok.encode(text).ids, False


def load_bfcl_prompts(path: pathlib.Path) -> list[str]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        q = r.get("question") or ""
        try:
            msgs = ast.literal_eval(q)
            body = "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))
        except Exception:
            body = str(q)
        if body.strip():
            out.append(body)
    return out


def load_eval(root: pathlib.Path, wmt23: pathlib.Path | None):
    """Return (prompts[(name, text)], answers[(name, text)])."""
    prompts: list[tuple[str, str]] = []
    answers: list[tuple[str, str]] = []

    def addp(name: str, q) -> None:
        if q is not None and str(q).strip():
            prompts.append((name, str(q)))

    # --- 610-v3en board (exactly the prompts used by the v3en runner) ---
    core = json.loads((root / "docs/bench/bench300-v3-1123.json").read_text(encoding="utf-8"))
    for it in core:
        if it.get("dim") != "agent":
            addp("610v3en", it.get("q"))
    for rel in ("dist/20261122/bench/tool_125.json",
                "docs/_archive-610-20261123/dist/20261122/bench/tool_125.json"):
        p = root / rel
        if p.exists():
            for it in json.loads(p.read_text(encoding="utf-8")):
                addp("610v3en", it.get("q"))
            break
    repl = [json.loads(l) for l in (root / "docs/bench/translation_en_replace6.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    repl_ids = {it.get("id") for it in repl}
    for rel in ("dist/20261122/bench/supp_200.json",
                "docs/_archive-610-20261123/dist/20261122/bench/supp_200.json"):
        p = root / rel
        if p.exists():
            for it in json.loads(p.read_text(encoding="utf-8")):
                if it.get("dim") == "domain":
                    continue
                if it.get("id") in repl_ids:
                    continue
                addp("610v3en", it.get("q"))
            break
    for line in (root / "docs/bench/general140_v25.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            addp("610v3en", json.loads(line).get("q"))
    for it in repl:
        addp("610v3en", it.get("q"))

    # --- external panels ---
    simple = [
        ("docs/bench/external_full/ifeval_541.jsonl", "prompt", "ifeval541"),
        ("docs/bench/external_full/cmmlu_11582.jsonl", "q", "cmmlu11582"),
        ("docs/bench/external_full/gsm8k_1319.jsonl", "question", "gsm8k1319"),
        ("docs/bench/external_full/asdiv_500.jsonl", "q", "asdiv500"),
        ("docs/bench/external_full/deepmind_arith_500.jsonl", "q", "deepmind500"),
        ("docs/bench/general140_v25.jsonl", "q", "gen140v25"),
    ]
    for rel, field, name in simple:
        p = root / rel
        if not p.exists():
            print(f"[eval] missing {rel}", file=sys.stderr)
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            q = r.get(field) or ""
            q = re.sub(r"^问：", "", q)
            q = re.sub(r"\n答：$", "", q)
            if name == "gen140v25":
                # already part of 610v3en; add only for answer-free prompt screen
                continue
            addp(name, q)
            if name == "gsm8k1319" and len(str(r.get("answer", ""))) >= 40:
                answers.append((name, str(r.get("answer"))))

    for q in load_bfcl_prompts(root / ".cache/external_mbpp_bfcl/data/BFCL_v3_simple.json"):
        addp("bfcl400", q)

    if wmt23 is not None and wmt23.exists():
        for line in wmt23.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            addp("wmt23_prompt", r.get("prompt"))
            addp("wmt23_source", r.get("source"))
            if len(str(r.get("reference", ""))) >= 40:
                answers.append(("wmt23_ref", str(r.get("reference"))))

    return prompts, answers


class Index:
    def __init__(self, items: list[tuple[str, str]]):
        self.names: list[str] = []
        self.lens: list[int] = []
        self.exact: dict[str, list[str]] = collections.defaultdict(list)
        self.inv: dict[str, list[int]] = collections.defaultdict(list)
        for name, text in items:
            self.exact[norm(text)].append(name)
            body = re.sub(r"\s+", "", text)
            if len(body) < 24:
                continue
            sh = shingles(text)
            if not sh:
                continue
            idx = len(self.names)
            self.names.append(name)
            self.lens.append(len(sh))
            for s in sh:
                self.inv[s].append(idx)

    def match(self, text: str, threshold: float = 0.90, max_chars: int = 20_000):
        """Return (kind, detail) for exact / near (either direction) match.

        Texts longer than ``max_chars`` are skipped: no eval prompt/answer is
        that long, and shingling multi-MB degenerated answers is pathological.
        Such skipped texts are counted separately by the caller as
        ``eval_skipped_long``.
        """
        if len(text) > max_chars:
            return None
        nq = norm(text)
        if nq and nq in self.exact:
            return "exact", sorted(set(self.exact[nq]))
        body = re.sub(r"\s+", "", text)
        if len(body) < 24:
            return None
        sh = shingles(text)
        if not sh:
            return None
        cnt = collections.Counter()
        for s in sh:
            for j in self.inv.get(s, ()):
                cnt[j] += 1
        if not cnt:
            return None
        best = None
        for j, c in cnt.most_common(5):
            cont_t = c / len(sh)
            cont_e = c / self.lens[j]
            m = max(cont_t, cont_e)
            if m >= threshold and (best is None or m > best[0]):
                best = (m, self.names[j], "train_in_eval" if cont_t >= cont_e else "eval_in_train")
        if best is not None:
            return "near", [best[1], round(best[0], 3), best[2]]
        return None


def mcq_prompt(q: str) -> bool:
    return len(MCQ_RE.findall(q)) >= 2 and "A" in q and "B" in q


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(ROOT / ".cache/ultradata_sft2605/raw"))
    ap.add_argument("--out-dir", default=str(pathlib.Path.home() / "ultradata_unused_profile"))
    ap.add_argument("--tok", default=str(ROOT / "tokenizer65k/tokenizer.json"))
    ap.add_argument("--wmt23", default="", help="local copy of 002's /root/autodl-tmp/eval/wmt23/base.jsonl")
    ap.add_argument("--only", default="", help="comma-separated shard keys")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--samples", type=int, default=3)
    a = ap.parse_args()

    raw_dir = pathlib.Path(a.raw_dir)
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(a.tok)

    t0 = time.time()
    if a.no_eval:
        p_index = Index([])
        a_index = Index([])
        eval_prompts = eval_answers = []
    else:
        wmt = pathlib.Path(a.wmt23) if a.wmt23 else None
        eval_prompts, eval_answers = load_eval(ROOT, wmt)
        p_index = Index(eval_prompts)
        a_index = Index(eval_answers)
    print(f"eval prompts={len(eval_prompts)} indexed={len(p_index.names)} "
          f"eval answers={len(eval_answers)} indexed={len(a_index.names)} "
          f"({time.time() - t0:.1f}s)", flush=True)

    only = {x.strip() for x in a.only.split(",") if x.strip()}
    rng = random.Random(20261230)

    for key, fname in SHARDS:
        if only and key not in only:
            continue
        raw_p = raw_dir / fname
        if not raw_p.exists():
            print(f"[skip] {key}: missing {raw_p}", file=sys.stderr)
            continue
        ts = time.time()
        st = {
            "key": key, "file": fname, "file_bytes": raw_p.stat().st_size,
            "date": time.strftime("%Y-%m-%d"), "limit": a.limit,
            "turn_patterns": collections.Counter(),
            "rows": 0, "two_turn": 0, "non_two_turn": 0,
            "empty_prompt": 0, "empty_answer": 0,
            "sources": collections.Counter(), "domains": collections.Counter(),
            "think_types": collections.Counter(),
            "lang_prompt": collections.Counter(), "lang_answer": collections.Counter(),
            "trad_prompt": 0, "trad_answer": 0,
            "flags": collections.Counter(),
            "mcq_prompt": 0,
        }
        prompt_toks: list[int] = []
        answer_toks: list[int] = []
        total_toks: list[int] = []
        prompt_chars: list[int] = []
        answer_chars: list[int] = []
        capped = 0
        gt4096_total = gt4096_answer = 0
        gt8000_answer = gt20000_answer = gt20000_prompt = 0
        usable: list[dict] = []
        drops = collections.Counter()
        usable_answer_sum = usable_total_sum = 0
        eval_skipped_long = 0
        eval_by_name = collections.Counter()
        eval_exact = eval_near = ans_exact = ans_near = 0
        examples = []
        flag_examples: dict[str, list[dict]] = collections.defaultdict(list)
        overlap_examples: list[dict] = []
        eval_hit = collections.Counter()  # key -> count, for usable drop
        seen = set()

        with raw_p.open("rb") as f:
            for li, line in enumerate(f):
                if not line.strip():
                    continue
                if a.limit and li >= a.limit:
                    break
                try:
                    r = json.loads(line.decode("utf-8"))
                except Exception:
                    drops["bad_json"] += 1
                    continue
                st["rows"] += 1
                ms = r.get("messages") or []
                roles = [m.get("role") for m in ms]
                st["turn_patterns"]["|".join(roles)] += 1
                st["sources"][str(r.get("source"))] += 1
                st["domains"][str(r.get("domain"))] += 1
                st["think_types"][str(r.get("think_type"))] += 1

                first_user = next((str(m.get("content", "")) for m in ms
                                   if m.get("role") == "user"), "")
                last_asst = next((str(m.get("content", "")) for m in reversed(ms)
                                  if m.get("role") == "assistant"), "")
                q, ans = first_user, last_asst
                is_two = (len(ms) == 2 and roles == ["user", "assistant"])
                if is_two:
                    st["two_turn"] += 1
                else:
                    st["non_two_turn"] += 1

                if not q.strip():
                    st["empty_prompt"] += 1
                if not ans.strip():
                    st["empty_answer"] += 1
                if not q.strip() or not ans.strip():
                    drops["empty"] += 1
                    continue

                if rng.random() < 0.004 and len(examples) < a.samples:
                    examples.append({"uid": r.get("uid"), "prompt": q[:400],
                                     "answer": ans[:400], "prompt_chars": len(q),
                                     "answer_chars": len(ans)})

                # --- chars / language / tags ---
                prompt_chars.append(len(q))
                answer_chars.append(len(ans))
                lp, la = lang_class(q), lang_class(ans)
                st["lang_prompt"][lp] += 1
                st["lang_answer"][la] += 1
                if has_cjk(q) and any(ch in TRAD_MARKERS for ch in q[:8000]):
                    st["trad_prompt"] += 1
                if has_cjk(ans) and any(ch in TRAD_MARKERS for ch in ans[:8000]):
                    st["trad_answer"] += 1
                if mcq_prompt(q):
                    st["mcq_prompt"] += 1
                if len(q) > 20000:
                    gt20000_prompt += 1
                if len(ans) > 8000:
                    gt8000_answer += 1
                if len(ans) > 20000:
                    gt20000_answer += 1

                # --- tokens ---
                pids, pcap = encode_capped(tok, q)
                aids, acap = encode_capped(tok, ans)
                if pcap or acap:
                    capped += 1
                np_, na_ = len(pids), len(aids)
                tot = np_ + na_ + 1
                prompt_toks.append(np_)
                answer_toks.append(na_)
                total_toks.append(tot)
                if tot > 4096:
                    gt4096_total += 1
                if na_ > 4096:
                    gt4096_answer += 1

                ratio = len(set(aids)) / na_ if na_ else 0.0
                run = longest_run(aids)
                low_uniq = na_ >= 50 and ratio < 0.15
                long_run = run > 15
                degen = low_uniq or long_run
                lines = [ln.strip() for ln in ans.splitlines() if ln.strip()]
                dup_lines = len(lines) >= 8 and (len(lines) - len(set(lines))) / len(lines) >= 0.5
                refusal = bool(REFUSAL_RE.search(ans))
                placeholder = bool(PLACEHOLDER_RE.search(ans))
                echo = len(norm(q)) >= 20 and norm(q)[:300] in norm(ans)
                no_end = len(ans) > 20 and not ans.rstrip().endswith(END_PUNCT)
                think_tag = bool(THINK_TAG_RE.search(ans))

                flags = {
                    "refusal": refusal, "placeholder_meta": placeholder,
                    "answer_echo": echo, "degen_low_unique": low_uniq,
                    "degen_long_run": long_run, "degen_any": degen,
                    "dup_lines": dup_lines, "no_end_punct": no_end,
                    "think_tag": think_tag,
                }
                for k, v in flags.items():
                    if v:
                        st["flags"][k] += 1
                        if len(flag_examples[k]) < 1:
                            flag_examples[k].append({
                                "uid": r.get("uid"), "prompt": q[:180], "answer": ans[:180]})

                # --- eval overlap (all rows, for leak accounting) ---
                phit = ahit = None
                if not a.no_eval:
                    if len(q) > 20000 or len(ans) > 20000:
                        eval_skipped_long += 1
                    phit = p_index.match(q)
                    if phit is not None:
                        if phit[0] == "exact":
                            eval_exact += 1
                        else:
                            eval_near += 1
                        nm = phit[1] if isinstance(phit[1], str) else ",".join(phit[1][:1])
                        eval_by_name[f"prompt:{nm}"] += 1
                        if len(overlap_examples) < 6:
                            overlap_examples.append({"side": "prompt", "kind": phit[0],
                                                     "hit": phit[1], "uid": r.get("uid"),
                                                     "prompt": q[:180]})
                    if len(ans) >= 40:
                        ahit = a_index.match(ans)
                        if ahit is not None:
                            if ahit[0] == "exact":
                                ans_exact += 1
                            else:
                                ans_near += 1
                            nm = ahit[1] if isinstance(ahit[1], str) else ",".join(ahit[1][:1])
                            eval_by_name[f"answer:{nm}"] += 1
                            if len(overlap_examples) < 6:
                                overlap_examples.append({"side": "answer", "kind": ahit[0],
                                                         "hit": ahit[1], "uid": r.get("uid"),
                                                         "answer": ans[:180]})

                # --- expected retention under the IF filter (first-drop order) ---
                if not is_two:
                    drops["turn"] += 1
                    continue
                nq = norm(q)
                if nq in seen:
                    drops["dup_prompt"] += 1
                    continue
                seen.add(nq)
                if len(ans) > 8000:
                    drops["answer_chars"] += 1
                    continue
                if na_ > 2048:
                    drops["answer_tokens"] += 1
                    continue
                if tot > 4096:
                    drops["total_tokens"] += 1
                    continue
                if degen:
                    drops["degenerate"] += 1
                    continue
                if phit is not None:
                    drops["eval_overlap"] += 1
                    continue
                usable_answer_sum += na_
                usable_total_sum += tot
                usable.append({"uid": r.get("uid"), "answer_tokens": na_})

        elapsed = round(time.time() - ts, 1)
        # token stats: exclude capped rows from percentile (they are >4096 anyway)
        def pct_filtered(vals):
            return pct(vals)
        summary = {
            "key": key, "file": fname, "file_bytes": raw_p.stat().st_size,
            "date": time.strftime("%Y-%m-%d"), "rows": st["rows"],
            "two_turn": st["two_turn"], "non_two_turn": st["non_two_turn"],
            "empty_prompt": st["empty_prompt"], "empty_answer": st["empty_answer"],
            "turn_patterns": dict(st["turn_patterns"].most_common(8)),
            "sources": dict(st["sources"].most_common(12)),
            "domains": dict(st["domains"].most_common(12)),
            "think_types": dict(st["think_types"].most_common(8)),
            "prompt_chars": pct(prompt_chars), "answer_chars": pct(answer_chars),
            "prompt_tokens": pct(prompt_toks), "answer_tokens": pct(answer_toks),
            "total_tokens": pct(total_toks),
            "answer_tokens_sum": sum(answer_toks), "total_tokens_sum": sum(total_toks),
            "gt4096_total": gt4096_total, "gt4096_answer": gt4096_answer,
            "gt8000_answer_chars": gt8000_answer, "gt20000_answer_chars": gt20000_answer,
            "gt20000_prompt_chars": gt20000_prompt,
            "token_rows_capped": capped,
            "lang_prompt": dict(st["lang_prompt"]), "lang_answer": dict(st["lang_answer"]),
            "trad_prompt_rows": st["trad_prompt"], "trad_answer_rows": st["trad_answer"],
            "mcq_prompt_rows": st["mcq_prompt"],
            "flags": dict(st["flags"]),
            "usable": {"rows": len(usable), "drops": dict(drops),
                       "answer_tokens_sum": usable_answer_sum,
                       "total_tokens_sum": usable_total_sum},
            "eval": {
                "enabled": not a.no_eval,
                "prompt_exact_rows": eval_exact, "prompt_near_rows": eval_near,
                "answer_exact_rows": ans_exact, "answer_near_rows": ans_near,
                "skipped_long_rows": eval_skipped_long,
                "by_name": dict(eval_by_name), "examples": overlap_examples,
            },
            "flag_examples": {k: v for k, v in flag_examples.items()},
            "examples": examples,
            "elapsed_sec": elapsed,
        }
        (out_dir / f"profile_{key}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{key}] rows={st['rows']} usable={len(usable)} "
              f"ans_p50={summary['answer_tokens'].get('p50')} "
              f"ans_p90={summary['answer_tokens'].get('p90')} "
              f"ans_p99={summary['answer_tokens'].get('p99')} "
              f"gt4096={gt4096_total} cap={capped} eval={eval_exact}/{eval_near} "
              f"({elapsed}s)", flush=True)

    print(f"done in {time.time() - t0:.1f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
