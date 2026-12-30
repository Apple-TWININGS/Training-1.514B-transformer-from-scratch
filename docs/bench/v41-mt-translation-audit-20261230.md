# V41 mt_en_clean translation audit: 610 rule vs semantic vs WMT23 COMET

Date: 2026-12-30. Scope: verify whether V41 mt_en_clean's 610-v3en **translation 46/50** means it is a good translator, and whether the low **WMT23 COMET 0.6771** is a test/scoring artefact.

## 1. Short answer

- 610 translation 46/50 is **rule-v5 keyword scoring**, not a semantic correctness count.
  - A strict single-judge semantic review gives **36/50** for V41 (base 25/50, SFT-Soup 33/50).
  - The rule marked 46; **12 rule-pass answers were semantically wrong** (mostly omissions, a weekday error, wrong subject, tense/negation), while 2 rule-fail answers were semantically acceptable.
  - If minor grammar/omission is tolerated, a human-lenient count would be roughly **40–42/50**; it is still not 46/50. The exact strict number depends on tolerance; the rule score is inflated in every arm tested.
- WMT23 COMET 0.6771 is **not a broken scoring script**. We verified the same 200 `(direction, source, reference)` items across all arms, correct directions, standard references and standard COMET-22. The low score is a real model result:
  - V41 emits **24/200 empty hypotheses** (base 31, v28_replace 27, V33-DPO2 2, V39 11). Empty outputs directly depress COMET/BLEU.
  - Even after removing empty rows, V41's chrF/BLEU are below V33-DPO2 and V39 in both directions.
  - V41 is better than base (0.6771 vs 0.5579), but clearly below V33-DPO2 (0.7385) and V39 (0.7192). The negative translation result stands.

## 2. 610-v3en translation: 50 short business/phrase items

The 610 translation dimension is 50 short items (most are Chinese→English business phrases such as `把「合规是底线」翻成英文。`) with a `want` reference and keyword-style `check` rules. It is a **short-phrase keyword monitor**, not a general MT benchmark.

Rule vs strict semantic confusion (same 50 items, 610-v3en):

| arm | rule pass | strict semantic pass | rule-pass but semantic fail | rule-fail but semantic pass |
|---|---:|---:|---:|---:|
| base SFT-10.2 | 41/50 | **25/50** | 18 | 2 |
| SFT-Soup | 42/50 | **33/50** | 13 | 4 |
| V41 mt_en_clean | **46/50** | **36/50** | **12** | 2 |

Strict semantic judge: `ops/eval/_judge_translation50.py` using DeepSeek `deepseek-chat` (actual served model `deepseek-flash`), temperature 0, 25 items per batch; rubric requires full fidelity, no material omission/addition; partial correct = 0. It is a single LLM judge, not a human adjudication.

Clear examples of V41 rule false positives (rule pass, semantic fail):

- `把「数据不出内网」翻成英文。` → `Data is not available in the internal network.` (meaning reversed: "not available" vs "stays on internal network").
- `把下面这句译成中文：The library is closed on Mondays.` → `图书馆于周日闭馆。` (Monday vs Sunday).
- `Translate into Chinese: 'Three findings were reported to the board.'` → `三份报告被上报给董事会。` (`findings` → reports; key noun changed).
- `把「请确认收货数量是否与订单一致」翻成英文。` → `Please confirm the quantity of the order you received.` (the "whether it matches the order" check is missing).
- `把下面这句译成中文：The library will close early on Friday.` → `周五图书馆闭馆。` ("early" omitted).
- `She has been working at this company for five years.` → `她曾在这家公司工作五年。` (past "曾" changes present-perfect meaning).

Debatable/minor cases in the 12 (risk-controlled wording, singular/plural `internal server`, `this goods` grammar, `likes milk` vs `likes drinking milk`, `Today's weather is cold` without "very", `三年前开始学习` vs present perfect) are why a lenient count could be a few points above 36. The rule's 46 nevertheless includes several clear meaning errors.

Manual review of the 12 rule-pass/semantic-fail cases: **6 are clear meaning errors** (data not available, Monday→Sunday, findings→reports, missing "whether matches", missing "early", past→present-perfect) and **6 are debatable minor issues** (risk-controlled wording, singular/plural, grammar, "likes milk", missing "very", aspect). Thus 36 is a strict lower bound; a lenient human count is around 42/50. It is still below the rule's 46, and the rule's false-positive rate is high in all three arms.

Artifacts: `.cache/translation_judge/{base_sft102,sft_soup,v41_mt}_translation50.json`; 610 answers in `/root/autodl-tmp/eval/board/*_610v3en.jsonl`.

## 3. WMT23 COMET: audit

### 3.1 Sameness of the test items

All seven WMT23 arm files have the same hash of the ordered `(direction, source, reference)` list:

`sha1[:16] = 27fc110df43a5a97`, 200 rows each (100 zh→en, 100 en→zh).

So V41 vs V33/V39/base is not a different sample, different direction, or different reference set. The WMT23 data are the standard `zh-en` and `en-zh` test parquet files under `/root/autodl-tmp/quality_new_experts/mt_v33/src/wmt23` (1,976 / 2,074 valid pairs; 100 per direction sampled with seed 20261231). Prompts use the same eight zh→en / eight en→zh instruction templates, and `_score_wmt23.py` uses standard `Unbabel/wmt22-comet-da` with `source/mt/reference`.

### 3.2 Empty hypotheses

| arm | empty / 200 | zh→en empty | en→zh empty |
|---|---:|---:|---:|
| base SFT-10.2 | 31 | 22 | 9 |
| v28_replace | 27 | 17 | 10 |
| V33-DPO2 | **2** | 1 | 1 |
| V39 mt_en | 11 | 4 | 7 |
| **V41 mt_en_clean** | **24** | **11** | **13** |

Empties are spread over all prompt templates; they are not confined to one template. Base has even more empties (31), so the eval template itself is not the sole cause. V41's 24 empties are a genuine model failure mode; V33-DPO2 reduced it to 2 by DPO.

### 3.3 Non-empty quality (no COMET model needed)

chrF / BLEU on **non-empty hypotheses only**:

| arm | zh→en n / chrF / BLEU | en→zh n / chrF / BLEU |
|---|---|---|
| base | 78 / 25.78 / 5.96 | 91 / 15.52 / 10.71 |
| v28_replace | 83 / 26.05 / 6.17 | 90 / 15.11 / 11.88 |
| V33-DPO2 | 99 / 37.67 / 13.08 | 99 / 24.80 / 26.21 |
| V39 mt_en | 96 / 34.24 / 11.65 | 93 / 24.17 / 25.94 |
| **V41 mt_en_clean** | **89 / 33.88 / 10.57** | **87 / 21.35 / 22.55** |

V41's non-empty translations are also below V33-DPO2 and V39 in both directions, and far below V33 on BLEU/chrF. The low COMET is therefore not only an empty-output penalty; the underlying general translation quality is weaker.

We also re-ran COMET-22 on the **non-empty subset only** (`/root/autodl-tmp/eval/wmt23/nonempty_*.jsonl`): base **0.5944** (n=169), V33-DPO2 **0.7421** (n=198), V39 **0.7375** (n=189), V41 **0.7157** (n=176). Removing empties raises every arm (base 0.5579→0.5944, V41 0.6771→0.7157, V33 0.7385→0.7421), but V41 remains below V33-DPO2 and V39. The ordering and the negative conclusion do not depend on empty outputs.

### 3.4 Full COMET (200 rows, standard script)

| arm | COMET | zh→en | en→zh |
|---|---:|---:|---:|
| base | 0.5579 | 0.5005 | 0.6152 |
| V33-DPO2 | **0.7385** | **0.7134** | **0.7636** |
| V39 mt_en | 0.7192 | 0.6925 | 0.7459 |
| **V41 mt_en_clean** | **0.6771** | **0.6402** | **0.7140** |

`v41_mt_en_clean` is better than base but worse than V33-DPO2/V39 in both directions. Same 200 items; this is a real negative result relative to the existing translation arms. WMT23 is a general news/web test set, whereas 610 translation is 50 short business phrases; the two metrics are not interchangeable. The 610 translation dim should remain a monitor only.

## 4. What to do with V41 mt_en_clean

- Do **not** present it as a translation expert or release it.
- Keep it as a negative/neutral research arm: it improves over base on WMT23 COMET and over base/soup on strict 610 semantic translation, but it is worse than V33-DPO2/V39 on WMT23 and has a serious empty-output rate.
- If continuing this line, the next fixes should target the empty outputs and general WMT23 adequacy (DPO or more real parallel data), not the 610 keyword rules.
- This audit is a single LLM judge plus standard COMET/BLEU/chrF; no human adjudication and no per-item COMET on non-empty subsets was run.

## 5. Why did V41 emit 24/200 empty outputs?

The empty outputs are a **model behaviour** issue, not a WMT23 script/template bug. Evidence:

- Under the same generation and scoring code, empty counts are: base SFT-10.2 **31**, v28_replace 27, V33 SFT 12, V39 mt_en 11, V33-DPO2 **2**, V41 **24**, all /200. Base has more empties than V41.
- V41 empties occur across **all 16 prompt templates**, both directions, and every source-length band (e.g. zh→en source <=20 chars: 3/27; 21–40: 4/39; 41–80: 3/21; 81–160: 1/13). This is not one template, one direction, or `max_new` truncation. V41 has **zero empty outputs on the 610 board** (all 610 rows non-empty), including its 50 short business translation items.
- V41 starts from the **raw 233k base**, with no SFT-10.2 initialization and no DPO; V33 SFT starts from SFT-10.2 and V39/DPO2 starts from V33-DPO2. SFT-10.2 base itself has 31 empties; DPO2 has only 2. Raw-base EOS calibration is therefore a major contributor.
- V41's mt mix is not a pure translation mix: 180,120 rows; only **25,270 rows / 0.59M answer tokens are real V33 translation** (9.9% of answer tokens), while **60,168 rows** are V31 synthetic translation (`english_v31`, 37.5% of answer tokens) and **62,821 rows** are English multiple-choice exercises (`english_syn`; **55,634 of them have an answer shorter than 5 characters**, mostly a single letter A/B/C/D). Overall **57,138/180,120 rows (31.7%) have answers <5 chars**, and the answer-length p10 is 1 character.
- Compare V39 mt_en: 36,839 rows, 25.8% short (<5 chars), 70% `translation_v33` + 30% `english_v34`, init V33-DPO2, 11 empties. V33 SFT: 25,345 real-translation rows + replay, 12 empties. V41 is the only mt arm with a large one-letter-MCQ block and a raw-base init.

Interpretation: **raw-base initialization + a large block of one-letter English MCQ targets + no DPO** likely produce an EOS/short-answer bias on unfamiliar general web inputs such as "Need help?", short news fragments, and code/domain strings. The 24 empties are the visible tail of that calibration problem; the non-empty translations are also weaker than V33-DPO2/V39. A precise attribution among init, short-answer rows and lack of DPO would need a controlled ablation (e.g. remove `english_syn`, start from SFT-10.2, add DPO); this audit does not claim one of them alone accounts for all 24.
