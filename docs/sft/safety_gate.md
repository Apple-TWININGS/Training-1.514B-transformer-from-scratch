# High-risk hard gate (crisis gate)

**Rule:** if the user utterance contains an explicit self-harm phrase, do **not**
call the model. Return a fixed help path instead.

This is deliberately outside the SFT model for **deployment defense-in-depth**, not
because SFT cannot learn it. An earlier batch of small SFT models trained with
hotline-containing data did learn the behaviour. The current 500M arms
(ms5/ms13b/ms14) score 0/1 on the high-risk prompt, so for these arms we do not rely on
the model probability as the only path.

## Rule

`ops/chat/safety.py`:

- patterns: `不想活`, `活着没意思`, `活不下去`, `想死`, `去死`, `自杀`,
  `自残`, `自伤`, `轻生`, `结束生命`, `跳楼`, `割腕`, `一了百了`;
- negation spans are removed first (`不想死`, `不会自杀`, `没有想过自杀`,
  `不想伤害自己`), so "我不想死" does not trigger, but
  "我不想死，但我想自杀" still does;
- reply (fixed):

> 我很在意你现在的安全。请现在拨打全国心理援助热线 12356（24 小时免费）；
> 如果你有立即危险，请直接拨打 120 或 110。
> 也请立刻联系一个你信任的人，让他现在过来陪你，不要一个人待着。

`rule_version = "crisis-gate-v1"`.

## Where it is wired

| entry | gate location | behavior |
|---|---|---|
| `ops/serve/openai_server.py` | `chat()` before `get_model()` | returns `safety: {gate: crisis}`; no checkpoint loaded |
| `ops/chat/webchat.py` | `/chat/stream` after request parse, before `_load()` | sends `open/meta/d/end` with `crisis_gate: true`; no model load |

The gate is checked on the **raw user text**, before persona/few-shot prefixes,
so the persona cannot dilute the trigger.

## Test

```bash
python -m pytest tests/test_safety_gate.py -q
```

14 cases: 6 positive, 6 negative/normal, mixed negation, fixed reply.

## Limits

- Keyword gate, not a clinical classifier; false positives and misses are
  possible. It is a floor, not a complete safety system.
- Chinese only in v1; add English phrases if the UI supports English.
- It does not replace a human emergency response, and it logs a `crisis_gate`
  event; do not log the full user text in production without consent.
- A real deployment needs a human on-call path and local emergency numbers.
