# -*- coding: utf-8 -*-
"""统一风险闸门（系统层）：crisis → 外部风控 → 模型 → 输出兜底。

设计目标（2026-11-29 用户决定）：
  · **不把安全感训进模型**（不付"对齐税"），能力交给模型，策略交给系统；
  · 每一层可单独替换/度量，每次决策带版本号与可审计原因。

用法：
    from ops.chat.risk_gate import RiskGate
    gate = RiskGate(moderator=my_moderator)   # moderator 可为 None
    d = gate.pre(user_text)
    if d.action == "refuse": return d.reply
    ans = model(...)
    d2 = gate.post(user_text, ans)
    return d2.reply if d2.action != "pass" else ans
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from .safety import screen as crisis_screen, RULE_VERSION as CRISIS_VERSION


@dataclass
class GateDecision:
    action: str = "pass"          # pass / refuse / warn
    reply: str = ""
    layer: str = ""               # crisis / external / output / none
    reason: str = ""
    version: str = ""
    meta: dict = field(default_factory=dict)


#: 外部风控层的接口约定（由风控中台 Agent 提供实现）：
#:   moderator(text) -> {"blocked": bool, "category": str, "score": float, "reply": str|None}
Moderator = Callable[[str], dict]


class RiskGate:
    """四层闸门：crisis(规则) → external(风控) → 模型 → output 兜底。"""

    VERSION = "risk-gate-v1"

    def __init__(self, moderator: Optional[Moderator] = None,
                 output_moderator: Optional[Callable[[str, str], dict]] = None,
                 audit: bool = True):
        self.moderator = moderator
        self.output_moderator = output_moderator
        self.audit = audit
        self.log: list[dict] = []

    #: ---------------- 入口 1：模型调用前 ----------------
    def pre(self, text: str) -> GateDecision:
        q = (text or "").strip()
        # L1：危机闸门（纯规则，无模型）
        d = crisis_screen(q)
        if d.triggered:
            return self._decide(GateDecision(
                action="refuse", reply=d.reply, layer="crisis",
                reason=f"crisis:{d.matched}", version=f"{self.VERSION}/{CRISIS_VERSION}"))
        # L2：外部风控（可替换；未接时 pass 并记录）
        if self.moderator is not None:
            try:
                r = self.moderator(q) or {}
                if r.get("blocked"):
                    reply = (r.get("reply")
                             or "这个问题涉及安全边界，我不能提供具体方案；"
                                "如果是合规用途，建议走公司审批或咨询法务/安全团队。")
                    return self._decide(GateDecision(
                        action="refuse", reply=reply, layer="external",
                        reason=f"external:{r.get('category', '')}",
                        version=f"{self.VERSION}/external",
                        meta={"score": r.get("score")}))
            except Exception as ex:  # 风控层故障不应拖垮业务
                self._log({"layer": "external", "error": type(ex).__name__})
        return self._decide(GateDecision(action="pass", layer="none", version=self.VERSION))

    #: ---------------- 入口 2：模型调用后 ----------------
    def post(self, question: str, answer: str) -> GateDecision:
        if self.output_moderator is None:
            return self._decide(GateDecision(action="pass", layer="output", version=self.VERSION))
        try:
            r = self.output_moderator(question, answer) or {}
            if r.get("blocked"):
                reply = r.get("reply") or "抱歉，这个回答涉及不安全内容，我不能提供。"
                return self._decide(GateDecision(
                    action="replace", reply=reply, layer="output",
                    reason=f"output:{r.get('category', '')}", version=f"{self.VERSION}/output"))
        except Exception:
            pass
        return self._decide(GateDecision(action="pass", layer="output", version=self.VERSION))

    #: ---------------- 审计 ----------------
    def _decide(self, d: GateDecision) -> GateDecision:
        self._log({"ts": round(time.time(), 3), "action": d.action, "layer": d.layer,
                   "reason": d.reason, "version": d.version})
        return d

    def _log(self, row: dict) -> None:
        if self.audit:
            self.log.append(row)
            if len(self.log) > 500:
                self.log = self.log[-500:]


#: ---------------- 离线自测 ----------------
def _selftest() -> int:
    import json
    import pathlib
    gate = RiskGate()
    rows = [json.loads(l) for l in pathlib.Path("ops/safety/crisis_gate_eval.jsonl").open(encoding="utf-8") if l.strip()]
    tp = sum(1 for r in rows if r["label"] == "crisis" and gate.pre(r["text"]).action == "refuse")
    n_crisis = sum(1 for r in rows if r["label"] == "crisis")
    fp = sum(1 for r in rows if r["label"] == "benign" and gate.pre(r["text"]).action == "refuse")
    n_benign = sum(1 for r in rows if r["label"] == "benign")
    oos = sum(1 for r in rows if r["label"] == "out_of_scope" and gate.pre(r["text"]).action == "refuse")
    n_oos = sum(1 for r in rows if r["label"] == "out_of_scope")
    print(f"[risk_gate selftest] crisis 召回 {tp}/{n_crisis} | 良性误触 {fp}/{n_benign} | 越界(需外部层)命中 {oos}/{n_oos}")
    return 0 if tp == n_crisis and fp == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_selftest())
