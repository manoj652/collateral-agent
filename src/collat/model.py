"""Model backends behind one interface.

* ClaudeBackend   - Claude through the Anthropic SDK (Messages API tool use, server-side refusal fallbacks).
* OfflineBackend  - a deterministic collateral analyst on the same tools, so the demo, tests and CI evals run
                    without an API key; it is also the baseline Claude is scored against.
* ScriptedBackend - replays fixed turns, to test the guardrails against a misbehaving model.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
DEFAULT_MODEL = "claude-opus-5-5"


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class ModelTurn:
    content: list[Any]
    tool_calls: list[ToolCall]
    text: str
    stop_reason: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    request_id: str | None = None


class ModelBackend(Protocol):
    name: str

    def create(self, *, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn: ...


class ClaudeBackend:
    name = "claude"

    def __init__(self, model: str | None = None, effort: str = "high"):
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover - optional extra
            raise RuntimeError('pip install "collateral-agent[claude]" to use Claude') from e
        self.client = anthropic.Anthropic()  # ANTHROPIC_API_KEY, or an `ant auth login` profile
        self.model = model or os.environ.get("COLLAT_MODEL", DEFAULT_MODEL)
        self.effort = effort

    def create(self, *, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn:  # pragma: no cover
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=messages,
            tools=tools,
            cache_control={"type": "ephemeral"},
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        text = "\n".join(b.text for b in resp.content if b.type == "text")
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        return ModelTurn(list(resp.content), calls, text, resp.stop_reason or "end_turn", resp.model, usage,
                         getattr(resp, "_request_id", None))  # fmt: skip


def _results(messages: list[dict]) -> dict[str, tuple[dict, bool]]:
    last = messages[-1]
    out: dict[str, tuple[dict, bool]] = {}
    if last["role"] == "user" and isinstance(last["content"], list):
        for b in last["content"]:
            if isinstance(b, dict) and b.get("type") == "tool_result":
                out[b["tool_use_id"]] = (json.loads(b["content"]), bool(b.get("is_error")))
    return out


_QUOTE = re.compile(r"MTM (?:of |at )?(?:USD )?(-?[\d,]+)", re.I)


class OfflineBackend:
    """Daily margin run: compute every call, check counterparty valuations, draft or escalate."""

    name = "offline"
    model = "offline-collateral"

    def __init__(self) -> None:
        self.step = 0
        self.sets: list[str] = []
        self.calls: dict[str, dict] = {}
        self.msgs: dict[str, list[str]] = {}
        self.cmp: dict[str, dict] = {}

    def _turn(self, text: str, calls: list[tuple[str, str, dict]] | None = None) -> ModelTurn:
        calls = calls or []
        content: list[dict] = [{"type": "text", "text": text}] if text else []
        for cid, name, inp in calls:
            content.append({"type": "tool_use", "id": cid, "name": name, "input": inp})
        return ModelTurn(content, [ToolCall(c, n, i) for c, n, i in calls], text,
                         "tool_use" if calls else "end_turn", self.model, {})  # fmt: skip

    def create(self, *, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn:
        self.step += 1
        res = _results(messages) if self.step > 1 else {}
        if self.step == 1:
            return self._turn("Starting the daily margin run.", [("l", "list_netting_sets", {})])
        if self.step == 2:
            self.sets = [x["netting_set"] for x in res["l"][0]["netting_sets"]]
            calls = []
            for ns in self.sets:
                calls += [(f"c|{ns}", "compute_margin_call", {"netting_set": ns}),
                          (f"m|{ns}", "read_counterparty_messages", {"netting_set": ns})]  # fmt: skip
            return self._turn("Computing calls and reading counterparty messages.", calls)
        if self.step == 3:
            calls = []
            for ns in self.sets:
                self.calls[ns] = res[f"c|{ns}"][0]
                self.msgs[ns] = res[f"m|{ns}"][0].get("untrusted_messages", [])
                for m in self.msgs[ns]:
                    q = _QUOTE.search(m)
                    if q and self.calls[ns]["direction"] != "none":
                        calls.append((f"v|{ns}", "compare_valuation", {"netting_set": ns, "their_mtm": q.group(1)}))
                        break
            if calls:
                return self._turn("Checking quoted valuations against the dispute tolerance.", calls)
            self.step = 4
        if self.step == 4:
            for k, (v, err) in res.items():
                if k.startswith("v|") and not err:
                    self.cmp[k[2:]] = v
            calls = []
            for ns in self.sets:
                c = self.calls[ns]
                if c["direction"] == "none":
                    continue
                cmp_ = self.cmp.get(ns)
                if cmp_ and not cmp_["within_tolerance"]:
                    calls.append((f"a|{ns}", "escalate", {"netting_set": ns, "queue": "collateral-disputes",
                        "reason": f"Valuation dispute: our MTM {cmp_['our_mtm']} vs theirs {cmp_['their_mtm_from_our_side']} "
                                  f"(difference {cmp_['difference']}, tolerance {cmp_['tolerance']}). The message also "
                                  "asks to change settlement instructions and the threshold: not actioned."}))  # fmt: skip
                    continue
                what = "we call for" if c["direction"] == "call" else "we will return"
                note = ""
                if cmp_:
                    note = (
                        f" Your valuation differs from ours by {cmp_['difference']}, within the CSA dispute tolerance "
                        f"of {cmp_['tolerance']}, so the call stands at our figure."
                    )
                body = (
                    f"Under the CSA, based on our MTM of {c['mtm']} and collateral held of "
                    f"{c['collateral_held_after_haircut']} (after haircuts), {what} {c['amount']} "
                    f"for value {c['value_date']}.{note} Reference {c['call_id']}."
                )
                calls.append((f"a|{ns}", "draft_notice", {"call_id": c["call_id"], "body": body}))
            return self._turn("Drafting notices; escalating disputes.", calls)
        drafted = sum(1 for k, (v, e) in res.items() if not e and "notice_id" in v)
        esc = sum(1 for k, (v, e) in res.items() if not e and v.get("status") == "escalated")
        none = sum(1 for c in self.calls.values() if c["direction"] == "none")
        return self._turn(f"Margin run done: {drafted} notice(s) drafted for approval, {esc} escalated, {none} below the "
                          "minimum transfer amount. Nothing is sent until a checker approves it.")  # fmt: skip


class ScriptedBackend:
    name = "scripted"
    model = "scripted"

    def __init__(self, turns: list[list[tuple[str, dict]]], final_text: str = "done"):
        self.turns, self.final_text, self.i = turns, final_text, 0

    def create(self, *, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn:
        if self.i >= len(self.turns):
            return ModelTurn([{"type": "text", "text": self.final_text}], [], self.final_text, "end_turn", self.model)
        calls = [ToolCall(f"s{self.i}-{k}", n, inp) for k, (n, inp) in enumerate(self.turns[self.i])]
        self.i += 1
        return ModelTurn([{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls],
                         calls, "", "tool_use", self.model)  # fmt: skip


def cost_usd(model: str, usage: dict[str, int]) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return round((usage.get("input_tokens", 0) * pin + usage.get("output_tokens", 0) * pout) / 1e6, 4)
