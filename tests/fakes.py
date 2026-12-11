"""Test doubles shared by the LLM tests."""
import json
from types import SimpleNamespace
import zlib

from src.llm.prompts import WAGE_RESPONSE_FORMAT

class FakeLLM:
    """Stands in for SamplingModuleLLM: returns a fixed reply, records prompts, no network."""

    def __init__(self, content):
        self.content = content
        self.prompts = []

    async def agenerate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        msg = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

    def _build_messages(self, prompt):
        return [{"role": "user", "content": prompt}]

FAULTS = [
    lambda f, cur: "this is not json",                                   # JSONDecodeError
    lambda f, cur: json.dumps({"action": "raise", "reasoning": "x"}),    # KeyError
    lambda f, cur: json.dumps({"action": "raise", f: "abc"}),            # ValueError
    lambda f, cur: json.dumps({"action": "lower", f: -1.0}),             # non-positive
    lambda f, cur: json.dumps({"action": "raise", f: cur * 3}),          # implausible jump
]

class StateFakeLLM:
    """Deterministic stand-in: moves price/wage up or down from firm state, and returns a
    bad response fault_rate of the time. Faults are picked by hashing (seed, firm, step),
    never by model.random, so the fake adds no draws and doesn't depend on call order."""

    def __init__(self, firm, seed=0, fault_rate=0.15):
        self.firm, self.seed, self.fault_rate = firm, seed, fault_rate

    def _h(self, kind):
        key = f"{self.seed}|{self.firm.unique_id}|{self.firm.model.counter}|{kind}"
        return zlib.crc32(key.encode())

    async def agenerate(self, prompt, response_format=None, **kwargs):
        f = self.firm
        if response_format is WAGE_RESPONSE_FORMAT:
            field, kind, cur = "new_wage", "wage", f.w_f
            up = f.open_position                      # vacancy -> raise wage
        else:
            field, kind, cur = "new_price", "price", f.p_f
            up = f.i_f < f.demand                     # low stock vs demand -> raise price
        h = self._h(kind)
        if (h % 1000) / 1000 < self.fault_rate:
            content = FAULTS[(h // 1000) % len(FAULTS)](field, cur)
        elif (h // 7) % 5 == 0:
            content = json.dumps({"action": "hold", field: cur, "reasoning": "fake"})
        else:
            new = cur * (1.01 if up else 0.99)
            content = json.dumps({"action": "raise" if up else "lower", field: new, "reasoning": "fake"})
        msg = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

    def _build_messages(self, prompt):
        return [{"role": "user", "content": prompt}]