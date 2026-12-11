"""Test doubles shared by the LLM tests."""
import json
from types import SimpleNamespace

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

class StateFakeLLM:
    """Deterministic stand-in that reads the firm's state: raises price 1% / wage 0.5%.
    Unlike a fixed reply, this actually moves prices and wages through the LLM path."""

    def __init__(self, firm):
        self.firm = firm

    async def agenerate(self, prompt, response_format=None, **kwargs):
        if response_format is WAGE_RESPONSE_FORMAT:
            body = {"action": "raise", "new_wage": self.firm.w_f * 1.005, "reasoning": "fake"}
        else:
            body = {"action": "raise", "new_price": self.firm.p_f * 1.01, "reasoning": "fake"}
        msg = SimpleNamespace(content=json.dumps(body))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

    def _build_messages(self, prompt):
        return [{"role": "user", "content": prompt}]