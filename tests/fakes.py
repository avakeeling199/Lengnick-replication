"""Test doubles shared by the LLM tests."""
from types import SimpleNamespace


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
