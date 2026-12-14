"""
Tests for --llm-seed: each LLM request gets a seed from (base seed, month, firm, decision).
No real LLM is called (see FakeLLM in test_llm_wage.py).
"""
import asyncio
import json
from types import SimpleNamespace

from src.config import PARAMS
from src.model import LegnickModel


class SeedRecordingLLM:
    """Returns a fixed 'hold' reply and records the seed of each request."""

    def __init__(self, field, value):
        self.reply = json.dumps({"action": "hold", field: value, "reasoning": "test"})
        self.seeds = []

    async def agenerate(self, prompt, seed=None, **kwargs):
        self.seeds.append(seed)
        msg = SimpleNamespace(content=self.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

    def _build_messages(self, prompt):
        return [{"role": "user", "content": prompt}]


def make_model(llm_seed):
    p = dict(PARAMS)
    p.update(n_households=20, n_firms=10, seed=1, pricing_mode="llm", wage_mode="llm",
             llm_model="ollama/llama3.2:3b", llm_seed=llm_seed)
    return LegnickModel(**p)


def test_no_seed_by_default():
    assert make_model(None).request_seed(0, "price") is None


def test_seed_repeats_for_same_inputs():
    assert make_model(1).request_seed(3, "price") == make_model(1).request_seed(3, "price")


def test_seed_differs_by_firm_decision_month_and_base():
    m = make_model(1)
    s = m.request_seed(3, "price")
    assert s != m.request_seed(4, "price")
    assert s != m.request_seed(3, "wage")
    assert s != make_model(2).request_seed(3, "price")
    m.counter += 21  # next month
    assert s != m.request_seed(3, "price")


def test_seed_fits_32_bit():
    m = make_model(123456789)
    assert all(0 <= m.request_seed(f.unique_id, d) < 2**31 for f in m.firms for d in ("price", "wage"))


def test_firms_send_their_seed():
    m = make_model(1)
    firm = m.firms[0]
    firm.llm = SeedRecordingLLM("new_wage", firm.w_f or 1.0)
    asyncio.run(firm.aset_wage())
    firm.llm = SeedRecordingLLM("new_price", firm.p_f)
    asyncio.run(firm.aset_price(m.ld, m.phi_price_upper, m.phi_price_lower, m.phi_emp_upper, m.phi_emp_lower))
    assert firm.llm.seeds == [m.request_seed(firm.unique_id, "price")]
