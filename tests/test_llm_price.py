"""
Tests for LLMFirm.aset_price and the pricing_mode="llm" path through the model,
including the per-firm snapshot columns that the plotting scripts read.

No real LLM is called: each firm's .llm is swapped for FakeLLM (tests/fakes.py).
"""
import asyncio
import json

import pytest  # type: ignore[import]

from src.agents import LLMFirm
from src.config import PARAMS
from src.model import LegnickModel
from tests.fakes import FakeLLM

# snapshot columns written for LLM pricing; scripts depend on these names
PRICE_SNAPSHOT_COLS = {"llm_pricing_reasoning", "llm_pricing_ok", "llm_pricing_elapsed",
                       "llm_pricing_input_inventory", "llm_pricing_input_demand", "llm_pricing_action"}


def reply(action, new_price):
    return json.dumps({"action": action, "new_price": new_price, "reasoning": "test"})


@pytest.fixture
def m():
    p = dict(PARAMS)
    # n_firms must be > 7 (households search among firms they are not connected to)
    p.update(n_households=20, n_firms=10, seed=1, pricing_mode="llm",
             wage_mode="rule", llm_model="ollama/llama3.2:3b")
    return LegnickModel(**p)


@pytest.fixture
def firm(m):
    f = m.firms[0]
    # mc_f = w_f / (21 * ld) = 10, so the price band is 10.25-11.5 and a
    # move from 10 to 10.5 is never blocked by it
    f.w_f = 10 * 21 * m.ld
    f.p_f = 10.0
    return f


def set_price(firm, content):
    firm.llm = FakeLLM(content)
    m = firm.model
    return asyncio.run(firm.aset_price(ld=m.ld, phi_price_upper=m.phi_price_upper,
                                       phi_price_lower=m.phi_price_lower,
                                       phi_emp_upper=m.phi_emp_upper,
                                       phi_emp_lower=m.phi_emp_lower))


# --- the decision itself ---------------------------------------------------------

def test_raise_is_applied_and_logged(firm):
    firm.i_f, firm.demand = 50, 80
    assert set_price(firm, reply("raise", 10.5)) == (10.5, True)
    assert firm.p_f == 10.5

    log = firm.price_log[-1]
    assert isinstance(log, dict)
    assert (log["new_price"], log["ok"], log["action"], log["reasoning"]) == (10.5, True, "raise", "test")
    # inputs are what the LLM saw, recorded before demand is reset
    assert (log["i_f"], log["demand"]) == (50, 80)
    assert log["step"] == firm.model.counter
    assert log["elapsed"] >= 0


def test_bad_reply_keeps_the_price(firm):
    new_price, ok = set_price(firm, "nonsense")
    assert (new_price, ok, firm.p_f) == (10.0, False, 10.0)
    assert firm.price_log[-1]["action"] is None


def test_demand_reset_and_history_appended(firm):
    firm.demand = 80
    set_price(firm, reply("hold", 10.0))
    assert firm.demand == 0
    assert firm.demand_history[-1] == 80
    assert firm.p_f_history[-1] == 10.0


# --- whole month through the model -----------------------------------------------

def test_one_month_snapshot_has_llm_price_columns(m):
    for f in m.firms:
        f.llm = FakeLLM(reply("hold", 1.0))  # hold ignores the number
    for _ in range(21):
        m.step()

    assert len(m.firm_snapshots) == len(m.firms)
    for f, snap in zip(m.firms, m.firm_snapshots):
        assert PRICE_SNAPSHOT_COLS <= snap.keys()
        log = f.price_log[-1]
        assert snap["llm_pricing_ok"] is True
        assert snap["llm_pricing_action"] == "hold"
        assert snap["llm_pricing_reasoning"] == "test"
        assert snap["llm_pricing_elapsed"] == log["elapsed"]
        assert snap["llm_pricing_input_inventory"] == log["i_f"]
        assert snap["llm_pricing_input_demand"] == log["demand"]
    assert "pricing_wall_s" in m.timings[-1]


def test_rule_pricing_writes_no_llm_columns():
    p = dict(PARAMS)
    p.update(n_households=20, n_firms=10, seed=1, pricing_mode="rule", wage_mode="rule")
    m = LegnickModel(**p)
    for _ in range(21):
        m.step()
    assert all(not (PRICE_SNAPSHOT_COLS & s.keys()) for s in m.firm_snapshots)
