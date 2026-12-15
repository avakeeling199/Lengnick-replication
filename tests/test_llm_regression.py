"""
Regression guard: the llm-based model must behave exactly as it did before
the LLM wage work, so llm-vs-llm and rule-vs-LLM comparisons stay valid.

The expected values were produced on `main` at commit df9e962 with the same parameters as below. They are compared with
`==`, not approximately: any change to rule behaviour, including an extra or
missing random draw, should fail this test. If a later change alters the rule
model on purpose, regenerate the numbers and say why in the commit message.
"""
from src.agents import LLMFirm
from src.config import PARAMS
from src.model import LegnickModel
from tests.fakes import StateFakeLLM

MONTHS = 12

# from modularise @ df9e962: n_households=200, n_firms=20, seed=7, 12 months
EXPECTED_AVG_PRICE = 25.541006250000002
EXPECTED_AVG_WAGE = 1311.8558808734713
EXPECTED_EMPLOYMENT = 182
EXPECTED_PRICE_OK = 209
EXPECTED_WAGE_OK = 211
EXPECTED_NEXT_RANDOM = 0.3146919139668417


def _llm_model():
    p = dict(PARAMS)
    p.update(n_households=200, n_firms=20, seed=7, pricing_mode="llm", 
            wage_mode="llm", llm_model="ollama/fake")
    m = LegnickModel(**p)
    for f in m.firms:
        f.llm = StateFakeLLM(f, seed=7)
    return m


def test_llm_model_matches_main_fingerprint():
    m = _llm_model()
    for _ in range(21 * MONTHS):
        m.step()
    last = m.datacollector.get_model_vars_dataframe().iloc[-1]

    assert float(last.AvgPrice) == EXPECTED_AVG_PRICE
    assert float(last.AvgWage) == EXPECTED_AVG_WAGE
    assert int(last.Employment) == EXPECTED_EMPLOYMENT
    assert sum(e["ok"] for f in m.firms for e in f.price_log) == EXPECTED_PRICE_OK
    assert sum(e["ok"] for f in m.firms for e in f.wage_log) == EXPECTED_WAGE_OK
    # same RNG state => same sequence of random draws over the whole run
    assert m.random.random() == EXPECTED_NEXT_RANDOM


def test_llm_mode_uses_llm_firms():
    m = _llm_model()
    assert all(isinstance(f, LLMFirm) for f in m.firms)
