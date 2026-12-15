"""Same seed + deterministic fake LLM => bit-identical run.

Guards against anything that makes LLM-mode runs non-reproducible, e.g. a
self.random call inside an async firm method (its order would then depend on
which LLM call finished first), or an unseeded RNG.
"""
import pandas as pd
import pytest  # type: ignore[import]

from src.config import PARAMS
from src.model import LegnickModel
from tests.fakes import StateFakeLLM

MONTHS = 12


def run(seed, pricing_mode="llm", wage_mode="llm", months=MONTHS):
    p = dict(PARAMS)
    p.update(n_households=200, n_firms=20, seed=seed, pricing_mode=pricing_mode,
             wage_mode=wage_mode, llm_model="ollama/fake", log_prompts=True)
    m = LegnickModel(**p)
    for f in m.firms:
        f.llm = StateFakeLLM(f, seed=seed)
    for _ in range(months * 21):
        m.step()
    macro = m.datacollector.get_model_vars_dataframe()
    snaps = pd.DataFrame(m.firm_snapshots)
    snaps = snaps.drop(columns=[c for c in snaps if c.endswith("_elapsed")])  # wall-clock
    return macro, snaps, m.random.random(), m


@pytest.mark.parametrize("pricing_mode,wage_mode",
                         [("llm", "rule"), ("rule", "llm"), ("llm", "llm")])
def test_same_seed_same_run(pricing_mode, wage_mode):
    macro_a, snaps_a, rng_a, _ = run(7, pricing_mode, wage_mode)
    macro_b, snaps_b, rng_b, _ = run(7, pricing_mode, wage_mode)
    pd.testing.assert_frame_equal(macro_a, macro_b, check_exact=True)
    pd.testing.assert_frame_equal(snaps_a, snaps_b, check_exact=True)
    assert rng_a == rng_b  # same number of draws in the same order


def test_different_seed_differs():
    """Sanity: proves the test above can fail, not that both runs are trivially empty."""
    macro_a, _, _, _ = run(7)
    macro_c, _, _, _ = run(8)
    assert not macro_a.equals(macro_c)

def test_fallback_paths_are_exercised():
    *_, m = run(7)
    reasons = [p["reasoning"] for f in m.firms for p in f.price_log]
    for marker in ("PARSE_FAILURE", "REJECTED (non-positive", "REJECTED (implausible"):
        assert any(r.startswith(marker) for r in reasons), f"never hit {marker}"

    reasons = [w["reasoning"] for f in m.firms for w in f.wage_log]
    for marker in ("PARSE_FAILURE", "REJECTED (non-positive", "REJECTED (implausible"):
        assert any(r.startswith(marker) for r in reasons), f"never hit {marker}"
