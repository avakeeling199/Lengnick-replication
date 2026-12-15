import asyncio
from src.agents import Firm, arun_firms


class Decision:
    """One firm decision that can run as a rule or via the LLM."""
    name = None            # "wage" / "pricing": timer phase + snapshot prefix
    rule_method = None     # Firm method used in rule mode
    llm_method = None      # LLMFirm async method used in llm mode
    log_attr = None        # firm attribute holding this decision's log, e.g. "price_log"
    snapshot_fields = {}   # snapshot column suffix -> key in the log dict

    def __init__(self, mode):
        if mode not in ("rule", "llm"):
            raise ValueError(f"unknown {self.name} mode {mode!r}")
        self.mode = mode

    def rule_kwargs(self, model):
        return {}

    def llm_kwargs(self, model):
        return {}

    def run(self, model):
        with model.timer.phase(self.name):
            if self.mode == "llm":
                    asyncio.run(arun_firms(model.firms, self.llm_method, model.max_concurrent,
                                            **self.llm_kwargs(model)))
            else:
                model.agents.select(agent_type =Firm).do(self.rule_method, **self.rule_kwargs(model))

    def snapshot(self, firm):
        """Columns this decision adds to a firm's monthly snapshot."""
        if self.mode != "llm":
            return {}
        log = getattr(firm, self.log_attr)
        if not log:
            return {}
        last = log[-1]
        return {f"llm_{self.name}_{col}": last[key] for col, key in self.snapshot_fields.items()}