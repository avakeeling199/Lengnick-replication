from src.decisions.base import Decision


class WageDecision(Decision):
    name = "wage"
    rule_method = "set_wages"
    llm_method = "aset_wage"
    log_attr = "wage_log"
    snapshot_fields = {"reasoning": "reasoning", "ok": "ok", "elapsed": "elapsed",
                       "input_open_position": "open_position", "input_months_full": "months_full", "action": "action"}

    def rule_kwargs(self, m):
        return dict(gamma=m.gamma,
                    delta=m.delta)  

    def llm_kwargs(self, m):
        return dict(max_change_frac=m.wage_max_change_frac)   