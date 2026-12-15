from src.decisions.base import Decision


class PriceDecision(Decision):
    name = "pricing"
    rule_method = "set_prices_rule"
    llm_method = "aset_price"
    log_attr = "price_log"
    snapshot_fields = {"reasoning": "reasoning", "ok": "ok", "elapsed": "elapsed",
                       "input_inventory": "i_f", "input_demand": "demand", "action": "action"}

    def rule_kwargs(self, m):
        return dict(phi_price_upper=m.phi_price_upper, 
                    phi_price_lower=m.phi_price_lower, 
                    ld=m.ld,
                    theta=m.theta,
                    phi_emp_upper=m.phi_emp_upper,
                    vartheta=m.vartheta,
                    phi_emp_lower=m.phi_emp_lower)  

    def llm_kwargs(self, m):
        return dict(ld=m.ld,
                    phi_price_upper=m.phi_price_upper,
                    phi_price_lower=m.phi_price_lower,
                    phi_emp_upper=m.phi_emp_upper,
                    phi_emp_lower=m.phi_emp_lower)   