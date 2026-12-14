import mesa
import statistics
from src.agents import Household, Firm, arun_firms, LLMFirm
import asyncio
import hashlib
import time

def distribute_all_profits(model):
    profits = sum(f.m_f for f in model.firms)
    if profits <= 0:
        return

    for f in model.firms:
        f.m_f = 0.0

    households = model.Households
    total_liquidity = sum(h.m_h for h in households)

    if total_liquidity <= 0:
        share = profits // len(households)
        for h in households:
            h.m_h += share
    else:
        for h in households:
            h.m_h += profits * h.m_h / total_liquidity

def _employment(m):
    return sum(1 for h in m.agents.select(agent_type=Household) if h.type_b_connection is not None)

def _avg_price(m):
    return sum(f.p_f for f in m.agents.select(agent_type=Firm)) / m.n_firms

def _avg_wage(m):
    return sum(f.w_f for f in m.agents.select(agent_type=Firm)) / m.n_firms

def _total_inv(m):
    return sum(f.i_f for f in m.agents.select(agent_type=Firm))

def _price_std(m):
    return statistics.stdev([f.p_f for f in m.agents.select(agent_type=Firm)])

def _wage_std(m):
    return statistics.stdev([f.w_f for f in m.agents.select(agent_type=Firm)])

def _inv_std(m):
    return statistics.stdev([f.i_f for f in m.agents.select(agent_type=Firm)])

def _num_open_positions(m):
    return sum(1 for f in m.agents.select(agent_type=Firm) if f.open_position)

def _hh_liquidity(m):
    return sum(h.m_h for h in m.agents.select(agent_type=Household))

def _firm_liquidity(m):
    return sum(f.m_f + f.buffer for f in m.agents.select(agent_type=Firm))

def _unsatisfied_demand_pct(m):
    return m.last_unsat_pct

class LegnickModel(mesa.Model):
    """the Legnick model"""
    
    def __init__(self, n_households, n_firms, seed, alpha, n, ld, chi, gamma, delta, phi_emp_upper, phi_emp_lower, phi_price_lower, 
                phi_price_upper, vartheta, theta, psi_price, xi, psi_quant, beta, pie, pricing_mode, llm_model=None, llm_api_base=None, 
                llm_temperature=0.3, llm_backend="direct", max_concurrent=12, log_prompts=False, prompt_variant="strict", price_band=True,
                wage_mode="rule", wage_max_change_frac=0.5, wage_prompt_variant="default", log_wage_prompts=False,
                llm_seed=None):
        super().__init__(rng=seed)
        self.n_households = n_households
        self.n_firms = n_firms
        self.counter = 0
        self.alpha = alpha
        self.n = n
        self.ld = ld
        self.chi = chi
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.phi_emp_upper = phi_emp_upper
        self.phi_emp_lower = phi_emp_lower
        self.phi_price_lower = phi_price_lower
        self.phi_price_upper = phi_price_upper
        self.vartheta = vartheta
        self.theta = theta
        self.psi_price = psi_price
        self.xi = xi
        self.psi_quant = psi_quant
        self.pie = pie
        self.pricing_mode = pricing_mode
        self.timings = []
        self.max_concurrent = max_concurrent
        self.prompt_log = [] if log_prompts else None
        self.prompt_variant = prompt_variant
        self.price_band = price_band
        self.wage_mode = wage_mode
        self.wage_max_change_frac = wage_max_change_frac
        self.wage_prompt_variant = wage_prompt_variant
        self.wage_prompt_log = [] if log_wage_prompts else None
        self.llm_seed = llm_seed

        if "llm" in (pricing_mode, wage_mode) and llm_model is None: 
            raise ValueError("pricing_mode or wage_mode = 'llm' requires llm_model (e.g. 'ollama/llama3.2:3b')")

        if wage_mode not in ("rule", "llm"):
            raise ValueError(f"unknown wage_mode {wage_mode!r}")
        # data collection
        self.datacollector = mesa.DataCollector(
        model_reporters={
            "Employment": _employment,
            "AvgPrice": _avg_price,
            "AvgWage": _avg_wage,
            "TotalInv": _total_inv,
            "PriceStd": _price_std,
            "WageStd": _wage_std,
            "InvStd": _inv_std,
            "NumOpenPositions": _num_open_positions,
            "HHLiquidity": _hh_liquidity,
            "FirmLiquidity": _firm_liquidity,
            "UnsatisfiedDemandPct": _unsatisfied_demand_pct,
    },
)

        # create agents
        Household.create_agents(model=self, n=n_households)
        if pricing_mode == "llm" or wage_mode == "llm":
            LLMFirm.create_agents(model=self, n=n_firms, llm_model=llm_model, api_base=llm_api_base, temperature=llm_temperature, backend=llm_backend)
        else:
            Firm.create_agents(model=self, n=n_firms)

        self.Households = self.agents.select(agent_type = Household)
        self.firms = list(self.agents.select(agent_type = Firm))

        self.last_unsat_pct = 0.0
        self.firm_snapshots = []

        # initialise trading connectons (type a)

        for h in self.Households:
            
            type_a = self.random.sample(self.firms, 7)
            h.type_a_connections = type_a


    def request_seed(self, firm_id, decision):
        """Sampling seed for one LLM request, or None if the run has no --llm-seed.

        Each (month, firm, decision) gets its own seed, so firms in the same state
        still get different draws, and re-running with the same --llm-seed repeats them.
        getattr: checkpoints saved before llm_seed existed have no attribute.
        """
        base = getattr(self, "llm_seed", None)
        if base is None:
            return None
        month = self.counter // 21 + 1
        key = f"{base}:{month}:{firm_id}:{decision}".encode()
        return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") & 0x7FFFFFFF # fits a signed 32-bit int

    def step(self):
        self.counter += 1
        # collect data
        self.datacollector.collect(self)

        hh_order = list(self.Households)
        self.random.shuffle(hh_order)

        if self.counter % 21 == 1:
            #print(f"BEGINNING OF MONTH, counter={self.counter}")

            # beginning of month
            # save time of month start
            self._month_t0 = time.perf_counter()
            # firms:
            # each decide how to set w_f
            t_wage = time.perf_counter()
            if self.wage_mode == "llm":
                asyncio.run(arun_firms(self.firms, "aset_wage", self.max_concurrent,
                                        max_change_frac=self.wage_max_change_frac))
            else:
                self.agents.select(agent_type =Firm).do("set_wages", gamma=self.gamma, delta=self.delta)
            self._wage_wall_s = time.perf_counter() - t_wage
            # set employment demand and fire workers from last month
            self.agents.select(agent_type=Firm).do("set_employment_and_fire", phi_emp_upper=self.phi_emp_upper, 
                                                    phi_emp_lower=self.phi_emp_lower)

            # set prices
            if self.pricing_mode == "llm":
                t_price = time.perf_counter()
                asyncio.run(arun_firms(self.firms, "aset_price", self.max_concurrent, ld=self.ld,
                                          phi_price_upper=self.phi_price_upper,
                                          phi_price_lower=self.phi_price_lower,
                                          phi_emp_upper=self.phi_emp_upper,
                                          phi_emp_lower=self.phi_emp_lower))
                self._pricing_wall_s = time.perf_counter() - t_price
            else:
                t_price = time.perf_counter()
                self.agents.select(agent_type=Firm).do("set_prices_rule", phi_price_upper=self.phi_price_upper, 
                                                        phi_price_lower=self.phi_price_lower, 
                                                        ld=self.ld,
                                                        theta=self.theta,
                                                        phi_emp_upper=self.phi_emp_upper,
                                                        vartheta=self.vartheta,
                                                        phi_emp_lower=self.phi_emp_lower)
                self._pricing_wall_s = time.perf_counter() - t_price
            
            # households:
            # shuffle once, reuse the same order for every procedure this month start 
            # each search for better type_a connections
            for h in hh_order:
                h.search_connections(psi_price=self.psi_price, xi=self.xi, psi_quant=self.psi_quant)
            # job search 
            for h in hh_order:
                h.job_search(beta=self.beta, pie=self.pie)
            # decide how much m_h to spend on consumption goods
            for h in hh_order:
                h.monthly_consumption(alpha=self.alpha)
            

        # daily: 
        # households:
        # use their m_h to buy goods from random type_a connection
        # demand is equally spread thru month
        for h in hh_order:
            h.buy_goods(n=self.n)
        
        # firms produce
        self.agents.select(agent_type=Firm).do("produce", ld=self.ld)


        if self.counter % 21 == 0:
            #print(f"END OF MONTH, counter={self.counter}")
            # end of month:
            # firms:
            # use their m_f to pay wages, build buffer and pay profits
            
            self.agents.select(agent_type=Firm).do("pay_wages")
            self.agents.select(agent_type=Firm).do("add_to_buffer", chi=self.chi)
            #self.agents.select(agent_type=Firm).do("distribute_profits")
            total_unsat = sum(h.month_unsatisfied for h in self.Households)
            total_planned = sum(h.c_r_h for h in self.Households)
            self.last_unsat_pct = (total_unsat / total_planned * 100) if total_planned > 0 else 0.0

            month_num = self.counter // 21
            for f in self.firms:
                snapshot = {
                    'month': month_num, 'firm_id': f.unique_id,
                    'num_workers': len(f.workers), 'price': f.p_f,
                    'wage': f.w_f, 'inventory': f.i_f, 'demand': f.demand,
                }
                if self.pricing_mode == 'llm' and f.price_log:
                    _, logged_price, reasoning, ok, action, elapsed, input_i_f, input_demand = f.price_log[-1]
                    snapshot['llm_reasoning'] = reasoning
                    snapshot['llm_ok'] = ok
                    snapshot['llm_elapsed'] = elapsed
                    snapshot['llm_input_inventory'] = input_i_f
                    snapshot['llm_input_demand'] = input_demand
                    snapshot['llm_action'] = action
                if self.wage_mode == "llm" and f.wage_log:
                    w = f.wage_log[-1]
                    snapshot['llm_wage_ok'] = w['ok']
                    snapshot['llm_wage_action'] = w['action']
                    snapshot['llm_wage_reasoning'] = w['reasoning']
                    snapshot['llm_wage_elapsed'] = w['elapsed']
                    snapshot['llm_wage_input_open_position'] = w['open_position']
                    snapshot['llm_wage_input_months_full'] = w['months_full']
                self.firm_snapshots.append(snapshot)
            for f in self.firms:
                f.last_profit = f.m_f # left after wages and the buffer: what gets paid out 
                f.last_reserve = f.buffer
            distribute_all_profits(self)


            # households:
            # adjust w_h depending on income
            self.agents.select(agent_type=Household).do("adjust_reservation_wage")

            # calc time 
            month_wall_s = time.perf_counter() - self._month_t0
            self.timings.append({
                'month': month_num,
                'month_wall_s': month_wall_s,
                'pricing_wall_s': self._pricing_wall_s,
                'wage_wall_s': self._wage_wall_s,
                'other_s': month_wall_s - self._pricing_wall_s - self._wage_wall_s
            })




            



