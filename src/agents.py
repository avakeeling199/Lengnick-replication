import mesa
import time
import asyncio
from collections import deque
from src.llm.parsing import parse_llm_response
from mesa_llm.llm_agent import LLMAgent
from mesa_llm.reasoning.cot import CoTReasoning
from src.llm.sampling_llm import SamplingModuleLLM
from src.llm.prompts import PROMPT_BUILDERS, PRICE_RESPONSE_FORMAT, WAGE_PROMPT_BUILDERS, WAGE_RESPONSE_FORMAT

class Household(mesa.Agent):
    """Household agents"""

    def __init__(self, model):
        # pass the params to parent class
        super().__init__(model)

        self.w_h = 0 # reservation wage
        self.m_h = 3100 # liquidity
        self.type_a_connections = [] # list of firms 
        self.type_b_connection = None # employment
        self.c_r_h = 0 # demand
        self.income = 0 #income from last month
        self.demand_const = False # was this h demand const?
        self.demand_const_shops = {}
        self.month_unsatisfied = 0 # true unmet demand this month, beyond the 5% tolerance

    def monthly_consumption(self, alpha):
        """
        find each households monthly consumption need. 
        - find avg of all trade connection prices
        - use eq 12 to find consumption
        """
        prices = 0
        for a in self.type_a_connections:
            prices += a.p_f
        p_i_h = prices / len(self.type_a_connections)
        self.c_r_h = min((self.m_h / p_i_h)**alpha, self.m_h / p_i_h)
        self.month_unsatisfied = 0  # reset for the new month

    def buy_goods(self, n):
        """
        each household buys goods from a random type a connection
        - if they cant satisfy the demand - move on to another random type a connection
        - if hh cant afford - buy all they can afford 
        - stop when demand 95% satisfied
        """
        demand = self.c_r_h // 21
        og_demand = demand
        shops = self.random.sample(self.type_a_connections, len(self.type_a_connections))
        satisfied = False
        for shop in shops[:n]:
            # track demand for each firm
            affordable = self.m_h // shop.p_f
            transaction = min(demand, affordable, shop.i_f)

            is_stockout = shop.i_f < demand and shop.i_f < affordable

            if is_stockout:
                self.demand_const = True
                self.demand_const_shops[shop] = self.demand_const_shops.get(shop, 0) + (demand - shop.i_f)

            cost = shop.p_f * transaction
            self.m_h -= cost
            self.m_h = max(self.m_h, 0.0)
            shop.m_f += cost
            shop.i_f -= transaction
            shop.demand += transaction
            demand -= transaction

            if demand <= 0.05 * og_demand:
                satisfied = True
                break

        if not satisfied:
            # true unmet demand for the day, beyond the 5% tolerance
            self.month_unsatisfied += (demand - 0.05 * og_demand)

    def adjust_reservation_wage(self, res_wage_cut):
        """ adjust reservation wage according to last months income"""
        if self.type_b_connection is not None:
            if self.income > self.w_h:
                self.w_h = self.income
        else:
            self.w_h = self.w_h * (1 - res_wage_cut)

    def search_connections(self, psi_price, xi, psi_quant):
        if self.random.random() < psi_price:
            typeA = self.random.choice(self.type_a_connections)
            no_type_as = [f for f in self.model.firms if f not in self.type_a_connections]
            weights = [len(f.workers) for f in no_type_as]
            if sum(weights) == 0:
                new_firm = self.random.choice(no_type_as)
            else:
                new_firm = self.random.choices(no_type_as, weights=weights, k=1)[0]
                #new_firm = self.random.choices(no_type_as, k=1)[0]

            if new_firm.p_f < (1 - xi) * typeA.p_f:
                self.type_a_connections.remove(typeA)
                self.type_a_connections.append(new_firm)
            
        if self.demand_const == True:
            if self.random.random() < psi_quant:
                shops = list(self.demand_const_shops.keys())
                weights = list(self.demand_const_shops.values())
                shop = self.random.choices(shops, weights=weights, k=1)[0]

                if shop in self.type_a_connections:
                    no_type_as = [f for f in self.model.firms if f not in self.type_a_connections]
                    self.type_a_connections.remove(shop)
                    new_shop = self.random.choice(no_type_as)
                    self.type_a_connections.append(new_shop)
        
        self.demand_const = False
        self.demand_const_shops = {}

    def job_search(self, beta, pie):
        # unemployed
        if self.type_b_connection == None:
            firms = self.random.sample(self.model.firms, beta)
            for f in firms:
                if f.open_position == True:
                    if f.w_f >= self.w_h: # "greater than his currently received wage"? or meant to be w_h
                        self.type_b_connection = f
                        f.workers.append(self)
                        f.open_position = False
                        break
        # satisfied
        else:
            if self.type_b_connection.w_f >= self.w_h:
                if self.random.random() < pie:
                    no_type_b = [f for f in self.model.firms if f is not self.type_b_connection]
                    f = self.random.choice(no_type_b)
                    if f.open_position == True:
                        if f.w_f >= self.type_b_connection.w_f:
                            self.type_b_connection.workers.remove(self)
                            self.type_b_connection = f
                            f.workers.append(self)
                            f.open_position = False
            # unsatisfied
            else: 
                no_type_b = [f for f in self.model.firms if f is not self.type_b_connection]
                f = self.random.choice(no_type_b)                
                if f.open_position == True:
                    if f.w_f >= self.w_h or f.w_f >= self.type_b_connection.w_f:
                        self.type_b_connection.workers.remove(self)
                        self.type_b_connection = f
                        f.workers.append(self)
                        f.open_position = False


class Firm(mesa.Agent):
    """Firm agents"""

    def __init__(self, model):
        super().__init__(model)

        self.m_f = 0 # liquidity
        self.i_f = 0 # inventory
        self.p_f = 25 # goods price
        self.w_f = 1428 # wage rate
        self.workers = [] # list of workers
        self.buffer = 0
        self.open_position = False #open position boolean so there can be only one 
        #self.n_positions = 10 - dont need this anymore
        self.months_full = 0
        self.last_wage_bill = None # wages paid last month (for the wage prompt)
        self.paid_in_full = None # could it afford them? False = forced to wage cut
        self.last_profit = None # money paid out to owners last month
        self.last_reserve = None # buffer held back for future wages
        self.demand = 1
        self.to_fire = [] # workers that are being fired next month
        self.i_f_history = deque(maxlen=3)
        self.p_f_history = deque(maxlen=3)
        self.demand_history = deque(maxlen=3) # added histories for the llm prompt

    def produce(self, ld):
        """produce goods"""
        l_f = len(self.workers)
        self.i_f += ld * l_f

    def pay_wages(self):
        """
        firm pays wages to all workers
        either at set wage rate or if cant afford, drop wage
        """
        # add buffer to liquidity and then reset to 0
        self.m_f += self.buffer
        self.buffer = 0
        #guard for if 0 work=ers in firm
        if len(self.workers) == 0:
            self.last_wage_bill, self.paid_in_full = 0.0, True
            return
        l_f = len(self.workers)
        if self.m_f >= self.w_f * l_f:
            self.last_wage_bill, self.paid_in_full = self.w_f * l_f, True
            for h in self.workers:
                self.m_f -= self.w_f
                h.m_h += self.w_f
                # store income
                h.income = self.w_f
        else:
            new_wage = self.m_f / l_f
            self.last_wage_bill, self.paid_in_full = self.m_f, False
            for h in self.workers:
                self.m_f -= new_wage
                h.m_h += new_wage
                # store income
                h.income = new_wage
                # change wage permanently 
                self.w_f = new_wage

    def add_to_buffer(self, chi):
        """add left over liquidity to buffer """
        l_f = len(self.workers)
        if self.m_f > chi * self.w_f * l_f:
            # add to buffer - full amt
            self.buffer += chi * self.w_f * l_f
            self.m_f -= chi * self.w_f * l_f
        elif self.m_f > 0:
            # add to buffer - not full amt
            self.buffer += self.m_f
            self.m_f = 0

    def distribute_profits(self):
        """distribute remaining profit to all hh according to their liquidity"""
        if self.m_f > 0: 
            # distribute profit for each house proportional to m_h
            households = self.model.agents.select(agent_type=Household)
            total_liquid = sum(h.m_h for h in households)
            for h in households:
                h.m_h += (self.m_f / total_liquid) * h.m_h
        self.m_f = 0

    def set_wages(self, gamma, delta):
        """
        set wages for the month
        """
        # draw from uniform dist
        mu = self.random.uniform(0, delta)
        if self.open_position == True:
            if self.w_f <= 0:
                # wage can be driven to exactly 0 in pay_wages() when a firm
                # can't cover payroll; multiplying by (1 + mu) can never lift
                # it back off 0, so give it a nominal floor to recover from.
                self.w_f = 1.0
            self.w_f = self.w_f * (1 + mu)
            #self.w_f = max(1, math.ceil(self.w_f)) # round
            self.months_full = 0

        elif self.months_full >= gamma:
            self.w_f = self.w_f * (1 - mu)
            #self.w_f = math.floor(self.w_f)
            self.months_full = 0
        else:
            self.months_full += 1

    def set_employment(self, phi_emp_upper, phi_emp_lower):
        """
        set employment rate dependant on inventory levels
        """
        i_f_upperbar = phi_emp_upper * self.demand
        i_f_lowerbar = phi_emp_lower * self.demand
        # only if inventory under i_f_lowbar and all positions are currently full
        if self.i_f < i_f_lowerbar:
            self.open_position = (self.to_fire == [])
            self.to_fire = []
        elif self.i_f > i_f_upperbar and len(self.workers) > 0:
            to_fire = self.random.choice(self.workers)
            self.to_fire.append(to_fire)
            self.open_position = False


    def fire_workers(self):
        """ fire workers from last month - 1 month delay"""
        
        for h in self.to_fire:
            if h in self.workers:
                self.workers.remove(h)
                h.type_b_connection = None           
        self.to_fire = []

    def set_employment_and_fire(self, phi_emp_upper, phi_emp_lower):
        """
        merge set employment and fire workers so that they run in the correct order. cancels
        firing if things have changed for the firm and they are now under the lower inv limit
        """
        i_f_upperbar = phi_emp_upper * self.demand
        i_f_lowerbar = phi_emp_lower * self.demand
        # only if inventory under i_f_lowbar and all positions are currently full
        if len(self.workers) == 0 or self.i_f < i_f_lowerbar:
            self.open_position = (self.to_fire == [])
            self.to_fire = []
        if self.to_fire:
            for h in self.to_fire:
                if h in self.workers:
                    self.workers.remove(h)
                    h.type_b_connection = None
            self.to_fire = []

        if self.i_f > i_f_upperbar and len(self.workers) > 0:
            to_fire = self.random.choice(self.workers)
            self.to_fire.append(to_fire)
            self.open_position = False


    def set_prices_rule(self, phi_price_upper, phi_price_lower, ld, theta, phi_emp_upper, vartheta, phi_emp_lower):
        # only consider if inventory in the right amount
        i_f_upperbar = phi_emp_upper * self.demand
        i_f_lowerbar = phi_emp_lower * self.demand
        mc_f = self.w_f / (21 * ld) # marginal costs for the month rather than the day?
        v = self.random.uniform(0, vartheta)

        p_f_upperbar = phi_price_upper * mc_f
        p_f_lowerbar = phi_price_lower * mc_f

        if (self.i_f > i_f_upperbar
                and self.p_f >= p_f_lowerbar 
                and self.random.random() < theta):
            # Lower prices with probability theta when inventory is high and price meets the threshold.
            self.p_f = self.p_f * (1 - v)
            #self.p_f = max(1, math.floor(self.p_f))
        
        if (self.i_f < i_f_lowerbar
                and self.p_f <= p_f_upperbar
                and self.random.random() < theta):
            # Up prices with probability theta when inventory is low and price meets the threshold.
            self.p_f = self.p_f * (1 + v)
            #self.p_f = math.ceil(self.p_f)

        self.demand = 0

class LLMFirm(LLMAgent, Firm):
    """Firm agent with LLM reasoning"""
    BACKENDS = {"direct"}

    def __init__(self, model, llm_model, backend="direct", temperature=0.3,
                api_base=None, reasoning=CoTReasoning):
        if backend not in self.BACKENDS:
            raise ValueError(f"unknown backend {backend!r}; expected one of {sorted(self.BACKENDS)}")
        super().__init__(model=model, reasoning=reasoning, llm_model=llm_model, api_base=api_base)
        #swap in now so that LLMAgent doesnt overwrite
        self.llm = SamplingModuleLLM(llm_model=llm_model, api_base=api_base, temperature=temperature)
        self.wage_log = []
        self.price_log = []
        self.backend = backend

    async def _llm_decide(self, prompt, response_format, field, current_value, **parse_kw):
        """Send one decision prompt and parse the reply. Shared by every LLM decision.

        parse_kw is passed straight to parse_llm_response (e.g. lowerbar/upperbar for
        price, max_change_frac for wage). Returns a dict so callers read fields by name.
        """
        start = time.perf_counter()
        seed = self.model.request_seed(self.unique_id, field.removeprefix("new_")) # "price" or "wage"
        response = await self.llm.agenerate(prompt, response_format=response_format, seed=seed)
        elapsed = time.perf_counter() - start
        resp_text = response.choices[0].message.content
        value, reasoning, ok, action = parse_llm_response(
            resp_text, current_value=current_value, field=field, **parse_kw)
        usage = getattr(response, "usage", None)
        return {
            "value": value, "reasoning": reasoning, "ok": ok, "action": action,
            "elapsed": elapsed, "response": resp_text, "seed": seed,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
        }

    async def aset_price(self, ld, phi_price_upper, phi_price_lower, phi_emp_upper, phi_emp_lower):
        i_f = self.i_f
        demand = self.demand
        p_f = self.p_f
        mc_f = self.w_f / (21 * ld)
        i_f_lowerbar = phi_emp_lower * demand
        i_f_upperbar = phi_emp_upper * demand
        p_f_lowerbar = phi_price_lower * mc_f
        p_f_upperbar = phi_price_upper * mc_f
        build = PROMPT_BUILDERS[getattr(self.model, "prompt_variant", "strict")]
        prompt = build(i_f, p_f, mc_f, demand, self.p_f_history, self.demand_history,
                        self.i_f_history, i_f_lowerbar, i_f_upperbar, p_f_lowerbar, p_f_upperbar)

        price_hist = list(self.p_f_history) # save copy of history before its appended to for prompt log 
        inv_hist = list(self.i_f_history)
        demand_hist = list(self.demand_history)

        band = getattr(self.model, "price_band", True)
        r = await self._llm_decide(prompt, PRICE_RESPONSE_FORMAT, "new_price", p_f,
                                   lowerbar=p_f_lowerbar if band else None,
                                   upperbar=p_f_upperbar if band else None)
        new_price = r["value"]

        self.price_log.append({"step": self.model.counter, "new_price": new_price, "reasoning": r["reasoning"],
                            "ok": r["ok"], "action": r["action"], "elapsed": r["elapsed"], "i_f": i_f, "demand": demand})
        self.demand_history.append(demand)
        self.p_f = new_price
        self.demand = 0
        self.i_f_history.append(self.i_f)
        self.p_f_history.append(self.p_f)
        if getattr(self.model, "prompt_log", None) is not None:
            self.model.prompt_log.append({"month": self.model.counter // 21 + 1, "firm_id": self.unique_id, "i_f": i_f,
            "p_f": p_f, "mc_f": mc_f, "demand": demand, "price_hist": price_hist, "demand_hist": demand_hist, 
            "inv_hist": inv_hist, "i_f_lowerbar": i_f_lowerbar, "i_f_upperbar": i_f_upperbar, 
            "p_f_lowerbar": p_f_lowerbar, "p_f_upperbar": p_f_upperbar, "messages": self.llm._build_messages(prompt), 
            "response": r["response"], "new_price": new_price, "ok": r["ok"], "elapsed": r["elapsed"], 
            "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
            "prompt_variant": getattr(self.model, "prompt_variant", "strict"), "price_band": band, "seed": r["seed"]})
        return new_price, r["ok"]

    async def aset_wage(self, max_change_frac=0.5):
        if self.w_f <= 0:
            self.w_f = 1.0
        w_f = self.w_f
        open_position = self.open_position
        months_full = self.months_full

        build = WAGE_PROMPT_BUILDERS[getattr(self.model, "wage_prompt_variant", "default")]
        employed = sum(len(f.workers) for f in self.model.firms)
        prompt = build(w_f, open_position, months_full,
                        firm_workers=len(self.workers),
                        last_wage_bill=self.last_wage_bill, paid_in_full=self.paid_in_full,
                        last_profit=self.last_profit, last_reserve=self.last_reserve,
                        unemployment=1 - employed / len(self.model.Households))

        r = await self._llm_decide(prompt, WAGE_RESPONSE_FORMAT, "new_wage", w_f,
                                   max_change_frac=max_change_frac)
        new_wage = r["value"]

        self.w_f = new_wage
        self.wage_log.append({"step": self.model.counter, "new_wage": new_wage, "reasoning": r["reasoning"], 
                            "ok": r["ok"], "elapsed": r["elapsed"], "w_f": w_f, "open_position": open_position, 
                            "months_full": months_full, "action": r["action"]})

        # unlike the rule, only a vacancy resets this (the rule also resets after a wage cut),
        # so it matches the prompt's "months in a row without an unfilled vacancy"

        if open_position:
            self.months_full = 0
        else: 
            self.months_full += 1

        if getattr(self.model, "wage_prompt_log", None) is not None:
            self.model.wage_prompt_log.append({"month": self.model.counter // 21 + 1, "firm_id": self.unique_id, 
            "w_f": w_f, "open_position": open_position, "months_full": months_full, "messages": self.llm._build_messages(prompt), 
            "response": r["response"], "new_wage": new_wage, "ok": r["ok"], "action": r["action"], "elapsed": r["elapsed"], 
            "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
            "prompt_variant": getattr(self.model, "wage_prompt_variant", "default"), "seed": r["seed"]})

        return new_wage, r["ok"]

async def arun_firms(firms, method, max_concurrent, **kwargs):
    """await firm.<<method>(**kwargs) for every firm, at most max_concurrent at a time."""
    sem = asyncio.Semaphore(max_concurrent)
    async def run_one(firm):
        async with sem:
            return await getattr(firm, method)(**kwargs)
    return await asyncio.gather(*(run_one(f) for f in firms))