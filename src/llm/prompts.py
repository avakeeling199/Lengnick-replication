from src.config import PARAMS

PRICE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "price_decision",
        "schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["hold", "raise", "lower"]},
                "new_price": {"type": "number"},
                "reasoning": {"type": "string"},
            },
            "required": ["action", "new_price", "reasoning"],
        },
    },
}

WAGE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "wage_decision",
        "schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["hold", "raise", "lower"]},
                "new_wage": {"type": "number"},
                "reasoning": {"type": "string"},
            },
            "required": ["action", "new_wage", "reasoning"],
        },
    },    
}

GOAL_AND_MARKET = (
    "You run a firm that produces and sells one good in a simple closed economy. "
    "Each month you set the price of your good. Your goal is to keep the firm "
    "profitable over the long run.\n\n"
    "How your market works: your workers produce goods each month, and goods you "
    "do not sell stay in your warehouse as inventory. Households buy from the firms "
    "they are connected to and may switch to firms that charge lower prices. "
    "Marginal cost is what it costs you to produce one more unit this month.\n\n"
    "Changing your price is not free in practice: relabeling and catalogue updates "
    "take effort, and customers who see your price move around too much lose trust "
    "and shop elsewhere.\n\n"
)

RESPONSE_INSTRUCTIONS = (
    "Decide your price for next month. Respond ONLY with JSON in this exact schema:\n"
    '{"action": "hold" | "raise" | "lower", "new_price": <float>, '
    '"reasoning": "<one_sentence>"}\n'
    'If action is "hold", set new_price equal to the current price.'
)

def _state_and_history(i_f, p_f, mc_f, demand, price_history, demand_history, inventory_history):
    """The firm's current numbers and recent history, with no advice on how to use them."""
    text = (
        "Current state:\n"
        f"- Inventory: {i_f}\n"
        f"- Current price: {p_f}\n"
        f"- Marginal cost this month: {mc_f:.2f}\n"
        f"- Units sold last month: {demand}\n"
    )
    if price_history or demand_history or inventory_history:
        text += (
            "\nRecent history (oldest to most recent, before this month):\n"
            f"- Prices: {list(price_history or [])}\n"
            f"- Units sold: {list(demand_history or [])}\n"
            f"- Inventory: {list(inventory_history or [])}\n"
        )
    return text

def build_goal_state_prompt(i_f, p_f, mc_f, demand, price_history=None, demand_history=None,
                            inventory_history=None, i_f_lowerbar=None, i_f_upperbar=None,
                            p_f_lowerbar=None, p_f_upperbar=None):
    """Goal and facts only: no decision rule, no bands, no advice."""
    return (GOAL_AND_MARKET
            + _state_and_history(i_f, p_f, mc_f, demand, price_history, demand_history, inventory_history)
            + "\n" + RESPONSE_INSTRUCTIONS)
    
def build_rule_context_prompt(i_f, p_f, mc_f, demand, price_history=None, demand_history=None,
                              inventory_history=None, i_f_lowerbar=None, i_f_upperbar=None,
                              p_f_lowerbar=None, p_f_upperbar=None):
    """Goal and facts, plus the rule described as what other firms commonly do (optional)."""
    context = (
        "Context: many firms in this economy use a simple rule of thumb. They raise "
        f"their price when inventory falls below {i_f_lowerbar:.1f} units (a quarter of "
        f"last month's sales) and lower it when inventory exceeds {i_f_upperbar:.1f} units "
        f"(one month of sales), keeping their price between {p_f_lowerbar:.2f} and "
        f"{p_f_upperbar:.2f} (1.025 to 1.15 times marginal cost). You may follow this "
        "rule, adapt it, or ignore it if you think a different price serves your goal "
        "better.\n\n"
    )
    return (GOAL_AND_MARKET + context
            + _state_and_history(i_f, p_f, mc_f, demand, price_history, demand_history, inventory_history)
            + "\n" + RESPONSE_INSTRUCTIONS)

def build_price_prompt(i_f, p_f, mc_f, demand, price_history=None, demand_history=None,
                        inventory_history=None, i_f_lowerbar=None, i_f_upperbar=None,
                        p_f_lowerbar=None, p_f_upperbar=None):
    history_section = ""
    if price_history or demand_history or inventory_history:
        price_history = price_history or []
        demand_history = demand_history or []
        inventory_history = inventory_history or []
        history_section = (
            "\nRecent history (oldest to most recent, before this month):\n"
            f"- Prices: {list(price_history)}\n"
            f"- Realised demand: {list(demand_history)}\n"
            f"- Inventory: {list(inventory_history)}\n"
            "Check whether your last price change actually worked: did "
            "inventory move back toward its target band afterwards? If it "
            "did and you are still outside the band, a similar move may "
            "still be justified. If inventory is now back within its band, "
            "that is evidence to hold or reverse.\n"
        )

    bands_section = ""
    if i_f_lowerbar is not None and i_f_upperbar is not None:
        bands_section += (
            f"- Inventory target band: {i_f_lowerbar:.1f} to {i_f_upperbar:.1f}. "
            "Below this band you are understocked (a signal to raise price); "
            "above it you are overstocked (a signal to lower price); inside "
            "it, inventory alone does not justify a change.\n"
        )
    if p_f_lowerbar is not None and p_f_upperbar is not None:
        bands_section += (
            f"- Price band relative to marginal cost: {p_f_lowerbar:.2f} to "
            f"{p_f_upperbar:.2f}. You can move outside this band if the "
            "evidence justifies it, but once price has reached an edge, "
            "further moves in that same direction will be blocked -- only "
            "a move back toward the band will take effect.\n"
        )

    return (
        "You are the pricing manager for a firm in a simple closed economy. "
        "Each month you decide whether to raise, lower, or hold your goods "
        "price, based on your inventory levels relative to recent demand.\n\n"
        "How to read inventory: inventory is UNSOLD stock sitting in your "
        "warehouse. High or rising inventory relative to demand means goods "
        "are NOT selling fast enough -- that is a signal to LOWER your "
        "price, not raise it. Low or falling inventory relative to demand "
        "means customers are buying faster than you can restock -- that is "
        "a signal to RAISE your price. Do not confuse rising inventory with "
        "rising demand; they point in opposite directions for pricing.\n\n"
        "How to read marginal cost: this is what it costs you to produce "
        "one more unit this month. Selling at or below marginal cost means "
        "you lose money on every unit you sell, so it is not a sustainable "
        "response to weak demand or a glut of inventory -- if a price cut "
        "would take you to or below marginal cost, that is a sign the cut "
        "is too large, not a reason to make it anyway. Weigh this against "
        "the inventory and demand evidence rather than treating it as a "
        "hard rule.\n\n"
        "Changing your price is not free in practice: relabeling and "
        "catalogue updates take effort, and customers who see your price "
        "move around too much lose trust and shop elsewhere. Only raise or "
        "lower when the evidence clearly justifies it. If the trend in "
        "demand and inventory is mixed or inconclusive, hold your price.\n\n"
        "Size the change to match the evidence: a small, borderline "
        "mismatch between demand and inventory calls for a small price "
        "adjustment; a large, clear-cut mismatch justifies a larger one. "
        "Don't default to the same fixed step every time -- think about "
        "how big a change the current situation actually warrants, as a "
        "proportion of your current price.\n\n"
        f"Current state:\n"
        f"- Inventory: {i_f}\n"
        f"- Current price: {p_f}\n"
        f"- Marginal cost this month: {mc_f}\n"
        f"- Realised demand last month: {demand}\n"
        f"{bands_section}"
        f"{history_section}\n"
        "Decide your action for next month. Respond ONLY with JSON in this "
        "exact schema:\n"
        '{"action": "hold" | "raise" | "lower", "new_price": <float>, '
        '"reasoning": "<one_sentence>"}\n'
        'If action is "hold", set new_price equal to the current price.'
    )

WAGE_GOAL_AND_MARKET = (
    "You run a firm that produces and sells one good in a simple closed economy. "
    "Each month you set the wage you pay each of your workers. The same wage applies "
    "to your current workers and to anyone you hire. Your goal is to keep the firm "
    "profitable over the long run.\n\n"
    "How your labour market works: the more workers you employ, the more you can "
    "produce. When you need more workers you post a vacancy. A job seeker takes your "
    "vacancy only if your wage is at least their reservation wage, the lowest wage "
    "they are willing to accept. Employed workers sometimes move to another firm that "
    "has a vacancy and pays at least as much as you, and workers paid less than their "
    "reservation wage actively look for a better-paid job. Employed workers raise "
    "their reservation wage to match their pay; unemployed workers lower theirs over "
    "time.\n\n"
    "Wages are your main cost: what you pay each worker determines the cost of every "
    "unit you produce.\n\n"
)

WAGE_RESPONSE_INSTRUCTIONS = (
    "Decide your wage for next month. Respond ONLY with JSON in this exact schema:\n"
    '{"action": "hold" | "raise" | "lower", "new_wage": <float>, '
    '"reasoning": "<one_sentence>"}\n'
    'If action is "hold", set new_wage equal to the current wage.'
)

def _wage_state(w_f, open_position, months_full, n_workers=None):
    if open_position:
        vacancy = ("- Last month you posted a vacancy and no job seeker accepted it "
                   "at your current wage.\n")
    else:
        vacancy = ("- You have no unfilled vacancy: either you did not need to hire "
                   "last month, or a job seeker accepted your vacancy.\n")
    state = (
        "Current state:\n"
        f"- Current wage: {w_f:.2f}\n"
        + vacancy +
        f"- Months in a row without an unfilled vacancy: {months_full}\n"
    )
    if n_workers is not None:
        state += f"- Workers employed: {n_workers}\n"
    return state


def build_wage_prompt(w_f, open_position, months_full, n_workers=None, **_):
    """Goal, labour-market facts and the rule's inputs only: no rule, thresholds or advice."""
    return WAGE_GOAL_AND_MARKET + _wage_state(w_f, open_position, months_full, n_workers) \
        + "\n" + WAGE_RESPONSE_INSTRUCTIONS

def build_wage_prompt_info(w_f, open_position, months_full, firm_workers=None, last_wage_bill=None,
                           paid_in_full=None, last_profit=None, last_reserve=None,
                           unemployment=None, **_):
    """The default prompt plus last month's finances and unemployment: more information, still no rule."""
    extra = ""
    if last_wage_bill is not None:
        extra += f"- Wages paid last month (all workers together): {last_wage_bill:.2f}\n"
    if paid_in_full is False:
        extra += ("- Last month you could not afford your full wage bill, so your wage was "
                  "cut to what you could pay.\n")
    if last_profit is not None:
        extra += (f"- Profit last month (money left after wages and your cash reserve, "
                  f"paid out to the owners): {last_profit:.2f}\n")
    if last_reserve is not None:
        extra += f"- Cash reserve held back to pay future wages: {last_reserve:.2f}\n"
    if unemployment is not None:
        extra += f"- Unemployment in the economy: {100 * unemployment:.1f}% of workers have no job\n"
    return (WAGE_GOAL_AND_MARKET + _wage_state(w_f, open_position, months_full, firm_workers)
            + extra + "\n" + WAGE_RESPONSE_INSTRUCTIONS)

def _wage_rule_numbers():
    """The Lengnick wage rule's parameters, so the prompt text always matches the config."""
    return 100 * PARAMS["delta"], PARAMS["gamma"]   # 1.9 (%), 24 (months)


def build_wage_rule_context_prompt(w_f, open_position, months_full, n_workers=None, **_):
    """Goal and facts, plus the wage rule described as what other firms commonly do (optional)."""
    step, gamma = _wage_rule_numbers()
    context = (
        "Context: many firms in this economy use a simple rule of thumb. When a vacancy "
        f"goes unfilled they raise their wage by a random amount of up to {step:.1f}%. "
        f"After {gamma} months in a row without an unfilled vacancy they lower it by up to "
        f"{step:.1f}%. Otherwise they keep it. You may follow this rule, adapt it, or "
        "ignore it if you think a different wage serves your goal better.\n\n"
    )
    return (WAGE_GOAL_AND_MARKET + context
            + _wage_state(w_f, open_position, months_full, n_workers)
            + "\n" + WAGE_RESPONSE_INSTRUCTIONS)


def build_wage_strict_prompt(w_f, open_position, months_full, n_workers=None, **_):
    """Role, explicit guidance on reading the signals, thresholds and step size (like the strict price prompt)."""
    step, gamma = _wage_rule_numbers()
    return (
        "You are the wage manager for a firm in a simple closed economy. Each month you "
        "decide whether to raise, lower, or hold the wage you pay each worker, based on "
        "whether you can fill your vacancies. The same wage applies to your current "
        "workers and to anyone you hire.\n\n"
        "How to read an unfilled vacancy: a job seeker takes your vacancy only if your wage "
        "is at least their reservation wage. If your vacancy went unfilled, your wage is "
        "BELOW what the available job seekers will accept -- that is a signal to RAISE "
        "your wage, not lower it. Lowering the wage makes a vacancy harder to fill, not "
        "easier.\n\n"
        "How to read a long run without vacancies: if you have filled every vacancy for "
        "many months in a row, you are likely paying more than you need to attract "
        "workers. Wages are your main cost, so that is a signal you can LOWER your wage.\n\n"
        "Changing your wage is not free in practice: workers dislike pay cuts and may "
        "look for other jobs, and frequent changes make it harder to plan. Only raise or "
        "lower when the evidence clearly justifies it. If the evidence is mixed, hold "
        "your wage.\n\n"
        f"Size the change to match the evidence: wage moves are usually small, a few "
        f"percent at most (firms here typically move by up to {step:.1f}%). Don't default "
        "to the same fixed step every time.\n\n"
        + _wage_state(w_f, open_position, months_full, n_workers)
        + f"- Thresholds: an unfilled vacancy is a signal to raise. {gamma} or more months "
        "in a row without an unfilled vacancy is a signal to lower. In between, the "
        "vacancy record alone does not justify a change.\n"
        + "\n" + WAGE_RESPONSE_INSTRUCTIONS
    )


WAGE_PROMPT_BUILDERS = {
    "default": build_wage_prompt,          # goal and facts only (the wage version of goal_state)
    "goal_state": build_wage_prompt,       # same prompt under the price name, so variants line up
    "info": build_wage_prompt_info,
    "rule_context": build_wage_rule_context_prompt,
    "strict": build_wage_strict_prompt,
}

PROMPT_BUILDERS = {
    "strict": build_price_prompt,
    "rule_context": build_rule_context_prompt,
    "goal_state": build_goal_state_prompt,
}