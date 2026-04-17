"""
reward_calculator.py
--------------------
Calculates the raw rewards earned per spending category for a given card,
respecting monthly caps and exclusions. All rewards are returned in their
native unit (cashback INR or points) — normalisation to INR happens in net_value.py.

Part of: simulation/
Author: Person 3
"""

SPEND_CATEGORIES = [
    "groceries", "dining", "fuel", "online_shopping",
    "travel", "utilities", "entertainment", "other"
]


def _is_excluded(category: str, exclusions: list) -> bool:
    """
    Check if a spending category broadly matches any exclusion string.
    Simple substring match — e.g. 'rent payments' won't block 'groceries'.

    Args:
        category (str): Spending category name.
        exclusions (list): List of exclusion strings from card_rules.json.

    Returns:
        bool: True if category should be excluded from rewards.
    """
    category_lower = category.lower()
    for exclusion in exclusions:
        if category_lower in exclusion.lower() or exclusion.lower() in category_lower:
            return True
    return False


def calculate_category_reward(
    category: str,
    monthly_spend: float,
    annual_spend: float,
    reward_rate: float,
    monthly_cap: float | None,
    exclusions: list
) -> dict:
    """
    Calculate reward earned for a single spending category over 12 months.
    Monthly caps are applied per month before annualising.

    Args:
        category (str): Spending category (e.g. 'groceries').
        monthly_spend (float): Average monthly spend in this category (INR).
        annual_spend (float): Total annual spend in this category (INR).
        reward_rate (float): Reward rate as a decimal (e.g. 0.05 = 5%).
        monthly_cap (float | None): Max reward units earnable per month. None = no cap.
        exclusions (list): List of exclusion strings from card_rules.json.

    Returns:
        dict: {
            "category": str,
            "annual_spend_inr": float,
            "reward_rate": float,
            "monthly_cap_applied": bool,
            "raw_reward_earned": float,   # in native units (cashback INR or points)
            "excluded": bool
        }
    """
    # Check if this category is excluded
    if _is_excluded(category, exclusions):
        return {
            "category": category,
            "annual_spend_inr": annual_spend,
            "reward_rate": reward_rate,
            "monthly_cap_applied": False,
            "raw_reward_earned": 0.0,
            "excluded": True
        }

    # Calculate monthly reward then apply cap if present
    monthly_reward = monthly_spend * reward_rate
    cap_applied = False

    if monthly_cap is not None and monthly_reward > monthly_cap:
        monthly_reward = float(monthly_cap)
        cap_applied = True

    annual_reward = round(monthly_reward * 12, 2)

    return {
        "category": category,
        "annual_spend_inr": annual_spend,
        "reward_rate": reward_rate,
        "monthly_cap_applied": cap_applied,
        "raw_reward_earned": annual_reward,
        "excluded": False
    }


def calculate_card_rewards(card: dict, ledger: dict) -> dict:
    """
    Calculate raw rewards earned across all spending categories for a single card.
    Also applies the overall monthly cap (card["monthly_caps"]["overall"]) if present.

    Args:
        card (dict): A single card entry from card_rules.json.
        ledger (dict): Full spending_ledger.json content.

    Returns:
        dict: {
            "card_name": str,
            "reward_type": str,
            "point_value_inr": float,
            "category_breakdown": list[dict],  # one entry per category
            "total_raw_reward": float           # sum in native units
        }
    """
    monthly_spend = ledger.get("monthly_spend", {})
    annual_spend = ledger.get("annual_spend", {})
    reward_rates = card.get("reward_rates", {})
    monthly_caps = card.get("monthly_caps", {})
    exclusions = card.get("exclusions", [])
    overall_monthly_cap = monthly_caps.get("overall", None)

    category_breakdown = []
    total_raw_reward = 0.0

    for category in SPEND_CATEGORIES:
        m_spend = float(monthly_spend.get(category, 0))
        a_spend = float(annual_spend.get(category, 0))
        rate = reward_rates.get(category, 0) or 0
        rate = float(rate)
        cat_monthly_cap = monthly_caps.get(category, None)

        result = calculate_category_reward(
            category=category,
            monthly_spend=m_spend,
            annual_spend=a_spend,
            reward_rate=rate,
            monthly_cap=cat_monthly_cap,
            exclusions=exclusions
        )
        category_breakdown.append(result)
        total_raw_reward += result["raw_reward_earned"]

    # Apply overall monthly cap if set:
    # Recalculate total as min(sum_of_monthly_rewards, overall_cap) * 12
    if overall_monthly_cap is not None:
        monthly_raw_total = total_raw_reward / 12
        if monthly_raw_total > overall_monthly_cap:
            total_raw_reward = round(float(overall_monthly_cap) * 12, 2)

    return {
        "card_name": card.get("card_name", "Unknown Card"),
        "reward_type": card.get("reward_type", "points"),
        "point_value_inr": float(card.get("point_value_inr", 1.0)),
        "category_breakdown": category_breakdown,
        "total_raw_reward": round(total_raw_reward, 2)
    }


def calculate_all_cards_rewards(card_rules: list, ledger: dict) -> list:
    """
    Run reward calculation across all cards in card_rules.json.

    Args:
        card_rules (list): Full list of card dicts from card_rules.json.
        ledger (dict): Full spending_ledger.json content.

    Returns:
        list: List of reward result dicts, one per card.
    """
    return [calculate_card_rewards(card, ledger) for card in card_rules]


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json

    with open("../data/processed_docs/spending_ledger.json") as f:
        ledger = json.load(f)

    with open("../knowledge_base/card_rules.json") as f:
        cards = json.load(f)

    results = calculate_all_cards_rewards(cards, ledger)

    print("\n=== Raw Reward Summary ===\n")
    for r in results:
        print(f"{r['card_name']:<35} | Type: {r['reward_type']:<9} | "
              f"Total Raw Reward: {r['total_raw_reward']:>8.2f} units")
        for cat in r["category_breakdown"]:
            status = "EXCLUDED" if cat["excluded"] else (
                "CAPPED" if cat["monthly_cap_applied"] else "OK"
            )
            print(f"   {cat['category']:<18} ₹{cat['annual_spend_inr']:>7.0f} spend  "
                  f"→ {cat['raw_reward_earned']:>7.2f} units  [{status}]")
        print()