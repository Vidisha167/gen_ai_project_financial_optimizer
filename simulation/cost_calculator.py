"""
cost_calculator.py
------------------
Calculates the total cost of holding a credit card for a given user,
including annual fees (with GST) offset by any welcome bonus.

Part of: simulation/
Author: Person 3
"""

from typing import Optional


def calculate_annual_cost(card: dict, include_welcome_bonus: bool = True) -> dict:
    """
    Calculate the net annual cost of holding a card.

    Args:
        card (dict): A single card entry from card_rules.json.
        include_welcome_bonus (bool): Whether to offset the fee with the welcome bonus.
                                      Default True (first-year perspective).

    Returns:
        dict: Breakdown of costs in INR.
            {
                "card_name": str,
                "annual_fee_with_gst": float,
                "welcome_bonus_value": float,
                "net_annual_cost": float   # annual_fee_with_gst - welcome_bonus (if included)
            }
    """
    card_name = card.get("card_name", "Unknown Card")
    annual_fee_with_gst = float(card.get("annual_fee_with_gst", 0))
    welcome_bonus_value = float(card.get("welcome_bonus_value", 0)) if include_welcome_bonus else 0.0

    net_annual_cost = max(0.0, annual_fee_with_gst - welcome_bonus_value)

    return {
        "card_name": card_name,
        "annual_fee_with_gst": annual_fee_with_gst,
        "welcome_bonus_value": welcome_bonus_value,
        "net_annual_cost": net_annual_cost
    }


def calculate_fuel_surcharge_cost(card: dict, annual_spend: dict) -> float:
    """
    Estimate annual fuel surcharge cost if the card does NOT offer a waiver.
    Standard fuel surcharge in India is 1% of the fuel transaction value.

    Args:
        card (dict): A single card entry from card_rules.json.
        annual_spend (dict): Annual spend per category from spending_ledger.json.

    Returns:
        float: Estimated annual fuel surcharge cost in INR (0.0 if waiver applies).
    """
    if card.get("fuel_surcharge_waiver", False):
        return 0.0

    fuel_spend = float(annual_spend.get("fuel", 0))
    surcharge_rate = 0.01  # 1% standard fuel surcharge in India
    return round(fuel_spend * surcharge_rate, 2)


def calculate_total_cost(card: dict, annual_spend: dict, include_welcome_bonus: bool = True) -> dict:
    """
    Calculate the total cost of holding a card for a year, including:
    - Annual fee (with GST)
    - Fuel surcharge (if no waiver)
    - Offset by welcome bonus (optional)

    Args:
        card (dict): A single card entry from card_rules.json.
        annual_spend (dict): Annual spend per category from spending_ledger.json.
        include_welcome_bonus (bool): Whether to apply welcome bonus offset.

    Returns:
        dict: Full cost breakdown in INR.
            {
                "card_name": str,
                "annual_fee_with_gst": float,
                "welcome_bonus_value": float,
                "fuel_surcharge_cost": float,
                "total_cost_inr": float
            }
    """
    fee_breakdown = calculate_annual_cost(card, include_welcome_bonus)
    fuel_surcharge = calculate_fuel_surcharge_cost(card, annual_spend)

    total_cost = fee_breakdown["net_annual_cost"] + fuel_surcharge

    return {
        "card_name": fee_breakdown["card_name"],
        "annual_fee_with_gst": fee_breakdown["annual_fee_with_gst"],
        "welcome_bonus_value": fee_breakdown["welcome_bonus_value"],
        "fuel_surcharge_cost": fuel_surcharge,
        "total_cost_inr": round(total_cost, 2)
    }


def calculate_all_cards_cost(
    card_rules: list,
    annual_spend: dict,
    include_welcome_bonus: bool = True
) -> list:
    """
    Run cost calculation across all cards in card_rules.json.

    Args:
        card_rules (list): Full list of card dicts from card_rules.json.
        annual_spend (dict): Annual spend per category from spending_ledger.json.
        include_welcome_bonus (bool): Whether to apply welcome bonus offset.

    Returns:
        list: List of cost breakdown dicts, one per card.
    """
    return [
        calculate_total_cost(card, annual_spend, include_welcome_bonus)
        for card in card_rules
    ]


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json

    with open("../data/processed_docs/spending_ledger.json") as f:
        ledger = json.load(f)

    with open("../knowledge_base/card_rules.json") as f:
        cards = json.load(f)

    annual_spend = ledger["annual_spend"]
    results = calculate_all_cards_cost(cards, annual_spend, include_welcome_bonus=True)

    print("\n=== Cost Summary (with Welcome Bonus) ===\n")
    for r in results:
        print(
            f"{r['card_name']:<35} | "
            f"Fee (GST): ₹{r['annual_fee_with_gst']:>7.2f} | "
            f"Welcome Bonus: ₹{r['welcome_bonus_value']:>6.2f} | "
            f"Fuel Surcharge: ₹{r['fuel_surcharge_cost']:>5.2f} | "
            f"Net Cost: ₹{r['total_cost_inr']:>7.2f}"
        )