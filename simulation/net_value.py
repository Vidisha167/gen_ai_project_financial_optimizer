"""
net_value.py
------------
Normalises all rewards to INR equivalent and computes the final
Net Reward Value (NRV) for each card by subtracting total costs.
Produces a ranked list of cards for the simulation agent.

Formula:
    NRV = (total_raw_reward * point_value_inr) - total_cost_inr

Part of: simulation/
Author: Person 3
"""

from reward_calculator import calculate_all_cards_rewards
from cost_calculator import calculate_all_cards_cost


def normalise_reward_to_inr(reward_result: dict) -> float:
    """
    Convert raw reward units to INR equivalent.

    For cashback cards: point_value_inr = 1.0, so raw reward is already INR.
    For points/miles cards: multiply by point_value_inr (e.g. 0.5 for HDFC Regalia).

    Args:
        reward_result (dict): A single card's output from calculate_card_rewards().

    Returns:
        float: Total reward value in INR.
    """
    raw_reward = reward_result.get("total_raw_reward", 0.0)
    point_value_inr = reward_result.get("point_value_inr", 1.0)
    return round(raw_reward * point_value_inr, 2)


def compute_net_value(reward_result: dict, cost_result: dict) -> dict:
    """
    Compute the Net Reward Value (NRV) for a single card.

    Args:
        reward_result (dict): Output from calculate_card_rewards() for this card.
        cost_result (dict): Output from calculate_total_cost() for this card.

    Returns:
        dict: {
            "card_name": str,
            "reward_type": str,
            "total_raw_reward": float,       # native units
            "point_value_inr": float,
            "total_reward_inr": float,        # normalised to INR
            "annual_fee_with_gst": float,
            "welcome_bonus_value": float,
            "fuel_surcharge_cost": float,
            "total_cost_inr": float,
            "net_reward_value_inr": float     # final NRV = reward - cost
        }
    """
    total_reward_inr = normalise_reward_to_inr(reward_result)
    total_cost_inr = cost_result.get("total_cost_inr", 0.0)
    net_reward_value = round(total_reward_inr - total_cost_inr, 2)

    return {
        "card_name": reward_result.get("card_name", "Unknown Card"),
        "reward_type": reward_result.get("reward_type", "unknown"),
        "total_raw_reward": reward_result.get("total_raw_reward", 0.0),
        "point_value_inr": reward_result.get("point_value_inr", 1.0),
        "total_reward_inr": total_reward_inr,
        "annual_fee_with_gst": cost_result.get("annual_fee_with_gst", 0.0),
        "welcome_bonus_value": cost_result.get("welcome_bonus_value", 0.0),
        "fuel_surcharge_cost": cost_result.get("fuel_surcharge_cost", 0.0),
        "total_cost_inr": total_cost_inr,
        "net_reward_value_inr": net_reward_value
    }


def rank_cards(card_rules: list, ledger: dict, include_welcome_bonus: bool = True) -> list:
    """
    Run the full simulation across all cards and return a ranked list
    sorted by Net Reward Value (highest first).

    Args:
        card_rules (list): Full list of card dicts from card_rules.json.
        ledger (dict): Full spending_ledger.json content.
        include_welcome_bonus (bool): Whether to offset fees with welcome bonus.

    Returns:
        list: Ranked list of NRV dicts, sorted descending by net_reward_value_inr.
              Rank (1 = best) is added to each entry.
    """
    annual_spend = ledger.get("annual_spend", {})

    all_rewards = calculate_all_cards_rewards(card_rules, ledger)
    all_costs = calculate_all_cards_cost(card_rules, annual_spend, include_welcome_bonus)

    # Build a lookup for costs by card name
    cost_lookup = {c["card_name"]: c for c in all_costs}

    nrv_list = []
    for reward_result in all_rewards:
        card_name = reward_result["card_name"]
        cost_result = cost_lookup.get(card_name, {
            "card_name": card_name,
            "annual_fee_with_gst": 0.0,
            "welcome_bonus_value": 0.0,
            "fuel_surcharge_cost": 0.0,
            "total_cost_inr": 0.0
        })
        nrv_list.append(compute_net_value(reward_result, cost_result))

    # Sort by NRV descending
    nrv_list.sort(key=lambda x: x["net_reward_value_inr"], reverse=True)

    # Add rank
    for i, entry in enumerate(nrv_list):
        entry["rank"] = i + 1

    return nrv_list


def get_winner(ranked_cards: list) -> dict:
    """
    Return the top-ranked card (mathematical winner).

    Args:
        ranked_cards (list): Output from rank_cards().

    Returns:
        dict: The NRV dict for the best card.
    """
    if not ranked_cards:
        return {}
    return ranked_cards[0]


# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json

    with open("../data/processed_docs/spending_ledger.json") as f:
        ledger = json.load(f)

    with open("../knowledge_base/card_rules.json") as f:
        cards = json.load(f)

    print("\n=== Net Reward Value Ranking (with Welcome Bonus) ===\n")
    ranked = rank_cards(cards, ledger, include_welcome_bonus=True)

    for card in ranked:
        print(
            f"#{card['rank']}  {card['card_name']:<35} | "
            f"Reward: ₹{card['total_reward_inr']:>8.2f} | "
            f"Cost: ₹{card['total_cost_inr']:>7.2f} | "
            f"NRV: ₹{card['net_reward_value_inr']:>8.2f}"
        )

    winner = get_winner(ranked)
    print(f"\n🏆 Mathematical Winner: {winner['card_name']} "
          f"(NRV = ₹{winner['net_reward_value_inr']:.2f})")