"""
simulation_agent.py
-------------------
Runs the deterministic credit card simulation. Pure math — no LLM calls.

Workflow:
    1. Load spending_ledger.json and card_rules.json
    2. Run deterministic math simulation (reward_calculator → cost_calculator → net_value)
    3. Return the best card result and full ranking for the generation_agent to use

Output is passed directly to generation_agent.py for the explainable LLM answer.

Part of: agents/
Author: Person 3
"""

import json
from pathlib import Path
import sys

# Add simulation/ to path so imports work when running from agents/
sys.path.append(str(Path(__file__).resolve().parent.parent / "simulation"))

from net_value import rank_cards, get_winner

# ── Path configuration ────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
LEDGER_PATH = BASE_DIR / "data" / "processed_docs" / "spending_ledger.json"
CARD_RULES_PATH = BASE_DIR / "knowledge_base" / "card_rules.json"


# ── Data loader ───────────────────────────────────────────────────────────────

def load_json(path: Path) -> dict | list:
    """Load and return parsed JSON from a file path."""
    with open(path, "r") as f:
        return json.load(f)


# ── Main simulation ───────────────────────────────────────────────────────────

def run_simulation(
    ledger_path: Path = LEDGER_PATH,
    card_rules_path: Path = CARD_RULES_PATH,
    include_welcome_bonus: bool = True
) -> dict:
    """
    Run the deterministic math simulation across all cards.

    Args:
        ledger_path (Path): Path to spending_ledger.json.
        card_rules_path (Path): Path to card_rules.json.
        include_welcome_bonus (bool): Whether to offset annual fees with welcome bonus.

    Returns:
        dict: {
            "user_id": str,
            "profile_type": str,
            "monthly_spend": dict,         # from ledger, passed to generation agent
            "annual_spend": dict,          # from ledger, passed to generation agent
            "winner": dict,                # full NRV dict of the best card
            "ranked_cards": list           # all cards ranked by NRV descending
        }
    """
    # 1. Load data
    ledger = load_json(ledger_path)
    card_rules = load_json(card_rules_path)

    user_id = ledger.get("user_id", "unknown")
    profile_type = ledger.get("profile_type", "unknown")

    print(f"\n[SimulationAgent] Running for user: {user_id} ({profile_type})")
    print(f"[SimulationAgent] Simulating {len(card_rules)} cards...")

    # 2. Run deterministic math simulation
    ranked_cards = rank_cards(card_rules, ledger, include_welcome_bonus)
    winner = get_winner(ranked_cards)

    print(f"[SimulationAgent] Done. Winner: {winner['card_name']} "
          f"(NRV = ₹{winner['net_reward_value_inr']:,.2f})")

    return {
        "user_id": user_id,
        "profile_type": profile_type,
        "monthly_spend": ledger.get("monthly_spend", {}),
        "annual_spend": ledger.get("annual_spend", {}),
        "winner": winner,
        "ranked_cards": ranked_cards
    }


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    result = run_simulation()

    print("\n" + "=" * 60)
    print("SIMULATION RESULTS")
    print("=" * 60)
    print(f"User         : {result['user_id']} ({result['profile_type']})")
    print(f"\n🏆 Winner      : {result['winner']['card_name']}")
    print(f"   Reward (INR): ₹{result['winner']['total_reward_inr']:,.2f}")
    print(f"   Cost (INR)  : ₹{result['winner']['total_cost_inr']:,.2f}")
    print(f"   NRV         : ₹{result['winner']['net_reward_value_inr']:,.2f}")

    print("\n📊 Full Ranking:")
    for card in result["ranked_cards"]:
        print(f"  #{card['rank']}  {card['card_name']:<35}  NRV: ₹{card['net_reward_value_inr']:>8,.2f}")