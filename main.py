"""
main.py
-------
Entry point for the SaveSage++ multi-agent system.

Pipeline:
    1. ProfilingAgent  — extracts structured spending ledger from user input
    2. SimulationAgent — runs deterministic math simulation across all cards
    3. GenerationAgent — generates LLM recommendation + follow-up Q&A loop

Run from the project root:
    python main.py
"""

import sys
from pathlib import Path

# ── Add agents/ to path so imports work ──────────────────────────────────────
AGENTS_DIR = Path(__file__).resolve().parent / "agents"
sys.path.insert(0, str(AGENTS_DIR))

from profiler_agent    import run_profiler
from simulation_agent  import run_simulation
from generation_agent  import run_generation


def main():
    print("\n" + "=" * 60)
    print("  SAVESAGE++ — CREDIT CARD OPTIMIZER")
    print("=" * 60)

    # ── Step 1: Profile the user ──────────────────────────────────────────────
    print("\n[Main] Starting Profiling Agent...")
    ledger = run_profiler()

    # ── Step 2: Run simulation ────────────────────────────────────────────────
    print("\n[Main] Starting Simulation Agent...")
    simulation_result = run_simulation()

    # ── Step 3: Generate recommendation + Q&A ────────────────────────────────
    print("\n[Main] Starting Generation Agent...")
    generation_result = run_generation(simulation_result)

    # ── Done ──────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  SESSION COMPLETE")
    print("=" * 60)
    print(f"  User    : {generation_result['user_id']} ({generation_result['profile_type']})")
    print(f"  Winner  : {generation_result['winner_card']}")
    print("=" * 60)


if __name__ == "__main__":
    main()