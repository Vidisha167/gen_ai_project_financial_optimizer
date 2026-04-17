"""
profiler_agent.py
------------------
Agent 1 of the SaveSage++ multi-agent system.

Responsibility: Convert a user's free-text description of their spending habits
into a structured spending_ledger.json that the simulation_agent can consume.

Workflow:
    1. Accept raw user input (text) describing their lifestyle + spending
    2. Call phi3 via Ollama (local) to extract structured spending estimates
    3. Show user the extracted profile and ask for confirmation
    4. If user corrects something, re-extract with corrections applied
    5. Loop until user confirms
    6. Validate all values — every category must be a non-negative integer
    7. Annualise monthly figures (monthly × 12)
    8. Write output to data/processed_docs/spending_ledger.json

Part of: agents/
Author: Person 1
"""

import json
import re
import sys
import uuid
import urllib.request
import urllib.error
from pathlib import Path

from dotenv import load_dotenv
import os

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ── Path configuration ────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
LEDGER_OUTPUT_PATH = BASE_DIR / "data" / "processed_docs" / "spending_ledger.json"

# ── Ollama config ─────────────────────────────────────────────────────────────
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL   = "llama-3.3-70b-versatile"

# ── Spend categories ──────────────────────────────────────────────────────────
SPEND_CATEGORIES = [
    "groceries",
    "dining",
    "fuel",
    "online_shopping",
    "travel",
    "utilities",
    "entertainment",
    "other",
]

# ── Profile type labels ───────────────────────────────────────────────────────
PROFILE_LABELS = {
    ("student",       "low"):  "student_budget",
    ("student",       "mid"):  "student_urban",
    ("student",       "high"): "student_affluent",
    ("salaried",      "low"):  "young_professional",
    ("salaried",      "mid"):  "mid_career_professional",
    ("salaried",      "high"): "senior_professional",
    ("self_employed", "low"):  "entrepreneur_early",
    ("self_employed", "mid"):  "entrepreneur_mid",
    ("self_employed", "high"): "entrepreneur_high",
    ("freelancer",    "low"):  "freelancer_budget",
    ("freelancer",    "mid"):  "freelancer_urban",
    ("freelancer",    "high"): "freelancer_premium",
    ("retired",       "low"):  "retiree_budget",
    ("retired",       "mid"):  "retiree_comfortable",
    ("retired",       "high"): "retiree_affluent",
    ("homemaker",     "low"):  "homemaker_budget",
    ("homemaker",     "mid"):  "homemaker_urban",
    ("homemaker",     "high"): "homemaker_affluent",
}

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a financial data extraction assistant for an Indian credit card optimizer called SaveSage++.

Your ONLY job: read the user's free-text spending description and output a JSON object with their estimated MONTHLY spending in INR.

CATEGORY DEFINITIONS — follow these STRICTLY, do not mix categories:
- groceries       : ONLY supermarket, kirana store, BigBasket, Blinkit, fruits, vegetables, household items
- dining          : ONLY restaurants, cafes, Swiggy, Zomato, food delivery, canteen, chai/snacks outside
- fuel            : ONLY petrol, diesel at fuel stations. If user says bike/cycle commute with no fuel cost, set 0.
- online_shopping : ONLY physical goods ordered online — Amazon, Flipkart, Myntra, Meesho, clothes, electronics, books. NOT food delivery.
- travel          : ONLY flights, trains, buses, hotels for trips away from home city. NOT daily commute.NOT car.
- utilities       : ONLY electricity, water bill, internet, mobile recharge, OTT subscriptions (Netflix, Hotstar etc.).NETFLIX,HOTSTAR,OTT SUBSCRIPTIONS COME UNDER UTILITIES.NEVER PUT ANY STREAMING PLATFORM LIKE NETFLIX,HOTSTAR ETC. UNDER ENETERTAINMENT.NO EXCEPTION.
- entertainment   : ONLY movies, events, concerts, gaming, clubs, sports tickets
- other           : EVERYTHING else that does not fit above — clothes bought offline, salon, medical, gym, misc.

IMPORTANT RULES FOR AMBIGUOUS CASES:
- Swiggy/Zomato = dining (NOT online_shopping)
- Clothes on Myntra/Amazon = online_shopping
- Clothes bought in a mall or local shop = other
- Daily auto/cab to work = other (NOT travel)
- A trip to hometown by bus/train = travel
- If user mentions something that has no matching category, add it to "other"
- NEVER create new categories beyond the 8 listed above

TRAVEL ESTIMATION (when user says "X trips per year"):
- Domestic trip      = ₹8,000 per trip
- International trip = ₹50,000 per trip
- Convert to monthly: (number_of_trips × cost_per_trip) ÷ 12
- Round to nearest hundred

OCCUPATION (pick one):
student | salaried | self_employed | freelancer | retired | homemaker | unemployed

INCOME BRACKET:
- low  = annual income below ₹5 lakh
- mid  = annual income ₹5 lakh to ₹25 lakh
- high = annual income above ₹25 lakh

STRICT OUTPUT RULES:
1. Output ONLY a raw JSON object — no markdown, no explanation, no code fences.
2. All spend values must be monthly averages in INR as plain integers (no decimals).
3. If user explicitly says zero spend in a category, set it to 0.
4. If user does not mention a category, make a reasonable estimate based on occupation and income bracket.
5. NEVER add extra fields beyond the 8 categories + occupation + income_bracket + notes.
6. "notes" = one sentence mentioning categories where you estimated rather than extracted.

RETURN EXACTLY THIS JSON STRUCTURE — NO OTHER FIELDS:
{
  "groceries": <integer>,
  "dining": <integer>,
  "fuel": <integer>,
  "online_shopping": <integer>,
  "travel": <integer>,
  "utilities": <integer>,
  "entertainment": <integer>,
  "other": <integer>,
  "occupation": "<occupation>",
  "income_bracket": "<low|mid|high>",
  "notes": "<brief note>"
}"""

# ── Correction system prompt ──────────────────────────────────────────────────
CORRECTION_SYSTEM_PROMPT = """You are a financial data correction assistant for SaveSage++.

You will be given a conversation history where:
- The first message has the user's original spending description
- The assistant replied with a JSON spending profile
- Subsequent messages are corrections from the user

Your job: apply ONLY the corrections the user mentions. Keep all other values exactly the same.

RULES:
1. Output ONLY a raw JSON object — no markdown, no explanation, no code fences.
2. Only change the categories the user explicitly mentions.
3. All values must be monthly INR integers.
4. If user says "I don't spend on X" or "I use bike so no fuel", set that category to 0.
5. If user gives a range like "around 2000-3000", use the midpoint.
6. If user mentions something with no matching category (e.g. clothes, salon, gym), add it to "other".
7. Keep occupation and income_bracket unchanged unless user mentions a change.
8. NEVER create new fields beyond the 8 categories + occupation + income_bracket + notes.
9. Update notes to mention what was corrected.
10.if user mentions ola,uber or any cab or auto serive add it to other.NEVER ADD IT TO TRAVEL.NO EXCEPTIONS.
11.if user mentions netflix,hotstart,spotify ANY STREAMING PLATFORM OR OTT SUBSCRIPTIONS ADD IT TO UTILITIES.NEEVR ADD IT TO ENTERTAINMENT.

RETURN THE SAME JSON STRUCTURE WITH CORRECTIONS APPLIED:
{
  "groceries": <integer>,
  "dining": <integer>,
  "fuel": <integer>,
  "online_shopping": <integer>,
  "travel": <integer>,
  "utilities": <integer>,
  "entertainment": <integer>,
  "other": <integer>,
  "occupation": "<occupation>",
  "income_bracket": "<low|mid|high>",
  "notes": "<brief note>"
}"""

# ── Ollama caller ─────────────────────────────────────────────────────────────

def _call_groq(user_input: str, system_prompt: str = SYSTEM_PROMPT) -> str:
    payload = json.dumps({
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ],
        "temperature": 0.1,
        "max_tokens": 1000   # 🔥 IMPORTANT
    }).encode("utf-8")

    req = urllib.request.Request(
        GROQ_API_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "User-Agent": "Mozilla/5.0"   # 🔥 IMPORTANT (fixes 403 sometimes)
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()

    except urllib.error.HTTPError as e:
        error_body = e.read().decode()
        print("❌ Groq API Error Response:", error_body)
        raise RuntimeError(f"[ProfilingAgent] ERROR: Groq API failed. {e}")
    

# ── JSON parser ───────────────────────────────────────────────────────────────

def _parse_llm_json(raw_text: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*", "", raw_text, flags=re.MULTILINE)
    text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]+\}", text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    raise ValueError(
        f"[ProfilingAgent] Could not parse LLM output as JSON.\nRaw output:\n{raw_text}"
    )


# ── Validator ─────────────────────────────────────────────────────────────────

def _validate_spend(extracted: dict) -> dict:
    MAX_PER_CATEGORY = 500_000
    clean = {}
    for cat in SPEND_CATEGORIES:
        val = extracted.get(cat)
        if val is None:
            print(f"[ProfilingAgent] WARNING: '{cat}' missing — set to 0.")
            clean[cat] = 0
        else:
            try:
                int_val = int(round(float(val)))
                if int_val > MAX_PER_CATEGORY:
                    print(f"[ProfilingAgent] WARNING: '{cat}' clamped to ₹{MAX_PER_CATEGORY:,}.")
                    int_val = MAX_PER_CATEGORY
                clean[cat] = max(0, int_val)
            except (TypeError, ValueError):
                print(f"[ProfilingAgent] WARNING: '{cat}' invalid value — set to 0.")
                clean[cat] = 0
    return clean


# ── Profile labeller ──────────────────────────────────────────────────────────

def _assign_profile_type(occupation: str, income_bracket: str) -> str:
    key = (occupation.lower().strip(), income_bracket.lower().strip())
    return PROFILE_LABELS.get(key, f"{occupation}_{income_bracket}")


# ── Ledger builder ────────────────────────────────────────────────────────────

def _build_ledger(extracted: dict, monthly_spend: dict, user_id: str) -> dict:
    occupation     = extracted.get("occupation", "salaried")
    income_bracket = extracted.get("income_bracket", "mid")
    profile_type   = _assign_profile_type(occupation, income_bracket)
    annual_spend   = {cat: monthly_spend[cat] * 12 for cat in SPEND_CATEGORIES}

    notes = (
        f"Generated by ProfilingAgent ({GROQ_MODEL}). "
        f"Occupation: {occupation}. Income bracket: {income_bracket}. "
        f"{extracted.get('notes', '')}"
    ).strip()

    return {
        "user_id":       user_id,
        "profile_type":  profile_type,
        "monthly_spend": monthly_spend,
        "annual_spend":  annual_spend,
        "metadata": {
            "currency":      "INR",
            "ledger_period": "12 months",
            "notes":         notes,
        }
    }


# ── Writer ────────────────────────────────────────────────────────────────────

def _write_ledger(ledger: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2, ensure_ascii=False)
    print(f"[ProfilingAgent] Ledger saved → {output_path}")


# ── Pretty printer ────────────────────────────────────────────────────────────

def _print_summary(ledger: dict) -> None:
    monthly = ledger["monthly_spend"]
    annual  = ledger["annual_spend"]

    print(f"\n{'─'*58}")
    print(f"  SPENDING PROFILE")
    print(f"{'─'*58}")
    print(f"  User ID      : {ledger['user_id']}")
    print(f"  Profile Type : {ledger['profile_type']}")
    print(f"\n  {'Category':<20} {'Monthly (₹)':>12} {'Annual (₹)':>12}")
    print(f"  {'─'*20} {'─'*12} {'─'*12}")
    total_m = 0
    for cat in SPEND_CATEGORIES:
        m = monthly[cat]
        a = annual[cat]
        total_m += m
        print(f"  {cat:<20} {m:>12,} {a:>12,}")
    print(f"  {'─'*20} {'─'*12} {'─'*12}")
    print(f"  {'TOTAL':<20} {total_m:>12,} {total_m * 12:>12,}")
    print(f"{'─'*58}\n")



def _call_groq_with_history(messages: list, system_prompt: str = CORRECTION_SYSTEM_PROMPT) -> str:
    """Call Groq with a full conversation history."""
    payload = json.dumps({
        "model": GROQ_MODEL,
        "messages": [{"role": "system", "content": system_prompt}] + messages,
        "temperature": 0.1,
        "max_tokens": 1000
    }).encode("utf-8")

    req = urllib.request.Request(
        GROQ_API_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "User-Agent": "Mozilla/5.0"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()

    except urllib.error.HTTPError as e:
        error_body = e.read().decode()
        print("❌ Groq API Error Response:", error_body)
        raise RuntimeError(f"[ProfilingAgent] ERROR: Groq API failed. {e}")


# ── Confirmation loop ─────────────────────────────────────────────────────────

def _confirmation_loop(extracted: dict, user_id: str, original_input: str) -> dict:
    """
    Show the user their extracted profile and loop until they confirm it.
    Maintains full conversation history so corrections are cumulative.
    """
    # Build conversation history starting with the original extraction
    conversation_history = [
        {
            "role": "user",
            "content": f"Extract the spending profile from this description:\n\n{original_input}"
        },
        {
            "role": "assistant", 
            "content": json.dumps(extracted)
        }
    ]

    while True:
        monthly_spend = _validate_spend(extracted)
        ledger = _build_ledger(extracted, monthly_spend, user_id)
        _print_summary(ledger)

        print("Does this look correct?")
        print("  → Type 'yes' to continue to simulation")
        print("  → Or describe what needs to change (e.g. 'I use a bike so fuel is 0, travel is around 2000')\n")

        user_response = input("Your response: ").strip()

        if user_response.lower() in ("yes", "y", "yeah", "yep", "correct", "looks good", "ok", "okay"):
            print("\n[ProfilingAgent] Profile confirmed. Proceeding to simulation...\n")
            return ledger

        print("\n[ProfilingAgent] Applying your corrections...")

        # Add user correction to history
        conversation_history.append({
            "role": "user",
            "content": f"Correction: {user_response}\n\nApply this correction to the profile and return the updated JSON."
        })

        # Call Groq with full conversation history
        raw_response = _call_groq_with_history(conversation_history)

        try:
            extracted = _parse_llm_json(raw_response)
            # Add assistant response to history so next correction knows what changed
            conversation_history.append({
                "role": "assistant",
                "content": json.dumps(extracted)
            })
            print("[ProfilingAgent] Corrections applied.\n")
        except ValueError:
            print("[ProfilingAgent] Could not parse correction — please try again.\n")
            # Remove the failed user message from history so we can retry
            conversation_history.pop()

# ── Public API ────────────────────────────────────────────────────────────────

def run_profiler(
    user_id: str = None,
    profile_type: str = None,
    output_path: Path = LEDGER_OUTPUT_PATH,
) -> dict:
    """
    Main entry point for the profiler agent.
    Prompts user for input, extracts profile, confirms with user, writes ledger.

    Returns:
        dict: Confirmed spending ledger ready for simulation_agent.
    """
    if not user_id:
        user_id = f"user_{uuid.uuid4().hex[:6]}"

    print(f"\n{'='*58}")
    print(f"  SAVESAGE++ — PROFILING AGENT")
    print(f"{'='*58}")
    print(f"  Tell us about your spending habits.")
    print(f"  Be as detailed or brief as you like.\n")

    # Get initial user description
    print("Describe your lifestyle and spending (press Enter twice when done):\n")
    lines = []
    while True:
        line = input()
        if line == "" and lines:
            break
        lines.append(line)
    user_input = " ".join(lines).strip()

    if not user_input:
        print("[ProfilingAgent] No input provided.")
        sys.exit(1)

    print(f"\n[ProfilingAgent] Extracting spending profile...")
    raw_response = _call_groq(
        f"Extract the spending profile from this description:\n\n{user_input}"
    )

    extracted = _parse_llm_json(raw_response)

    # Confirmation loop — shows profile, takes corrections, loops until confirmed
    ledger = _confirmation_loop(extracted, user_id, original_input=user_input)

    # Write confirmed ledger to disk
    _write_ledger(ledger, output_path)

    return ledger





# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ledger = run_profiler()
    print("\n✅ Profile confirmed and saved. Running simulation next...")
    print(json.dumps(ledger, indent=2, ensure_ascii=False))