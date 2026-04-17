"""
generation_agent.py
"""

import json
import time
import re
from pathlib import Path
import sys
import urllib.request
import urllib.error
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

from dotenv import load_dotenv
import os

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

sys.path.append(str(Path(__file__).resolve().parent.parent / "rag"))

# ── Path configuration ────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent.parent
CHROMA_DB_PATH  = BASE_DIR / "rag" / "vector_store"
CARD_RULES_PATH = BASE_DIR / "knowledge_base" / "card_rules.json"

# ── Groq API ──────────────────────────────────────────────────────────────────
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL   = "llama-3.1-8b-instant"

# ── RAG config ────────────────────────────────────────────────────────────────
RAG_TOP_K         = 4
CHROMA_COLLECTION = "credit_cards"

# ── Maps simulation card names (as returned by simulation_agent) to the
#    shorter display names used as IDs in ChromaDB ────────────────────────────
SIMULATION_TO_CHROMA_NAME = {
    "Airtel Axis Bank Credit Card":                  "Axis Airtel",
    "Swiggy HDFC Bank Credit Card":                  "Swiggy HDFC",
    "Axis Bank ACE Credit Card":                     "Axis ACE",
    "ICICI Bank HPCL Super Saver Credit Card":       "ICICI HPCL Super Saver",
    "American Express Platinum Travel Credit Card":  "Amex Platinum Travel",
    "Axis Bank SELECT Credit Card":                  "Axis Select",
    "HSBC Premier Metal Credit Card":                "HSBC Premier",
    "Amazon Pay ICICI Bank Credit Card":             "ICICI Amazon Pay",
    "IDFC FIRST Millennia Credit Card":              "IDFC First Millennia",
    "AU Altura Credit Card":                         "AU Altura",
    "HDFC Bank Millennia Credit Card":               "HDFC Millennia",
    "Flipkart Axis Bank Credit Card":                "Axis Flipkart",
    "Tata Neu Infinity HDFC Bank Credit Card":       "Tata Neu Infinity HDFC",
    "HDFC Bank Regalia Gold Credit Card":            "HDFC Regalia Gold",
    "ICICI Bank Emeralde Private Metal Credit Card": "ICICI Emeralde Private",
    "Axis Bank Magnus Credit Card":                  "Axis Magnus",
    "HDFC Bank INFINIA Metal Credit Card":           "HDFC Infinia",
    "Axis Bank Atlas Credit Card":                   "Axis Atlas",
    "American Express Platinum Charge Card":         "Amex Platinum",
    "Axis Bank Reserve Credit Card":                 "Axis Reserve",
}

# ── Lowercase aliases for each ChromaDB card name, used for fuzzy card
#    detection in user questions ───────────────────────────────────────────────
_ALL_CARD_ALIASES = {
    "Axis Airtel":            ["airtel axis", "airtel"],
    "Swiggy HDFC":            ["swiggy hdfc", "swiggy"],
    "Axis ACE":               ["axis ace", "ace card"],
    "ICICI HPCL Super Saver": ["hpcl super saver", "hpcl", "super saver"],
    "Amex Platinum Travel":   ["amex platinum travel", "platinum travel"],
    "Axis Select":            ["axis select", "select card"],
    "HSBC Premier":           ["hsbc premier", "hsbc"],
    "ICICI Amazon Pay":       ["amazon pay icici", "amazon pay"],
    "IDFC First Millennia":   ["idfc millennia", "idfc first millennia", "idfc"],
    "AU Altura":              ["au altura", "altura"],
    "HDFC Millennia":         ["hdfc millennia"],
    "Axis Flipkart":          ["flipkart axis", "flipkart"],
    "Tata Neu Infinity HDFC": ["tata neu infinity", "tata neu"],
    "HDFC Regalia Gold":      ["regalia gold", "hdfc regalia"],
    "ICICI Emeralde Private": ["emeralde private", "emeralde"],
    "Axis Magnus":            ["axis magnus", "magnus"],
    "HDFC Infinia":           ["hdfc infinia", "infinia"],
    "Axis Atlas":             ["axis atlas", "atlas card"],
    "Amex Platinum":          ["amex platinum charge", "amex platinum"],
    "Axis Reserve":           ["axis reserve", "reserve card"],
}

# Sort by longest alias first so longer, more specific aliases match before shorter ones
SORTED_ALIASES = sorted(
    _ALL_CARD_ALIASES.items(),
    key=lambda x: max(len(a) for a in x[1]),
    reverse=True
)

# ── Phrases that indicate a comparative/cross-card question ──────────────────
COMPARATIVE_TRIGGERS = {
    "which card", "which cards", "best card", "top card",
    "highest", "lowest", "most", "least", "fewest",
    "cheapest", "expensive", "compare", "comparison",
    "across cards", "all cards", "across all", "every card",
    "better", "worse", "rank", "ranking", "list all",
}

# =============================================================================
# ── JSON routing ──────────────────────────────────────────────────────────────
#
# Questions are answered directly from card_rules.json only when they
# match one of the canonical phrasings below with a fuzzy score >= threshold.
# Any question containing a "_CHROMA_OVERRIDE_WORDS" term is always sent to
# ChromaDB instead, even if it scores above the threshold.
# =============================================================================

# Canonical phrasings for each JSON-answerable topic.
# fuzz.token_set_ratio is used so word order differences are tolerated.
_JSON_CANONICAL = [
    ("reward_rates", [
        "what are the reward rates",
        "what is the cashback rate",
        "how much cashback do I earn",
        "what percentage do I earn",
        "what are the points earning rates",
        "how many points do I earn",
        "what are the miles earning rates",
        "what rewards do I earn",
        "what is the reward rate",
    ]),
    ("exclusions", [
        "what are the exclusions",
        "what categories are excluded",
        "what is not eligible for rewards",
        "which transactions are excluded",
        "what spending is not counted",
        "what categories do not earn rewards",
    ]),
    ("fee", [
        "what is the annual fee",
        "what is the joining fee",
        "what is the yearly fee",
        "how much does the card cost",
        "what is the membership fee",
        "what is the renewal fee",
        "what is the fee with GST",
        "which card has the highest annual fee",
        "which card has the lowest annual fee",
        "which cards have no annual fee",
        "which card is the most expensive",
        "which card is the cheapest",
        "list all annual fees",
        "compare annual fees",
    ]),
    ("fuel_surcharge_waiver", [
        "does it have a fuel surcharge waiver",
        "is there a petrol surcharge waiver",
        "fuel surcharge waiver",
        "which cards have fuel surcharge waiver",
        "do I get fuel cashback",
    ]),
    ("forex_markup", [
        "what is the forex markup",
        "what is the foreign transaction fee",
        "what is the foreign currency markup",
        "what is the overseas fee",
        "which card has the lowest forex markup",
        "which card has the highest forex markup",
        "compare forex markup across cards",
    ]),
    ("reward_type", [
        "what type of rewards does it earn",
        "does it earn cashback or points",
        "what kind of rewards does it give",
        "is it a cashback card or points card",
        "what reward currency does it use",
        "does it earn miles or points",
    ]),
]

# If any of these words are present, skip JSON and always use ChromaDB.
# They indicate nuanced questions (caps, expiry, redemption, etc.) that
# require full document context rather than structured card_rules fields.
_CHROMA_OVERRIDE_WORDS = [
    "expire", "expiry", "redeem", "redemption", "cap", "caps",
    "lounge", "milestone", "emi", "how to", "what happens",
    "insurance", "rent", "upi", "wallet", "limit", "after",
    "exceed", "visit", "access", "complimentary", "apply",
    "eligible", "eligibility", "when", "activate", "welcome",
    "benefit", "offer", "airport", "concierge", "insurance",
]

_JSON_SIMILARITY_THRESHOLD = 0.72


def detect_json_topic(question: str) -> str | None:
    """
    Routes the question to JSON if it closely matches a canonical JSON phrasing
    and contains no ChromaDB override words. Returns the matched topic string
    (e.g. 'fee', 'reward_rates') or None to fall through to ChromaDB.
    """
    q = question.lower().strip()

    if any(w in q for w in _CHROMA_OVERRIDE_WORDS):
        print(f"[GenerationAgent] ChromaDB override word found → ChromaDB for: '{question}'")
        return None

    best_score = 0.0
    best_topic = None

    for topic, phrasings in _JSON_CANONICAL:
        for phrase in phrasings:
            score = fuzz.token_set_ratio(q, phrase) / 100.0
            if score > best_score:
                best_score = score
                best_topic = topic

    if best_score >= _JSON_SIMILARITY_THRESHOLD:
        print(f"[GenerationAgent] JSON match → topic='{best_topic}' "
              f"(score={best_score:.2f}) for: '{question}'")
        return best_topic

    print(f"[GenerationAgent] No JSON match (best={best_score:.2f}) → ChromaDB for: '{question}'")
    return None


# =============================================================================
# ── Helpers ───────────────────────────────────────────────────────────────────
# =============================================================================

def get_chroma_card_name(simulation_card_name: str) -> str:
    """Converts a full simulation card name to its ChromaDB display name."""
    mapped = SIMULATION_TO_CHROMA_NAME.get(simulation_card_name, simulation_card_name)
    print(f"[GenerationAgent] Mapped '{simulation_card_name}' → '{mapped}'")
    return mapped


def detect_target_card(question: str, winner_chroma_name: str) -> str | None:
    """
    Identifies which card the user is asking about.
    Returns the ChromaDB card name, or None if the question references a card
    outside our 20-card portfolio.
    """
    q_lower = question.lower()

    # Check winner card first, then all others
    winner_aliases = _ALL_CARD_ALIASES.get(winner_chroma_name, [])
    if any(alias in q_lower for alias in winner_aliases):
        return winner_chroma_name

    for chroma_name, aliases in SORTED_ALIASES:
        if chroma_name == winner_chroma_name:
            continue
        if any(alias in q_lower for alias in aliases):
            return chroma_name

    CARD_HINT_WORDS = ["credit", "hdfc", "icici", "axis", "sbi",
                       "kotak", "amex", "hsbc", "idfc", "au ",
                       "indusind", "yes bank", "citibank", "diners"]

    COMPARATIVE_WORDS = ["which card", "which cards", "all cards", "every card",
                         "highest", "lowest", "most", "least", "cheapest",
                         "expensive", "compare", "across", "among", "portfolio"]

    # Comparative questions don't need a specific card — default to winnerdef detect_target_card(question: str, winner_chroma_name: str) -> str | None:
    """
    Identifies which card the user is asking about.
    Returns the ChromaDB card name, or None if the question references a card
    outside our 20-card portfolio.
    """
    q_lower = question.lower()

    # Check winner card first, then all others
    winner_aliases = _ALL_CARD_ALIASES.get(winner_chroma_name, [])
    if any(alias in q_lower for alias in winner_aliases):
        return winner_chroma_name

    for chroma_name, aliases in SORTED_ALIASES:
        if chroma_name == winner_chroma_name:
            continue
        if any(alias in q_lower for alias in aliases):
            return chroma_name

    CARD_HINT_WORDS = ["credit", "hdfc", "icici", "axis", "sbi",
                       "kotak", "amex", "hsbc", "idfc", "au ",
                       "indusind", "yes bank", "citibank", "diners"]

    COMPARATIVE_WORDS = ["which card", "which cards", "all cards", "every card",
                         "highest", "lowest", "most", "least", "cheapest",
                         "expensive", "compare", "across", "among", "portfolio"]

    # Comparative questions don't need a specific card — default to winner
    # giving system a default card so it doesnt work
    if any(cw in q_lower for cw in COMPARATIVE_WORDS):
        return winner_chroma_name

    # Question mentions a bank/card keyword but didn't match any known card
    if any(hint in q_lower for hint in CARD_HINT_WORDS):
        return None

    return winner_chroma_name



#get details of one card from json
def _load_card_from_json(chroma_name: str) -> dict | None:
    """Loads the card_rules.json entry for a given ChromaDB card name."""
    ch_to_sim = {v: k for k, v in SIMULATION_TO_CHROMA_NAME.items()}
    sim_name  = ch_to_sim.get(chroma_name)
    try:
        with open(CARD_RULES_PATH, "r", encoding="utf-8") as f:
            rules = json.load(f)
        for card in rules:
            if card.get("card_name") == sim_name:
                return card
    except Exception as e:
        print(f"[GenerationAgent] JSON load failed: {e}")
    return None


#get details of multiple cards from json
def _load_all_cards_from_json() -> list[dict]:
    """Loads all card entries from card_rules.json."""
    try:
        with open(CARD_RULES_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[GenerationAgent] JSON load all failed: {e}")
        return []


def _cname(sim_name: str) -> str:
    """Converts a simulation card name to its ChromaDB display name."""
    return SIMULATION_TO_CHROMA_NAME.get(sim_name, sim_name)


#formats answer before sending to llm
def _fmt(answer: str) -> str:
    """Wraps a pre-built JSON answer with LLM instructions for faithful presentation."""
    return (
        f"[Context — sourced directly from card_rules.json]\n"
        f"{answer}\n\n"
        f"Instructions:\n"
        f"- State this information directly and confidently.\n"
        f"- Always end with: (Source: card_rules.json)\n"
        f"- Do not add disclaimers or guess beyond what is stated above."
    )


def _is_comparative(question: str) -> bool:
    """Returns True if the question asks for a cross-card comparison or ranking."""
    q_lower = question.lower()
    return any(t in q_lower for t in COMPARATIVE_TRIGGERS)


# =============================================================================
# ── JSON answer builder ───────────────────────────────────────────────────────
# =============================================================================

def answer_from_json(chroma_name: str, topic: str, question: str = "") -> str | None:
    """
    Builds a structured answer directly from card_rules.json for the given topic.
    Handles both single-card and comparative (cross-card) question variants.
    Returns None if the required data is missing, signalling a fallback to ChromaDB.
    """
    q_lower   = question.lower()
    is_comp   = _is_comparative(question)
    all_cards = _load_all_cards_from_json()
    if not all_cards:
        return None

    # ── FEE ──────────────────────────────────────────────────────────────────
    if topic == "fee":
        if is_comp:
            fees = sorted(
                [(_cname(c["card_name"]),
                  c.get("annual_fee") or 0,
                  c.get("annual_fee_with_gst") or 0)
                 for c in all_cards if c.get("annual_fee") is not None],
                key=lambda x: x[1]
            )
            if not fees:
                return None
            lines = "\n".join(
                f"  • {n}: ₹{f:,.0f} (₹{g:,.0f} with GST)" if g else f"  • {n}: ₹{f:,.0f}"
                for n, f, g in fees
            )
            if "highest" in q_lower or "most expensive" in q_lower:
                t = fees[-1]; summary = f"Highest: {t[0]} at ₹{t[1]:,.0f} (₹{t[2]:,.0f} with GST)."
            elif "lowest" in q_lower or "cheapest" in q_lower or "least" in q_lower:
                t = fees[0];  summary = f"Lowest: {t[0]} at ₹{t[1]:,.0f}."
            elif "free" in q_lower or "no annual fee" in q_lower or "zero" in q_lower:
                free = [n for n, f, g in fees if f == 0]
                summary = f"Cards with no annual fee: {', '.join(free)}." if free else "No zero-fee cards found."
            else:
                rupee_match = re.search(r"(?:₹|rs\.?\s*)(\d[\d,]*)", q_lower)
                if rupee_match:
                    target = int(rupee_match.group(1).replace(",", ""))
                    matched = [n for n, f, g in fees if f == target]
                    summary = (f"Card(s) with ₹{target:,} annual fee: {', '.join(matched)}."
                               if matched else f"No card found with ₹{target:,} annual fee.")
                else:
                    summary = "All cards ranked by annual fee (low → high):"
            return _fmt(f"{summary}\n\n{lines}")
        else:
            card = _load_card_from_json(chroma_name)
            if not card:
                return None
            fee, gst = card.get("annual_fee"), card.get("annual_fee_with_gst")
            if fee == 0:
                return _fmt(f"The {chroma_name} has no annual fee (₹0).")
            elif fee is not None:
                gst_str = f", ₹{gst:,.0f} with GST" if gst else ""
                return _fmt(f"The {chroma_name} annual fee is ₹{fee:,.0f}{gst_str}.")
            return None

    # ── REWARD RATES ─────────────────────────────────────────────────────────
    elif topic == "reward_rates":
        if is_comp:
            rows = []
            for c in all_cards:
                rates = c.get("reward_rates", {})
                rtype = c.get("reward_type", "?")
                vals  = [v for v in rates.values() if v is not None]
                if not vals:
                    continue
                best      = max(vals)
                best_cats = [cat.replace("_", " ") for cat, v in rates.items() if v == best]
                rows.append((best, _cname(c["card_name"]), rtype, best_cats))
            if not rows:
                return None
            rows.sort(key=lambda x: x[0], reverse=True)
            if "lowest" in q_lower or "least" in q_lower or "worst" in q_lower:
                rows.reverse(); label = "lowest"
            else:
                label = "highest"
            lines = "\n".join(
                f"  • {n} ({rt}): up to {v*100:.1f}% on {', '.join(cats)}"
                for v, n, rt, cats in rows
            )
            return _fmt(f"Cards ranked by {label} reward/cashback rate:\n{lines}")
        else:
            card = _load_card_from_json(chroma_name)
            if not card:
                return None
            rates = card.get("reward_rates", {})
            rtype = card.get("reward_type", "rewards")
            lines = [f"  • {cat.replace('_',' ').title()}: {v*100:.1f}%"
                     for cat, v in rates.items() if v is not None]
            if not lines:
                return None
            return _fmt(f"Reward rates for {chroma_name} ({rtype}):\n" + "\n".join(lines))

    # ── EXCLUSIONS ────────────────────────────────────────────────────────────
    elif topic == "exclusions":
        if is_comp:
            rows = sorted(
                [(_cname(c["card_name"]), c.get("exclusions", [])) for c in all_cards],
                key=lambda x: len(x[1]),
                reverse=("most" in q_lower or "highest" in q_lower or "longest" in q_lower)
            )
            lines = "\n".join(
                f"  • {n} ({len(excl)} exclusions): {', '.join(excl[:4])}" + (" ..." if len(excl) > 4 else "")
                for n, excl in rows
            )
            label = "most" if ("most" in q_lower or "highest" in q_lower) else "number of"
            return _fmt(f"Cards by {label} exclusions:\n{lines}")
        else:
            card = _load_card_from_json(chroma_name)
            if not card:
                return None
            excl = card.get("exclusions", [])
            if not excl:
                return None
            return _fmt(f"Excluded from rewards for {chroma_name}:\n" + "\n".join(f"  • {e}" for e in excl))

    # ── FOREX MARKUP ─────────────────────────────────────────────────────────
    elif topic == "forex_markup":
        if is_comp:
            rows = sorted(
                [(_cname(c["card_name"]), c.get("forex_markup")) for c in all_cards
                 if c.get("forex_markup") is not None],
                key=lambda x: x[1]
            )
            if not rows:
                return None
            if "lowest" in q_lower or "best" in q_lower or "least" in q_lower:
                summary = f"Lowest forex markup: {rows[0][0]} at {rows[0][1]*100:.2f}%."
            elif "highest" in q_lower or "most" in q_lower:
                summary = f"Highest forex markup: {rows[-1][0]} at {rows[-1][1]*100:.2f}%."
            else:
                summary = "All cards by forex markup (low → high):"
            lines = "\n".join(f"  • {n}: {v*100:.2f}%" for n, v in rows)
            return _fmt(f"{summary}\n\n{lines}")
        else:
            card = _load_card_from_json(chroma_name)
            if not card:
                return None
            markup = card.get("forex_markup")
            if markup is None:
                return None
            return _fmt(f"The forex markup for {chroma_name} is {markup*100:.2f}%.")

    # ── FUEL SURCHARGE WAIVER ─────────────────────────────────────────────────
    elif topic == "fuel_surcharge_waiver":
        if is_comp:
            yes = [_cname(c["card_name"]) for c in all_cards if c.get("fuel_surcharge_waiver") is True]
            no  = [_cname(c["card_name"]) for c in all_cards if c.get("fuel_surcharge_waiver") is False]
            return _fmt(
                f"Cards WITH fuel surcharge waiver: {', '.join(yes) or 'None'}.\n"
                f"Cards WITHOUT: {', '.join(no) or 'None'}."
            )
        else:
            card = _load_card_from_json(chroma_name)
            if not card:
                return None
            w = card.get("fuel_surcharge_waiver")
            if w is True:
                return _fmt(f"The {chroma_name} offers a fuel surcharge waiver.")
            elif w is False:
                return _fmt(f"The {chroma_name} does NOT offer a fuel surcharge waiver.")
            return None

    # ── REWARD TYPE ───────────────────────────────────────────────────────────
    elif topic == "reward_type":
        if is_comp:
            lines = "\n".join(
                f"  • {_cname(c['card_name'])}: {c.get('reward_type', '?')}"
                for c in all_cards
            )
            return _fmt(f"Reward types across all cards:\n{lines}")
        else:
            card = _load_card_from_json(chroma_name)
            if not card:
                return None
            rtype = card.get("reward_type")
            pval  = card.get("point_value_inr")
            if not rtype:
                return None
            pstr = f" Each point/mile is worth ₹{pval}." if pval else ""
            return _fmt(f"The {chroma_name} earns {rtype}.{pstr}")

    return None


# =============================================================================
# ── Groq caller ───────────────────────────────────────────────────────────────
# =============================================================================

def call_groq(messages: list) -> str:
    """
    Calls the Groq API with retry logic for rate limiting.
    Falls back to a local Ollama instance if all retries are exhausted.
    """
    max_retries = 3
    retry_delay = 20
    for attempt in range(max_retries):
        payload = json.dumps({
            "model": GROQ_MODEL,
            "messages": messages,
            "temperature": 0.3,
            "max_tokens": 1024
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
            if "rate_limit_exceeded" in error_body:
                if attempt < max_retries - 1:
                    print(f"[GenerationAgent] Rate limited. Waiting {retry_delay}s...")
                    time.sleep(retry_delay)
                    continue
                else:
                    return _call_ollama_fallback(messages)
            return f"[LLM call failed: {e}]"
        except Exception as e:
            return f"[LLM call failed: {e}]"
    return _call_ollama_fallback(messages)


def _call_ollama_fallback(messages: list) -> str:
    """Calls a locally running Ollama instance (llama3) as a fallback LLM."""
    print("[GenerationAgent] Using local Ollama (llama3)...")
    try:
        payload = json.dumps({
            "model": "llama3",
            "messages": messages,
            "stream": False
        }).encode("utf-8")
        req = urllib.request.Request(
            "http://localhost:11434/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=120) as response:
            data = json.loads(response.read().decode("utf-8"))
            return data["message"]["content"].strip()
    except Exception as e:
        return f"[Ollama fallback also failed: {e}]"


# =============================================================================
# ── ChromaDB retriever ────────────────────────────────────────────────────────
# =============================================================================

def retrieve_context(card_name: str, query: str, top_k: int = RAG_TOP_K) -> list[str]:
    """
    Retrieves the top-k relevant document chunks from ChromaDB for a given card
    and query. Falls back to an unfiltered search if the card-scoped query
    returns no results.
    """
    try:
        import chromadb
        client     = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
        collection = client.get_collection(name=CHROMA_COLLECTION)
        try:
            results   = collection.query(
                query_texts=[query],
                n_results=top_k,
                where={"card_name": {"$eq": card_name}}
            )
            documents = results.get("documents", [[]])[0]
            if not documents:
                raise Exception("No results with filter")
        except Exception:
            print(f"[GenerationAgent] Filter failed, falling back to unfiltered...")
            results   = collection.query(query_texts=[query], n_results=top_k)
            documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        print(f"[GenerationAgent] Retrieved {len(documents)} chunks from ChromaDB.")
        for i, (doc, meta) in enumerate(zip(documents, metadatas)):
            print(f"  Chunk {i+1} source: {meta}")
            print(f"  Preview: {doc[:100]}\n")
        return documents
    except ImportError:
        print("[GenerationAgent] WARNING: chromadb not installed.")
        return []
    except Exception as e:
        print(f"[GenerationAgent] WARNING: ChromaDB retrieval failed: {e}")
        return []


# =============================================================================
# ── Prompt builders ───────────────────────────────────────────────────────────
# =============================================================================

def build_initial_prompt(simulation_result: dict, retrieved_chunks: list[str]) -> str:
    """Builds the initial RAG-augmented prompt for the first recommendation response."""
    profile_type  = simulation_result.get("profile_type", "unknown")
    monthly_spend = simulation_result.get("monthly_spend", {})
    winner        = simulation_result.get("winner", {})
    ranked_cards  = simulation_result.get("ranked_cards", [])

    spend_lines = "\n".join(
        f"  - {cat.replace('_', ' ').title()}: ₹{amount:,.0f}/month"
        for cat, amount in monthly_spend.items()
    )

    top_cards = ranked_cards[:5]
    ranking_lines = "\n".join(
        f"  #{c['rank']} {c['card_name']} ({c['reward_type']}) — "
        f"NRV: ₹{c['net_reward_value_inr']:,.2f} "
        f"[Reward: ₹{c['total_reward_inr']:,.2f} | Cost: ₹{c['total_cost_inr']:,.2f}]"
        for c in top_cards
    )

    winner_lines = (
        f"  Card Name   : {winner.get('card_name', 'N/A')}\n"
        f"  Reward Type : {winner.get('reward_type', 'N/A')}\n"
        f"  Total Reward: ₹{winner.get('total_reward_inr', 0):,.2f}\n"
        f"  Annual Cost : ₹{winner.get('total_cost_inr', 0):,.2f}\n"
        f"  Net Value   : ₹{winner.get('net_reward_value_inr', 0):,.2f}"
    )

    if retrieved_chunks:
        rag_context = "\n\n---\n".join(
            f"[Chunk {i+1}]: {chunk[:600]}" for i, chunk in enumerate(retrieved_chunks)
        )
    else:
        rag_context = "No additional context retrieved from documents."

    return f"""You are an expert Indian credit card advisor for SaveSage++.

You have been provided with:
1. The user's spending profile
2. Results of a 12-month mathematical simulation across all available cards
3. Relevant clauses retrieved directly from the winning card's official documents

════════════════════════════════════════
USER PROFILE: {profile_type.replace('_', ' ').title()}

MONTHLY SPENDING:
{spend_lines}

════════════════════════════════════════
SIMULATION RESULTS (Top 5 by Net Reward Value):
{ranking_lines}

WINNING CARD BREAKDOWN:
{winner_lines}

════════════════════════════════════════
RETRIEVED CONTEXT FROM CARD DOCUMENTS:
{rag_context}

════════════════════════════════════════
Based on all of the above, please provide:
1. A clear recommendation of the winning card and why it fits this user.
2. The top 2 spending categories where this card gives the most value.
3. Any important caveats (caps, exclusions, forex markup, etc.).
4.Mention the #2 ranked card from the simulation results above as the runner-up alternative. 
Use only the ranking list provided — do not suggest cards from your own knowledge.

Write in a friendly, conversational tone. Be specific with numbers where helpful.
Keep the response under 250 words. Only cite numbers and features that appear 
explicitly in the simulation results or retrieved context. Do not invent card features.
Match the card's actual reward categories from the documents to the user's spending.

STRICT RULES:
Only mention spending categories that are explicitly named in the 
retrieved context. If fewer than 2 are documented, mention only 
what is available. Never infer or approximate."""


def build_followup_context(
    question: str,
    chroma_card_name: str,
    simulation_result: dict,
    last_topic: str | None = None,
) -> tuple[str, str | None]:
    """
    Determines how to answer a follow-up question:
      1. Detects which card the question targets.
      2. Attempts to answer from card_rules.json if the topic matches.
         Short follow-ups (≤6 words) may inherit the previous turn's topic.
      3. Falls through to ChromaDB with query expansion and re-ranking.

    Returns (context_string, resolved_topic_or_None).
    """
    # ── Step 1: Detect target card ────────────────────────────────────────────
    target_card = detect_target_card(question, chroma_card_name)

    if target_card is None:
        return (
            "[Context]\n"
            "The card mentioned is not in our portfolio.\n\n"
            "Instructions:\n"
            "- Say exactly: 'Sorry, I don't have information about that card. "
            "I can only answer questions about the 20 cards in our portfolio: "
            + ", ".join(SIMULATION_TO_CHROMA_NAME.values()) + "'\n"
            "- Do not use data from any other card.",
            None
        )

    # ── Step 2: Try answering from JSON ───────────────────────────────────────
    json_topic = detect_json_topic(question)

    # Carry the previous topic forward for short elliptical follow-ups
    # like "and amex platinum travel?" that have no detectable topic of their own
    if not json_topic and last_topic:
        q_words = question.strip().split()
        if len(q_words) <= 6:
            print(
                f"[GenerationAgent] Short follow-up — carrying topic "
                f"'{last_topic}' forward for card '{target_card}'"
            )
            json_topic = last_topic

    if json_topic:
        print(f"[GenerationAgent] Trying JSON for topic='{json_topic}', card='{target_card}'")
        json_answer = answer_from_json(target_card, json_topic, question)
        if json_answer is not None:
            print(f"[GenerationAgent] JSON answered. Returning.")
            return json_answer, json_topic
        else:
            print(f"[GenerationAgent] JSON had no data for topic='{json_topic}' → falling through to ChromaDB")

    # ── Step 3: Fall through to ChromaDB ─────────────────────────────────────
    print(f"[GenerationAgent] Routing to ChromaDB for: '{question}' | card='{target_card}'")
    try:
        import chromadb

        client     = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
        collection = client.get_collection(name=CHROMA_COLLECTION)

        # For short follow-ups, enrich the question with the last topic context
        q_words = question.strip().split()
        effective_question = question
        if len(q_words) <= 6 and last_topic:
            effective_question = f"{last_topic.replace('_', ' ')} {question}"
            print(f"[GenerationAgent] Short ChromaDB follow-up — enriched query: '{effective_question}'")

        # Expand the question into 3 keyword queries suited for vector search
        expansion_prompt = (
            f"You are helping retrieve clauses from a credit card's official PDF documents "
            f"(MITC, Terms & Conditions, Key Fact Statement, Lounge Guide, Benefits Rewards guide).\n"
            f"Expand the following user question into exactly 3 short keyword search queries "
            f"suitable for a vector database search over these documents.\n"
            f"Rules:\n"
            f"- Each query must be 3-8 words only.\n"
            f"- Use plain keywords, no site: operators, no quotes, no URLs.\n"
            f"- Focus on the exact clause or policy the user is asking about.\n"
            f"- One query per line, no numbering, no bullets.\n\n"
            f"User question: {effective_question}"  # ← changed from `question`
        )
        expanded = call_groq([{"role": "user", "content": expansion_prompt}])
        queries = [
            q.strip().lstrip("0123456789.-) ").strip('"').strip("'")
            for q in expanded.strip().split("\n")
            if q.strip() and len(q.strip()) > 5
        ][:3]
        if not queries:
            queries = [question]
        print(f"[GenerationAgent] Expanded queries: {queries}")

        # Retrieve and deduplicate chunks across all expanded queries
        all_raw_docs, all_raw_metas = [], []
        for q in queries:
            results = collection.query(
                query_texts=[q],
                n_results=3,
                where={"card_name": {"$eq": target_card}}
            )
            all_raw_docs.extend(results.get("documents", [[]])[0])
            all_raw_metas.extend(results.get("metadatas", [[]])[0])

        seen = set()
        final_docs, final_metas = [], []
        for doc, meta in zip(all_raw_docs, all_raw_metas):
            if doc not in seen:
                seen.add(doc)
                final_docs.append(doc)
                final_metas.append(meta)

        # Re-rank by fuzzy relevance to the original question
        # Re-rank by fuzzy relevance to the enriched question
        if final_docs:
            paired = sorted(
                zip(final_docs, final_metas),
                key=lambda x: fuzz.partial_ratio(effective_question.lower(), x[0].lower()),
                reverse=True                        # ← changed from `question`
            )
            final_docs, final_metas = zip(*paired)
            final_docs, final_metas = list(final_docs), list(final_metas)

        print(f"[GenerationAgent] {len(final_docs)} chunks retrieved for: {target_card}")

        if not final_docs:
            return (
                "[Context]\n"
                "No relevant information found in the retrieved documents.\n\n"
                "Instructions:\n"
                "- Say exactly: 'This information is not available in the retrieved documents.'\n"
                "- Do not guess.",
                None
            )

        chunks = []
        for doc, meta in zip(final_docs, final_metas):
            card  = meta.get("card_name", "Unknown")
            dtype = meta.get("doc_type", "Unknown")
            chunks.append(f"[SOURCE: {card} | {dtype}]\n{doc[:800]}")

        rag_text = "\n\n---\n".join(chunks)

        return f"""[Context retrieved from official card documents (PDFs)]

{rag_text}

Instructions:
- Answer ONLY using the context above.
- EVERY fact MUST end with (Source: Card Name | Doc Type).
- Extract exact numbers, percentages, ₹ caps — do not paraphrase vaguely.
- If the answer is not in any chunk, say exactly:
  "This information is not available in the retrieved documents."
- Never guess or invent.
- Do NOT add any closing disclaimer or caveat sentence at the end.""", None

    except Exception as e:
        print(f"[GenerationAgent] WARNING: Follow-up RAG failed: {e}")
        return "", None


# =============================================================================
# ── Follow-up loop ────────────────────────────────────────────────────────────
# =============================================================================

def run_followup_loop(
    conversation_history: list,
    chroma_card_name: str,
    simulation_result: dict
) -> None:
    """
    Interactive REPL that lets the user ask follow-up questions after the initial
    recommendation. Maintains conversation history and topic carry-over across turns.
    """
    print("\n" + "─" * 60)
    print("💬 You can now ask follow-up questions about your recommended card.")
    print("   Type 'done' or 'exit' to finish.\n")

    last_topic: str | None = None

    while True:
        user_question = input("Your question: ").strip()
        if not user_question:
            continue
        if user_question.lower() in ("exit", "quit", "done", "bye", "no", "thanks", "thank you"):
            print("\n[GenerationAgent] Session ended. Good luck with your card choice! 🎉")
            break

        print("\n[GenerationAgent] Retrieving relevant context...")
        rag_injection, resolved_topic = build_followup_context(
            user_question, chroma_card_name, simulation_result, last_topic
        )

        if resolved_topic:
            last_topic = resolved_topic

        if rag_injection:
            message_content = f"{rag_injection}\n\nUser question: {user_question}"
        else:
            message_content = user_question

        conversation_history.append({"role": "user", "content": message_content})
        response = call_groq(conversation_history)
        # Replace injected context with the original question in history
        # so the LLM sees a clean conversation without repeated context blobs
        conversation_history[-1] = {"role": "user", "content": user_question}
        conversation_history.append({"role": "assistant", "content": response})

        print(f"\n🤖 {response}\n")
        print("─" * 60)


# =============================================================================
# ── Main generation pipeline ──────────────────────────────────────────────────
# =============================================================================

def run_generation(simulation_result: dict) -> dict:
    """
    Orchestrates the full generation flow: retrieves RAG context for the winning
    card, builds the initial recommendation via Groq, then hands off to the
    interactive follow-up loop.
    """
    winner       = simulation_result.get("winner", {})
    card_name    = winner.get("card_name", "")
    user_id      = simulation_result.get("user_id", "unknown")
    profile_type = simulation_result.get("profile_type", "unknown")

    print(f"\n[GenerationAgent] Generating recommendation for: {card_name}")
    chroma_name = get_chroma_card_name(card_name)

    rag_query = (
        f"cashback rate percentage reward categories exclusions caps "
        f"online shopping dining fuel {card_name}"
    )
    retrieved_chunks = retrieve_context(chroma_name, rag_query, top_k=RAG_TOP_K)

    print(f"[GenerationAgent] Calling {GROQ_MODEL} via Groq...")
    system_message = {
        "role": "system",
        "content": (
            "You are an expert Indian credit card advisor for SaveSage++. "
            "Always base your answers on the provided simulation data and document context. "
            "Never invent card features or reward rates. "
            "CRITICAL: Every fact in your response must end with a source citation: "
            "(Source: Card Name | Doc Type). "
            "Never mention annual fee, joining fee, or any fee amount unprompted."
        )
    }

    initial_prompt    = build_initial_prompt(simulation_result, retrieved_chunks)
    conversation_history = [
        system_message,
        {"role": "user", "content": initial_prompt}
    ]

    recommendation = call_groq(conversation_history)
    print("\n" + "=" * 60)
    print("🤖 RECOMMENDATION")
    print("=" * 60)
    print(recommendation)
    print("=" * 60)

    conversation_history.append({"role": "assistant", "content": recommendation})
    run_followup_loop(conversation_history, chroma_name, simulation_result)

    return {
        "user_id":          user_id,
        "profile_type":     profile_type,
        "winner_card":      card_name,
        "retrieved_chunks": retrieved_chunks,
        "recommendation":   recommendation
    }


# =============================================================================
# ── Entry point ───────────────────────────────────────────────────────────────
# =============================================================================

if __name__ == "__main__":
    sys.path.append(str(Path(__file__).resolve().parent))
    from simulation_agent import run_simulation

    sim_result = run_simulation()
    gen_result = run_generation(sim_result)

    print("\n" + "=" * 60)
    print("FINAL RECOMMENDATION")
    print("=" * 60)
    print(f"User    : {gen_result['user_id']} ({gen_result['profile_type']})")
    print(f"Winner  : {gen_result['winner_card']}")
    print(f"RAG chunks used: {len(gen_result['retrieved_chunks'])}")
    print("\n🤖 Generated Recommendation:\n")
    print(gen_result["recommendation"])