# rag/retriever.py

import chromadb
from chromadb.utils import embedding_functions

VECTOR_STORE_DIR = "rag/vector_store"
EMBEDDING_FN = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

_collection = None  # module-level cache — load DB once


def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=VECTOR_STORE_DIR)
        _collection = client.get_collection(
            name="credit_cards",
            embedding_function=EMBEDDING_FN
        )
    return _collection


def retrieve_for_card(card_name: str, query_aspects: list[str], n_results: int = 8) -> list[dict]:
    """
    Retrieve relevant chunks for a specific card.
    
    Args:
        card_name: e.g. "HDFC Regalia Gold"
        query_aspects: list of things to look for, e.g. ["reward rate", "exclusions", "annual fee"]
        n_results: how many chunks to return per query aspect
    
    Returns:
        List of chunk dicts with text and metadata
    """
    collection = get_collection()
    results = []
    
    for aspect in query_aspects:
        query = f"{card_name} {aspect}"
        
        response = collection.query(
            query_texts=[query],
            n_results=n_results,
            where={"card_name": card_name},  # ONLY get chunks for THIS card
        )
        
        for i, doc in enumerate(response["documents"][0]):
            results.append({
                "text": doc,
                "card_name": response["metadatas"][0][i]["card_name"],
                "doc_type": response["metadatas"][0][i]["doc_type"],
                "relevance_score": 1 - response["distances"][0][i]  # cosine similarity
            })
    
    # Deduplicate by text content
    seen = set()
    unique_results = []
    for r in results:
        if r["text"] not in seen:
            seen.add(r["text"])
            unique_results.append(r)
    
    # Sort by relevance
    unique_results.sort(key=lambda x: x["relevance_score"], reverse=True)
    
    return unique_results[:15]  # top 15 chunks


def list_all_cards() -> list[str]:
    """Return all unique card names in the database."""
    collection = get_collection()
    results = collection.get(include=["metadatas"])
    cards = list(set(m["card_name"] for m in results["metadatas"]))
    return sorted(cards)


if __name__ == "__main__":
    print("All cards in database:")
    cards = list_all_cards()
    for card in cards:
        print(f"  {card}")
    
    print(f"\nTotal: {len(cards)} cards")