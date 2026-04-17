# rag/chunking.py

import re

def clean_pdf_text(raw_text: str) -> str:
    """Clean up garbled PDF text extraction artifacts."""
    # Remove page numbers
    text = re.sub(r'\n\s*\d+\s*\n', '\n', raw_text)
    # Collapse multiple newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Remove header/footer patterns common in bank PDFs
    text = re.sub(r'Page \d+ of \d+', '', text)
    text = re.sub(r'HDFC Bank|ICICI Bank|Axis Bank|SBI Cards', '', text, flags=re.IGNORECASE)
    return text.strip()


def chunk_card_document(text: str, card_name: str, doc_type: str, chunk_size: int = 500) -> list[dict]:
    """
    Split a document into chunks. Returns a list of chunk dicts.
    
    Each chunk has: text, card_name, doc_type, chunk_index, keyword_tags
    
    Strategy:
    - MITC/TNC: chunk by section (look for numbered headings)
    - BR: chunk by paragraph  
    - FAQ: chunk by Q&A pair
    """
    
    chunks = []
    
    if doc_type in ["MITC", "TNC"]:
        chunks = _chunk_by_section(text, card_name, doc_type)
    elif doc_type == "FAQ":
        chunks = _chunk_by_qa(text, card_name, doc_type)
    else:  # BR, KFS, PDS, LG
        chunks = _chunk_by_paragraph(text, card_name, doc_type, chunk_size)
    
    # Tag each chunk with keywords for better retrieval
    for chunk in chunks:
        chunk["keyword_tags"] = _extract_keyword_tags(chunk["text"])
    
    return chunks


def _chunk_by_section(text: str, card_name: str, doc_type: str) -> list[dict]:
    """Split by numbered/lettered sections"""
    
    # Broader pattern — catches:
    # "1. Section", "A) Section", "I) Section", "SECTION 1:", "1.1 Section"
    section_pattern = re.compile(
        r'\n(?='
        r'(?:\d+[\.\)]\s+[A-Z])'        # 1. Title or 1) Title
        r'|(?:[A-Z][\.\)]\s+[A-Z])'     # A. Title or A) Title  
        r'|(?:SECTION\s+[IVX\d]+)'      # SECTION I or SECTION 1
        r'|(?:\d+\.\d+\s+[A-Z])'        # 1.1 Title
        r')',
        re.MULTILINE
    )
    
    sections = section_pattern.split(text)
    chunks = []

    for i, section in enumerate(sections):
        section = section.strip()
        if len(section) < 50:
            continue

        # If section is too large (>2000 chars), split it further
        if len(section) > 2000:
            sub_chunks = _chunk_by_paragraph(section, card_name, doc_type, chunk_size=800)
            for j, sub in enumerate(sub_chunks):
                sub["chunk_index"] = float(f"{i}.{j}")
                chunks.append(sub)
        else:
            chunks.append({
                "text": section,
                "card_name": card_name,
                "doc_type": doc_type,
                "chunk_index": i,
                "keyword_tags": []
            })

    if len(chunks) <= 1:
        return _chunk_by_paragraph(text, card_name, doc_type, 800)

    return chunks


def _chunk_by_qa(text: str, card_name: str, doc_type: str) -> list[dict]:
    """Split FAQ by Q: / A: patterns"""
    qa_pattern = re.compile(r'\n(?=Q[\.:]\s)', re.MULTILINE)
    qas = qa_pattern.split(text)
    
    chunks = []
    for i, qa in enumerate(qas):
        if len(qa.strip()) > 30:
            chunks.append({
                "text": qa.strip(),
                "card_name": card_name,
                "doc_type": doc_type,
                "chunk_index": i,
                "keyword_tags": []
            })
    
    return chunks if chunks else _chunk_by_paragraph(text, card_name, doc_type, 500)


def _chunk_by_paragraph(text: str, card_name: str, doc_type: str, chunk_size: int) -> list[dict]:
    """Simple paragraph-based chunking with overlap."""
    paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 30]
    
    chunks = []
    current_chunk = ""
    chunk_index = 0
    
    for para in paragraphs:
        if len(current_chunk) + len(para) < chunk_size:
            current_chunk += "\n\n" + para
        else:
            if current_chunk:
                chunks.append({
                    "text": current_chunk.strip(),
                    "card_name": card_name,
                    "doc_type": doc_type,
                    "chunk_index": chunk_index,
                    "keyword_tags": []
                })
                chunk_index += 1
            current_chunk = para
    
    if current_chunk:
        chunks.append({
            "text": current_chunk.strip(),
            "card_name": card_name,
            "doc_type": doc_type,
            "chunk_index": chunk_index,
            "keyword_tags": []
        })
    
    return chunks


def _extract_keyword_tags(text: str) -> list[str]:
    """Tag chunks with keywords to improve retrieval relevance."""
    text_lower = text.lower()
    tags = []
    
    keyword_groups = {
        "reward_rate": ["cashback", "reward points", "% back", "earn rate", "points per ₹", "reward rate", "5%", "2%", "1%"],
        "caps":        ["maximum", "capped at", "up to ₹", "per month", "per quarter", "monthly limit", "max cashback"],
        "exclusions":  ["not applicable", "excluded", "not eligible", "except", "no reward", 
                        "not earn", "excluded from", "following transactions", "not be eligible",
                        "wallet", "fuel transaction", "emi", "rent payment", "government"],
        "fees":        ["annual fee", "joining fee", "membership fee", "waiver", "renewal fee"],
        "travel":      ["lounge", "air miles", "flight", "hotel", "forex", "airport"],
        "fuel":        ["petrol", "diesel", "fuel surcharge", "bpcl", "indianoil", "fuel transaction"],
        "welcome":     ["welcome bonus", "joining bonus", "welcome gift", "first year"],
    }
    
    for tag, keywords in keyword_groups.items():
        if any(kw in text_lower for kw in keywords):
            tags.append(tag)
    
    return tags