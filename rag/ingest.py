# rag/ingest.py

import os
import pdfplumber
import chromadb
from chromadb.utils import embedding_functions
from rag.chunking import clean_pdf_text, chunk_card_document
from tqdm import tqdm

DATA_DIR = "data/raw_docs"
VECTOR_STORE_DIR = "rag/vector_store"

# Using sentence-transformers for embeddings (free, no API cost)
EMBEDDING_FN = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"  # fast, good quality, 384-dim
)


def parse_filename(filename: str) -> str:
    """Parse doc type from filename like 'HDFC_Infinia_MITC_2024.pdf'"""
    parts = filename.replace(".pdf", "").split("_")
    doc_types = {"MITC", "TNC", "BR", "FAQ", "LG", "KFS", "PDS"}
    for part in parts:
        if part.upper() in doc_types:
            return part.upper()
    return "BR"  # default


FOLDER_TO_CARD_NAME = {
    "Amex_BlueCash": "Amex Blue Cash",
    "Amex_Platinum": "Amex Platinum",
    "Amex_Travel": "Amex Platinum Travel",
    "AU_Altura": "AU Altura",
    "Axis_ACE": "Axis ACE",
    "Axis_Airtel": "Axis Airtel",
    "Axis_Atlas": "Axis Atlas",
    "Axis_Flipkart": "Axis Flipkart",
    "Axis_Magnus": "Axis Magnus",
    "Axis_Reserve": "Axis Reserve",
    "Axis_Select": "Axis Select",
    "HDFC_Diners_Club_Black": "HDFC Diners Club Black",
    "HDFC_Infinia": "HDFC Infinia",
    "HDFC_Millenia": "HDFC Millennia",
    "HDFC_MoneyBackPlus": "HDFC MoneyBack+",
    "HDFC_Pixel": "HDFC Pixel",
    "HDFC_Regalia_Gold": "HDFC Regalia Gold",
    "HDFC_Swiggy": "Swiggy HDFC",
    "HDFC_Tata_Neu_Infinity": "Tata Neu Infinity HDFC",
    "HSBC_Premier": "HSBC Premier",
    "ICICI_Amazon_Pay": "ICICI Amazon Pay",
    "ICICI_Emeralde_Private": "ICICI Emeralde Private",
    "ICICI_HPCL_Super_Saver": "ICICI HPCL Super Saver",
    "IDFC_First_Millennia": "IDFC First Millennia",
    "Kotak_Air": "Kotak Air",
    "Marriot_Bonvoy_HDFC": "Marriott Bonvoy HDFC",
    "RBL_World_Safari": "RBL World Safari",
    "SBI_Aurum": "SBI Aurum",
    "SBI_BPCL_Octane": "BPCL SBI Octane",
    "SBI_Cashback": "SBI Cashback",
    "SBI_Elite": "SBI Elite",
    "SBI_Paytm": "Paytm SBI",
    "SBI_Reliance": "Reliance SBI",
    "SBI_SimplyCLICK": "SBI SimplyCLICK",
    "SC_Smart": "Standard Chartered Smart",
    "Stan_C_Ultimate": "Standard Chartered Ultimate",
    "Vistara_IDFC": "Vistara IDFC",
}


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF file."""
    full_text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    full_text += text + "\n"
    except Exception as e:
        print(f"  [WARNING] Could not read {pdf_path}: {e}")
    return full_text


def build_vector_database():
    """
    Main function. Reads all PDFs, chunks them, embeds them, stores in ChromaDB.
    Run this ONCE before running the main system.
    """
    # Initialize ChromaDB
    client = chromadb.PersistentClient(path=VECTOR_STORE_DIR)
    
    # Delete existing collection if rebuilding
    try:
        client.delete_collection("credit_cards")
    except:
        pass
    
    collection = client.create_collection(
        name="credit_cards",
        embedding_function=EMBEDDING_FN,
        metadata={"hnsw:space": "cosine"}
    )
    
    pdf_files = []

    for root, dirs, files in os.walk(DATA_DIR):
        for file in files:
            if file.endswith(".pdf"):
                pdf_files.append(os.path.join(root, file))
    
    if not pdf_files:
        print(f"[ERROR] No PDFs found in {DATA_DIR}")
        return
    
    print(f"Found {len(pdf_files)} PDFs. Building vector database...")
    
    all_documents = []
    all_metadatas = []
    all_ids = []
    
    for pdf_file in tqdm(pdf_files, desc="Processing PDFs"):
        pdf_path = pdf_file
        filename = os.path.basename(pdf_file)
        folder_name = os.path.basename(os.path.dirname(pdf_file))
    
        card_name = FOLDER_TO_CARD_NAME.get(folder_name, folder_name.replace("_", " "))
        doc_type = parse_filename(filename)
        
        # Extract text
        raw_text = extract_text_from_pdf(pdf_path)
        if not raw_text:
            print(f"  [SKIP] No text extracted from {pdf_file}")
            continue
        
        # Clean text
        clean_text = clean_pdf_text(raw_text)
        
        # Chunk
        chunks = chunk_card_document(clean_text, card_name, doc_type)
        
        for chunk in chunks:
            chunk_id = f"{card_name}_{doc_type}_{chunk['chunk_index']}_{hash(chunk['text']) % 10000}".replace(" ", "_")
            
            all_documents.append(chunk["text"])
            all_metadatas.append({
                "card_name": card_name,
                "doc_type": doc_type,
                "chunk_index": chunk["chunk_index"],
                "keyword_tags": ",".join(chunk["keyword_tags"])
            })
            all_ids.append(chunk_id)
    
    # Batch insert into ChromaDB (max 5000 at a time)
    batch_size = 500
    for i in range(0, len(all_documents), batch_size):
        collection.add(
            documents=all_documents[i:i+batch_size],
            metadatas=all_metadatas[i:i+batch_size],
            ids=all_ids[i:i+batch_size]
        )
    
    print(f"Done. Stored {len(all_documents)} chunks for {len(pdf_files)} PDFs.")
    return collection


if __name__ == "__main__":
    build_vector_database()