import chromadb
client = chromadb.PersistentClient(path='rag/vector_store')
collection = client.get_collection('credit_cards')
results = collection.get(
    where={'card_name': {'$eq': 'Swiggy HDFC'}},
    include=['documents', 'metadatas']
)
docs = results['documents']
metas = results['metadatas']
print(f'Total chunks for Swiggy HDFC: {len(docs)}')
for i, (doc, meta) in enumerate(zip(docs, metas)):
    print(f'\nChunk {i} | {meta}')
    print(doc[:200])
    print('---')


print("\nFULL CHUNK 77:")
print(docs[77])