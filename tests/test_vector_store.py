from app.embedding_service import EmbeddingService
from app.vector_store import FAISSVectorStore

# Initialize embedding model
embedding_service = EmbeddingService()


# Sample documents
documents = [
    {
        "chunk_id": 0,
        "page": 1,
        "text": "Customers can request a refund within 30 days of purchase.",
    },
    {
        "chunk_id": 1,
        "page": 2,
        "text": "Python is a popular programming language used in AI.",
    },
    {
        "chunk_id": 2,
        "page": 3,
        "text": "Refund requests must be submitted through customer support.",
    },
    {
        "chunk_id": 3,
        "page": 4,
        "text": "Machine learning models can analyze large datasets.",
    },
]


# Generate embeddings for documents
texts = [document["text"] for document in documents]

embeddings = embedding_service.generate_embeddings(texts)


# Initialize FAISS
vector_store = FAISSVectorStore(dimension=384)


# Add documents
vector_store.add_documents(documents, embeddings)


# User question
question = "How can I get my money back?"


# Generate question embedding
question_embedding = embedding_service.generate_embeddings([question])


# Search
results = vector_store.search(question_embedding, top_k=3)


# Display results
print("\nSearch Results:")

for result in results:

    print("\n---------------------")

    print("Chunk ID:", result["chunk_id"])
    print("Page:", result["page"])
    print("Similarity:", round(result["score"], 4))
    print("Text:", result["text"])


# Validate
assert len(results) == 3

assert results[0]["score"] >= results[1]["score"]

assert results[0]["page"] in [1, 3]

print("\nAll vector search tests passed!")
