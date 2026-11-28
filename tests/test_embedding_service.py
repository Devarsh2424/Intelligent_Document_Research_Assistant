import numpy as np

from app.embedding_service import EmbeddingService

# Create embedding service
embedding_service = EmbeddingService()


# Example sentences
texts = [
    "How do I get my money back?",
    "What is the refund policy?",
    "How do I learn Python programming?",
]


# Generate embeddings
vectors = embedding_service.generate_embeddings(texts)


# Display information
print("\nEmbedding output:")
print(vectors)

print("\nShape:", vectors.shape)

print("\nVector dimensions:", vectors.shape[1])


# Calculate cosine similarity
similarity_1 = np.dot(vectors[0], vectors[1])

similarity_2 = np.dot(vectors[0], vectors[2])


print("\nSimilarity between sentence 1 and 2:")
print(similarity_1)

print("\nSimilarity between sentence 1 and 3:")
print(similarity_2)


# Validate
assert vectors.shape == (3, 384)

assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)

assert similarity_1 > similarity_2

print("\nAll embedding tests passed!")
