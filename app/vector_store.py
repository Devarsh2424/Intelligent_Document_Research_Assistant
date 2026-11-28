import faiss
import numpy as np

class FAISSVectorStore:
    def __init__(self, dimension: int = 384):
        self.dimension = dimension

        # similarity search index
        self.index = faiss.IndexFlatIP(dimension)

        # Store text and metadata separately
        self.documents = []

    def add_documents(self, documents: list[dict], embeddings: np.ndarray):
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array")

        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Expected {self.dimension} dimensions, "
                f"received {embeddings.shape[1]}"
            )

        if len(documents) == 0:
            return

        embeddings = np.asarray(embeddings, dtype=np.float32)

        # Adding vectors to FAISS
        self.index.add(embeddings)

        # Storing corresponding document information
        self.documents.extend(documents)

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[dict]:
        if self.index.ntotal == 0:
            return []

        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        # Converting query into the expected format
        query_embedding = np.asarray(query_embedding, dtype=np.float32)

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)

        if query_embedding.shape[1] != self.dimension:
            raise ValueError("Query embedding dimension mismatch")

        # Search only as many results as are available
        top_k = min(top_k, self.index.ntotal)

        # Search FAISS
        scores, indices = self.index.search(query_embedding, top_k)

        results = []

        for score, index_position in zip(
            scores[0],
            indices[0]
        ):
            # FAISS uses -1 for missing results
            if index_position == -1:
                continue

            document = self.documents[index_position]

            results.append(
                {
                    "score": float(score),
                    "chunk_id": document["chunk_id"],
                    "page": document["page"],
                    "source": document.get("source", "Unknown"),
                    "text": document["text"],
                }
            )

        return results
