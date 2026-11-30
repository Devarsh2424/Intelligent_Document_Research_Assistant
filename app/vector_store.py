import json 
from  pathlib import Path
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

    def find_document_by_hash(self, document_hash: str):
        for document in self.documents:
            if document.get("document_hash") == document_hash:
                return document.get("source", "Unknown")
        return None 

    def get_documents(self):
        documents = {}

        for chunk in self.documents:
            document_hash = chunk.get("document_hash", chunk.get("source", "Unknown"))

            if document_hash not in documents:
                documents[document_hash] = {
                    "filename": chunk.get("source", "Unknown"),
                    "document_hash": document_hash,
                    "chunks": 0,
                    "pages": set()
                }
            documents[document_hash]["chunks"] += 1
            documents[document_hash]["pages"].add(chunk["page"])

        result = []
        for document in documents.values():
            document["pages"] = len(document["pages"])
            result.append(document)
        return result

    def delete_document(self, document_hash : str):
        # Find vectors belonging to other documents
        remaining_documents = []
        remaining_embeddings = []

        # Reconstruct all vectors currently stored
        all_embeddings = self.index.reconstruct_n(0, self.index.ntotal)

        for position, document in enumerate(self.documents):
            if document.get("document_hash") == document_hash:
                # Skip document being deleted
                continue

            remaining_documents.append(document)

            remaining_embeddings.append(all_embeddings[position])

        # Document was not found
        if len(remaining_documents) == len(self.documents):
            return False

        # Rebuilding FAISS Index
        self.index = faiss.IndexFlatIP(self.dimension)

        self.documents = remaining_documents

        if remaining_embeddings:
            embeddings_array = np.asarray(remaining_embeddings, dtype=np.float32)
            self.index.add(embeddings_array)

        # Saving the updated database
        self.save()
        print(f"Document deleted: {document_hash}")
        return True

    def save(self, directory : str = "vector store"):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        index_path = directory / "faiss.index"
        metadata_path = directory / "metadata.json"

        faiss.write_index(self.index, str(index_path))

        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(self.documents, file, indent=4, ensure_ascii=False)

        print(f"Vector database saved to: {directory}")

    def load(self, directory: str = "vector_store"):
        directory = Path(directory)
        index_path = directory / "faiss.index"
        metadata_path = directory / "metadata.json"

        if not index_path.exists() or not metadata_path.exists():
            print("No saved vector database found. " "Starting with an empty database.")
            return False

        loaded_index = faiss.read_index(str(index_path))

        # Verify embedding dimension
        if loaded_index.d != self.dimension:
            raise ValueError(
                "Saved vector database has " "an incompatible embedding dimension."
            )

        # Load metadata
        with open(metadata_path,"r",encoding="utf-8") as file:
            loaded_documents = json.load(file)

        # Ensuring vectors and metadata match
        if loaded_index.ntotal != len(loaded_documents):
            raise ValueError("Vector count and metadata count do not match.")

        self.index = loaded_index
        self.documents = loaded_documents
        print(f"Loaded {self.index.ntotal} vectors from persistent storage.")
        return True
