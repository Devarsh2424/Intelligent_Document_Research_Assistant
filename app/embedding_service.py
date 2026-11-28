from sentence_transformers import SentenceTransformer
import numpy as np

class EmbeddingService:

    def __init__(self, model_name="all-MiniLM-L6-v2"):
        print("Loading Embedding Model...")

        self.model = SentenceTransformer(model_name, device="cpu")

        print("Embedding model loaded successfully!")

    def generate_embeddings(self, texts : list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0,384), dtype=np.float32)

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        
        return embeddings
