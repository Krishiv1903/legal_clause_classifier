from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL
from logger import logger

class Embedder:
    def __init__(self):
        logger.info("Loading embedding model", extra={"event": "embedding_model_load", "data": {"model": EMBEDDING_MODEL}})
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Embedding model loaded", extra={"event": "embedding_model_ready"})

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)