import json
from pathlib import Path
import faiss
import numpy as np
from logger import logger

class VectorStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.index = None
        self.documents = []

    def build(self, texts, metadata, embeddings):
        vectors = np.asarray(embeddings, dtype="float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.documents = [{"text": text, "metadata": meta} for text, meta in zip(texts, metadata)]
        self.save()
        logger.info("Vector index built", extra={"event": "vector_index_built", "data": {"documents": len(texts)}})

    def search(self, embedding, top_k=5):
        query = np.asarray([embedding], dtype="float32")
        scores, indices = self.index.search(query, min(top_k, len(self.documents)))
        results = []
        for score, index in zip(scores[0], indices[0]):
            if index >= 0:
                item = self.documents[index].copy()
                item["score"] = float(score)
                results.append(item)
        return results

    def save(self):
        faiss.write_index(self.index, str(self.directory / "index.faiss"))
        with open(self.directory / "documents.json", "w", encoding="utf-8") as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)

    def load(self):
        self.index = faiss.read_index(str(self.directory / "index.faiss"))
        with open(self.directory / "documents.json", "r", encoding="utf-8") as f:
            self.documents = json.load(f)
        logger.info("Vector index loaded", extra={"event": "vector_index_loaded", "data": {"documents": len(self.documents)}})