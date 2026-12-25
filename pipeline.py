import json
from pathlib import Path
from config import INPUT_FILE, OUTPUT_FILE, ONTOLOGY_FILE, VECTOR_DIR, DATASET_VECTOR_DIR, GRAPH_FILE, TOP_K_LEGAL, TOP_K_CATEGORIES
from embeddings.embedder import Embedder
from embeddings.vector_store import VectorStore
from graph.graph_builder import build_graph, load_graph
from graph.graph_retriever import GraphRetriever
from datasets.loader import DatasetLoader
import asyncio
from ml.trainer import ModelTrainer
from ml.classifier import LocalClassifier
from llm.router import HybridLLMRouter
from config import ML_MODEL_FILE, MAX_CONCURRENT_LLM_CALLS
from logger import logger

class ClauseClassificationPipeline:
    def __init__(self):
        self.embedder = Embedder()
        self.legal_vector_store = VectorStore(VECTOR_DIR)
        self.dataset_vector_store = VectorStore(DATASET_VECTOR_DIR)
        self.categories = self._load_categories()
        self._initialize_knowledge()
        self._initialize_ml_classifier()
        self.graph_retriever = GraphRetriever(self.graph)
        self.llm_router = HybridLLMRouter()

    def _load_categories(self):
        with open(ONTOLOGY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)["categories"]

    def _initialize_knowledge(self):
        self._initialize_legal_knowledge()
        self._initialize_dataset_knowledge()

    def _initialize_legal_knowledge(self):
        if not Path(GRAPH_FILE).exists():
            self.graph = build_graph()
            self._build_legal_vector_index()
        else:
            self.graph = load_graph()
            index_file = Path(VECTOR_DIR) / "index.faiss"
            documents_file = Path(VECTOR_DIR) / "documents.json"

            if not index_file.exists() or not documents_file.exists() or index_file.stat().st_size == 0 or documents_file.stat().st_size == 0:
                self._build_legal_vector_index()
            else:
                self.legal_vector_store.load()

    def _initialize_ml_classifier(self):
        if not Path(ML_MODEL_FILE).exists():
            logger.info(
                "Local ML model not found. Training model.",
                extra={"event": "ml_model_training_required"}
            )
            ModelTrainer().train()

        self.ml_classifier = LocalClassifier()

    def _initialize_dataset_knowledge(self):
        index_file = Path(DATASET_VECTOR_DIR) / "index.faiss"
        documents_file = Path(DATASET_VECTOR_DIR) / "documents.json"

        if not index_file.exists() or not documents_file.exists() or index_file.stat().st_size == 0 or documents_file.stat().st_size == 0:
            self._build_dataset_vector_index()
        else:
            self.dataset_vector_store.load()

    def _build_legal_vector_index(self):
        texts = []
        metadata = []
        for node_id, data in self.graph.nodes(data=True):
            if data.get("type") != "legal_chunk":
                continue
            texts.append(data["text"])
            metadata.append({
                "node_id": node_id,
                "document": data.get("document"),
                "page": data.get("page")
            })
        if not texts:
            logger.warning("No legal chunks found", extra={"event": "legal_index_empty"})
            return
        embeddings = self.embedder.encode(texts)
        self.legal_vector_store.build(texts, metadata, embeddings)

    def _build_dataset_vector_index(self):
        loader = DatasetLoader()
        examples = loader.load_all()

        if not examples:
            logger.warning(
                "No dataset examples found",
                extra={"event": "dataset_index_empty"}
            )
            return

        texts = [item["text"] for item in examples]

        metadata = [
            {
                "dataset": item.get("dataset"),
                "dataset_categories": item.get("dataset_categories", []),
                "dataset_label": item.get("dataset_label"),
                "fairness_label": item.get("fairness_label"),
                "is_unfair": item.get("is_unfair"),
                "source_file": item.get("source_file"),
                "segment_id": item.get("segment_id")
            }
            for item in examples
        ]

        logger.info(
            "Generating dataset embeddings",
            extra={
                "event": "dataset_embedding_start",
                "data": {"examples": len(texts)}
            }
        )

        embeddings = self.embedder.encode(texts)

        self.dataset_vector_store.build(
            texts,
            metadata,
            embeddings
        )

        logger.info(
            "Dataset vector index built",
            extra={
                "event": "dataset_index_built",
                "data": {
                    "examples": len(examples),
                    "dimension": embeddings.shape[1]
                }
            }
        )

    def _load_input(self):
        with open(INPUT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [{"id": clause["id"], "text": clause["text"]} for clause in data.get("clauses", [])]

    def run(self):
        return asyncio.run(self._run_async())

    async def _run_async(self):
        clauses = self._load_input()

        logger.info(
            "Classification pipeline started",
            extra={
                "event": "pipeline_start",
                "data": {"clauses": len(clauses)}
            }
        )

        if not clauses:
            logger.warning("No input clauses found", extra={"event": "empty_input"})
            return []

        # Generate all clause embeddings in one batch.
        embeddings = self.embedder.encode([
            clause["text"] for clause in clauses
        ])

        semaphore = asyncio.Semaphore(MAX_CONCURRENT_LLM_CALLS)

        async def process_clause(clause, embedding):
            clause_id = clause["id"]
            text = clause["text"]

            logger.info(
                "Processing clause",
                extra={
                    "event": "clause_start",
                    "data": {"id": clause_id}
                }
            )

            # Retrieve dataset and legal context.
            dataset_context = self.dataset_vector_store.search(embedding, TOP_K_CATEGORIES)

            legal_context = self.legal_vector_store.search(embedding, TOP_K_LEGAL)

            graph_context = self.graph_retriever.retrieve(legal_context)

            # First attempt local ML classification.
            local_result = self.ml_classifier.predict(clause["text"])
            logger.info(
                "Local ML prediction",
                extra={
                    "event": "local_ml_prediction",
                    "data": {
                        "clause_id": clause["id"],
                        "category": local_result.get("category"),
                        "confidence": local_result.get("confidence"),
                        "margin": local_result.get("margin"),
                        "accepted": bool(local_result.get("accepted", False))
                    }
                }
            )

            if local_result["accepted"]:
                classification = local_result
                method = "local_ml"
                provider = "local"

                logger.info(
                    "Clause classified locally",
                    extra={
                        "event": "local_classification_accepted",
                        "data": {"id": clause_id}
                    }
                )
            else:
                # Send only uncertain clauses to an LLM.
                async with semaphore:
                    classification = await asyncio.to_thread(
                        self.llm_router.classify,
                        text,
                        self.categories,
                        dataset_context,
                        graph_context
                    )

                method = "llm"
                provider = classification.pop("provider", "unknown")

            return {
                "id": clause_id,
                "clause": text,
                "category": classification["category"],
                "confidence": classification["confidence"],
                "reason": classification["reason"],
                "classification_method": method,
                "provider": provider
            }

        tasks = [
            process_clause(clause, embedding)
            for clause, embedding in zip(clauses, embeddings)
        ]

        output = await asyncio.gather(*tasks)

        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=4)

        local_count = sum(
            1 for item in output
            if item["classification_method"] == "local_ml"
        )

        llm_count = len(output) - local_count

        logger.info(
            "Classification pipeline completed",
            extra={
                "event": "pipeline_complete",
                "data": {
                    "output": str(OUTPUT_FILE),
                    "clauses": len(output),
                    "local_classifications": local_count,
                    "llm_classifications": llm_count
                }
            }
        )

        return output

    
    async def classify_clauses(self, clauses: list[dict]) -> list[dict]:
        """
        Classify clauses received directly from an API request.
        Uses the same ML-first and LLM-fallback workflow.
        """

        if not clauses:
            return []

        # Generate embeddings for all clauses in one batch.
        embeddings = self.embedder.encode([
            clause["text"] for clause in clauses
        ])

        semaphore = asyncio.Semaphore(MAX_CONCURRENT_LLM_CALLS)

        async def process_clause(clause, embedding):
            clause_id = clause["id"]
            text = clause["text"]

            logger.info(
                "Processing API clause",
                extra={
                    "event": "api_clause_start",
                    "data": {"id": clause_id}
                }
            )

            # Retrieve dataset and legal context.
            dataset_context = self.dataset_vector_store.search(
                embedding, TOP_K_CATEGORIES
            )

            legal_context = self.legal_vector_store.search(
                embedding, TOP_K_LEGAL
            )

            graph_context = self.graph_retriever.retrieve(legal_context)

            # First attempt local ML classification.
            local_result = self.ml_classifier.predict(text)

            if local_result["accepted"]:
                classification = local_result
                method = "local_ml"
                provider = "local"

            else:
                # Send uncertain predictions to the LLM.
                async with semaphore:
                    classification = await asyncio.to_thread(
                        self.llm_router.classify,
                        text,
                        self.categories,
                        dataset_context,
                        graph_context
                    )

                method = "llm"
                provider = classification.pop("provider", "unknown")

            return {
                "id": clause_id,
                "clause": text,
                "category": classification["category"],
                "confidence": classification["confidence"],
                "reason": classification["reason"],
                "classification_method": method,
                "provider": provider
            }

        tasks = [
            process_clause(clause, embedding)
            for clause, embedding in zip(clauses, embeddings)
        ]

        results = await asyncio.gather(*tasks)

        return results
