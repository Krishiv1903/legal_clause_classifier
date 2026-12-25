
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from pipeline import ClauseClassificationPipeline


pipeline: ClauseClassificationPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline

    # Initialize the model and retrieval components once.
    pipeline = ClauseClassificationPipeline()
    yield
    pipeline = None


app = FastAPI(
    title="Legal Clause Classification API",
    version="1.0.0",
    lifespan=lifespan,
)


class Clause(BaseModel):
    id: str
    text: str


class ClassificationRequest(BaseModel):
    document_id: str | None = None
    title: str | None = None
    clauses: list[Clause]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/classification/analyze")
async def classify_document(document: ClassificationRequest):
    if not document.clauses:
        raise HTTPException(
            status_code=400,
            detail="No clauses provided.",
        )

    try:
        clauses = [
            {"id": clause.id, "text": clause.text}
            for clause in document.clauses
            if clause.text.strip()
        ]

        if pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="Classification pipeline is not initialized."
            )

        results = await pipeline.classify_clauses(clauses)

        return {
            "document_id": document.document_id,
            "title": document.title,
            "clauses": results,
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Classification failed: {str(e)}",
        )
