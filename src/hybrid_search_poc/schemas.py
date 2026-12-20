from pydantic import BaseModel, Field

class Document(BaseModel):
    doc_id: str
    title: str
    content: str

class RankedHit(BaseModel):
    """Single search engine (BM25 ya Dense Vector) ka ek result."""
    doc_id: str
    score: float
    rank: int = Field(ge=1)

class HybridHit(BaseModel):
    """RRF ke baad final merged result, transparency ke saath."""
    doc_id: str
    title: str
    rrf_score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None



