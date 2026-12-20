from bm25_search import BM25SearchEngine
from hybrid_search_poc.schemas import Document, HybridHit, RankedHit
from hybrid_search_poc.vector_search import DenseVectorEngine

def reciprocal_rank_fusion(
    bm25_hits: list[RankedHit],
    vector_hits: list[RankedHit],
    docs_by_id: dict[str, Document],
    k: int = 60,
    top_k: int = 3,
) -> list[HybridHit]:
    """
    RRF Formula: score(d) = sum( 1 / (k + rank) )
    Alag-alag score scales ki tension khatam — sirf rank matter karta hai!
    """
    rrf_scores: dict[str, float] = {}
    bm25_ranks: dict[str, int] = {}
    vector_ranks: dict[str, int] = {}

    for hit in bm25_hits:
        rrf_scores[hit.doc_id] = rrf_scores.get(hit.doc_id, 0.0) + (1.0 / (k + hit.rank))
        bm25_ranks[hit.doc_id] = hit.rank

    for hit in vector_hits:
        rrf_scores[hit.doc_id] = rrf_scores.get(hit.doc_id, 0.0) + (1.0 / (k + hit.rank))
        vector_ranks[hit.doc_id] = hit.rank

    sorted_ids = sorted(rrf_scores, key=lambda doc_id: rrf_scores[doc_id], reverse=True)

    return [
        HybridHit(
            doc_id=doc_id,
            title=docs_by_id[doc_id].title,
            rrf_score=round(rrf_scores[doc_id], 5),
            bm25_rank=bm25_ranks.get(doc_id),
            vector_rank=vector_ranks.get(doc_id),
        )
        for doc_id in sorted_ids[:top_k]
    ]

class HybridSearchEngine:
    def __init__(self, docs: list[Document]) -> None:
        self._docs_by_id = {d.doc_id: d for d in docs}
        self._bm25 = BM25SearchEngine(docs)
        self._vector = DenseVectorEngine(docs)

    def search(self, query: str, top_k: int = 3) -> tuple[list[RankedHit], list[RankedHit], list[HybridHit]]:
        bm25_hits = self._bm25.search(query, top_k=5)
        vector_hits = self._vector.search(query, top_k=5)
        hybrid_hits = reciprocal_rank_fusion(bm25_hits, vector_hits, self._docs_by_id, top_k=top_k)
        return bm25_hits[:top_k], vector_hits[:top_k], hybrid_hits