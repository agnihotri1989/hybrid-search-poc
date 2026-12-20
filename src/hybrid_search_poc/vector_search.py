import math
from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import types
from hybrid_search_poc.schemas import Document, RankedHit

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768
client = genai.Client()

def _embed(text: str, task_type: Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]) -> list[float]:
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBEDDING_DIM,
        ),
    )
    return list(response.embeddings[0].values)

def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)

class DenseVectorEngine:
    def __init__(self, docs: list[Document]) -> None:
        self._docs = docs
        # Indexing time par ek baar saare docs ko embed karke memory mein rakh lo
        # isme vector result kuch aisa dikhega
        # {
        # "1": [0.02, -0.15, 0.88, ...],  # 768 numbers
        # "2": [-0.41, 0.09, 0.12, ...],  # 768 numbers
        # }
        self._vectors: dict[str, list[float]] = {
            d.doc_id: _embed(f"{d.title}. {d.content}", task_type="RETRIEVAL_DOCUMENT")
            for d in docs
        }

    def search(self, query: str, top_k: int = 5) -> list[RankedHit]:
        query_vec = _embed(query, task_type="RETRIEVAL_QUERY")

        scored_pairs = [
            (doc_id, _cosine_similarity(query_vec, doc_vec))
            for doc_id, doc_vec in self._vectors.items()
        ]
        scored_pairs.sort(key=lambda item: item[1], reverse=True)

        return [
            RankedHit(doc_id=doc_id, score=round(score, 4), rank=idx)
            for idx, (doc_id, score) in enumerate(scored_pairs[:top_k], start=1)
        ]


