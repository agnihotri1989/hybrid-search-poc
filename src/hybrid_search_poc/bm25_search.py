import re
from rank_bm25 import BM25Okapi
from hybrid_search_poc.schemas import Document, RankedHit



def tokenize(text: str) -> list[str]:
    """Text ko lowercase tokens mein todta hai aur codes (jaise err-5042) ko safe rakhta hai."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


class BM25SearchEngine:
    # yahan indexing banegi
    # docs jaise ki [Document(doc_id="doc-1", title="Python Basics", content="Learn Python programming."),
    # Document(doc_id="doc-2", title="Advanced Python", content="Deep dive]
    def __init__(self, docs: list[Document]) -> None:
        self._docs = docs
        corpus = [tokenize(f"{d.title} {d.content}") for d in docs]
        # yahan
        self._bm25 = BM25Okapi(corpus)
     # yahan searching hogi
    def search(self, query: str, top_k: int = 5) -> list[RankedHit]:
        query_tokens = tokenize(query)
        # isme har document ko query ke against score diya jayega
        # isme raw_scores = self._bm25.get_scores(query_tokens)
        raw_scores = self._bm25.get_scores(query_tokens)

        # Sirf wohi docs rakho jahan kam se kam 1 keyword match hua ho (score > 0)
        scored_pairs = [
            (self._docs[i].doc_id, float(score))
            for i, score in enumerate(raw_scores)
            if score > 0.0
        ]
        # yahan item[1] ka matlab hain scored_pairs = [("doc-1", 2.4512)] aur item[1] = 2.4512, yani score ko descending order mein sort karna
        scored_pairs.sort(key=lambda item: item[1], reverse=True)

        return [
            RankedHit(doc_id=doc_id, score=round(score, 4), rank=idx)
            for idx, (doc_id, score) in enumerate(scored_pairs[:top_k], start=1)
        ]


