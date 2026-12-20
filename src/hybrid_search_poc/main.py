from rich.console import Console
from rich.table import Table

from hybrid_search_poc.hybrid_engine import HybridSearchEngine
from hybrid_search_poc.schemas import Document

console = Console()


def main() -> None:
    docs = [
        Document(
            doc_id="DOC-01",
            title="UPI Gateway Error ERR-5042",
            content="Merchant webhook timeout code ERR-5042 occurs when NPCI switch drops ACK packets.",
        ),
        Document(
            doc_id="DOC-02",
            title="Auto-Refund for Deducted Money",
            content="If money is debited from your bank account but the order is not confirmed, refund arrives within 48 hours.",
        ),
        Document(
            doc_id="DOC-03",
            title="KYC Pan Verification Failure ERR-1088",
            content="Code ERR-1088 triggers when PAN name does not match Aadhaar eKYC details.",
        ),
        Document(
            doc_id="DOC-04",
            title="GST Invoice Download Guide",
            content="Download monthly B2B GST tax invoices from the Billing Dashboard under Reports.",
        ),
    ]

    console.print("[bold magenta]Building Hybrid Index (BM25 + Gemini Dense Vectors)...[/bold magenta]")
    engine = HybridSearchEngine(docs)
    console.print("[green]✔ Hybrid Search Engine Ready![/green]\n")

    test_queries = [
        ("Exact Error Code Test", "ERR-5042 fix"),
        ("Pure Meaning Test (Hinglish)", "paise kat gaye par order confirm nahi hua"),
    ]

    for label, query in test_queries:
        bm25_hits, vector_hits, hybrid_hits = engine.search(query, top_k=3)

        table = Table(title=f"{label} | Query: '{query}'")
        table.add_column("Final Rank", justify="center", style="bold cyan")
        table.add_column("Doc ID & Title", style="white")
        table.add_column("BM25 Rank", justify="center", style="yellow")
        table.add_column("Vector Rank", justify="center", style="blue")
        table.add_column("RRF Score", justify="right", style="bold green")

        for idx, hit in enumerate(hybrid_hits, start=1):
            table.add_row(
                f"#{idx}",
                f"{hit.doc_id}: {hit.title}",
                f"#{hit.bm25_rank}" if hit.bm25_rank else "-",
                f"#{hit.vector_rank}" if hit.vector_rank else "-",
                f"{hit.rrf_score:.5f}",
            )

        console.print(table)
        console.print(
            f"[dim]Raw BM25 Top-1: {bm25_hits[0].doc_id if bm25_hits else 'None'} | "
            f"Raw Vector Top-1: {vector_hits[0].doc_id if vector_hits else 'None'}[/dim]\n"
        )

if __name__ == "__main__":
    main()