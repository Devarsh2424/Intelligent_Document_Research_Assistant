import pymupdf
import tempfile
from pathlib import Path

from app.retrieval import DocumentSearch


def create_sample_pdf(pdf_path):

    # Create a brand-new PDF in memory
    document = pymupdf.open()

    # Page 1
    page1 = document.new_page()

    page1.insert_text(
        (50, 50),
        """
        Refund Policy

        Customers can request a refund within
        thirty days of purchasing a product.

        To request a refund, customers must
        contact customer support and provide
        their order number.

        Refunds are processed after the
        returned product has been inspected.
        """,
        fontsize=12,
    )

    # Page 2
    page2 = document.new_page()

    page2.insert_text(
        (50, 50),
        """
        Python Programming

        Python is a programming language
        commonly used for artificial intelligence,
        machine learning, automation and backend
        development.

        Python developers use libraries such as
        NumPy, Pandas, FastAPI and TensorFlow.
        """,
        fontsize=12,
    )

    # Save the PDF to disk
    document.save(str(pdf_path))

    document.close()


def main():

    print("Creating sample PDF...")

    # Temporary directory instead of a pre-created empty PDF
    with tempfile.TemporaryDirectory() as temp_dir:

        pdf_path = Path(temp_dir) / "sample.pdf"

        create_sample_pdf(pdf_path)

        print("Sample PDF created.")

        # Initialize search system
        search_system = DocumentSearch()

        # Ingest PDF
        ingestion_result = search_system.ingest_pdf(str(pdf_path))

        print("\nIngestion Result:")
        print(ingestion_result)

        # Semantic search
        query = "How can I get my money back?"

        print(f"\nQuestion: {query}")

        results = search_system.search(query, top_k=3)

        print("\nSearch Results:")

        for result in results:

            print("-" * 60)

            print("Score:", round(result["score"], 4))
            print("Source:", result["source"])
            print("Page:", result["page"])
            print("Text:")
            print(result["text"])

        # Validation
        assert len(results) > 0

        assert any(
            "refund" in result["text"].lower()
            or "customer support" in result["text"].lower()
            for result in results
        )

        assert results[0]["page"] == 1

        print("\nSemantic retrieval test passed!")


if __name__ == "__main__":
    main()
