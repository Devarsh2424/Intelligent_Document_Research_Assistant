import pymupdf
import tempfile

from pathlib import Path

from app.rag_pipeline import RAGPipeline


def create_sample_pdf(pdf_path):

    document = pymupdf.open()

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

        Refunds are processed after the returned
        product has been inspected.
        """,
        fontsize=12,
    )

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

    document.save(str(pdf_path))

    document.close()


def main():

    print("Creating sample PDF...")

    with tempfile.TemporaryDirectory() as temp_dir:

        pdf_path = Path(temp_dir) / "sample.pdf"

        create_sample_pdf(pdf_path)

        # Initialize complete RAG pipeline
        rag = RAGPipeline()

        # Index PDF
        ingestion_result = rag.ingest_pdf(str(pdf_path))

        print("\nDocument ingestion:")
        print(ingestion_result)

        # Ask question
        question = "How can I get my money back " "and how long do I have?"

        print("\nQuestion:")
        print(question)

        response = rag.ask(question, top_k=3)

        # Display answer
        print("\n" + "=" * 60)
        print("AI ANSWER")
        print("=" * 60)

        print(response["answer"])

        # Display sources
        print("\n" + "=" * 60)
        print("SOURCES")
        print("=" * 60)

        for source in response["sources"]:

            print(f"\nFile: {source['filename']}")

            print(f"Page: {source['page']}")

            print(f"Similarity: {source['score']}")

            print(f"Retrieved text: {source['text'][:200]}")

        # Basic validation
        assert response["answer"]

        assert len(response["sources"]) > 0

        assert any(source["page"] == 1 for source in response["sources"])

        print("\nRAG integration test passed!")


if __name__ == "__main__":
    main()
