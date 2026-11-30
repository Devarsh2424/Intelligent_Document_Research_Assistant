from pathlib import Path
import hashlib
from app.pdf_loader import extract_text_from_pdf
from app.chunking import chunk_text
from app.embedding_service import EmbeddingService
from app.vector_store import FAISSVectorStore


class DocumentSearch:
    def __init__(self):
        print("Initializing document search system...")

        self.embedding_service = EmbeddingService()

        self.vector_store = FAISSVectorStore(dimension=384)

        # Load previously saved vectors and metadata
        self.vector_store.load(directory="vector_store")

        print("Document search system ready!")

    def ingest_pdf(self, pdf_path: str):
        print(f"\nProcessing PDF: {pdf_path}")

        # calculating document fingerprint
        with open(pdf_path, "rb") as file:
            file_bytes = file.read()

        document_hash = hashlib.sha256(file_bytes).hexdigest()

        # Checking whether document already exists
        existing_document = self.vector_store.find_document_by_hash(
            document_hash
        )

        if existing_document:
            print(f"Duplicate document detected: {existing_document}")

            return {
                "filename": Path(pdf_path).name,
                "duplicate": True,
                "message": "This document has already been indexed.",
            }

        # Step 1: Extract text from PDF
        pages = extract_text_from_pdf(pdf_path)

        if not pages:
            raise ValueError("No readable text found in the PDF.")

        print(f"Extracted {len(pages)} pages.")

        # Step 2: Split extracted text into chunks
        chunks = chunk_text(pages, chunk_size=500, overlap=100)

        if not chunks:
            raise ValueError("No text chunks were generated.")

        print(f"Created {len(chunks)} chunks.")

        # Step 3: Extract text from chunks
        chunk_texts = [chunk["text"] for chunk in chunks]

        # Step 4: Generate embeddings
        embeddings = self.embedding_service.generate_embeddings(chunk_texts)

        print("Embeddings generated.")

        # Step 5: Store chunks and embeddings in FAISS
        source_name = Path(pdf_path).name

        documents = []

        for chunk in chunks:
            document = {
                "chunk_id": chunk["chunk_id"],
                "page": chunk["page"],
                "text": chunk["text"],
                "source": source_name,
                "document_hash": document_hash
            }

            documents.append(document)

        self.vector_store.add_documents(documents, embeddings)

        # Automatically save database
        self.vector_store.save(directory="vector_store")

        print("PDF successfully indexed and saved!")

        return {"filename": source_name, "pages": len(pages), "chunks": len(chunks)}

    def search(self, query: str, top_k : int = 3):
        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        # Step 1: Convert user question into embedding
        query_embedding = self.embedding_service.generate_embeddings([query])

        # Step 2: Search FAISS
        results = self.vector_store.search(query_embedding, top_k=top_k)

        return results

    def get_documents(self):
        return self.vector_store.get_documents()

    def delete_document(self, document_hash : str):
        # Finding the document before deleting
        documents = self.vector_store.get_documents()

        target_document = None

        for document in documents:
            if document["document_hash"] == document_hash:
                target_document = document
                break

        if target_document is None:
            return None

        # Remove document from vector database
        deleted = self.vector_store.delete_document(document_hash)

        if not deleted:
            return None

        # Remove original PDF from uploads folder
        upload_directory = Path("documents/uploads")

        for pdf_path in upload_directory.glob("*.pdf"):
            if pdf_path.name == target_document["filename"]:
                pdf_path.unlink()
                break
            
        return target_document