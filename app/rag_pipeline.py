from app.retrieval import DocumentSearch
from app.llm_service import LLMService

class RAGPipeline:
    def __init__(self):
        print("Initializing RAG pipeline...")
        self.search_system = DocumentSearch()
        self.llm_service = LLMService()
        print("RAG pipeline initialized successfully!")

    def ingest_pdf(self, pdf_path : str):
        return self.search_system.ingest_pdf(pdf_path)

    def ask(self, question : str, top_k : int = 3):
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        print("\nSearching documents...")

        # Step 1: Retrieve relevant chunks
        search_results = self.search_system.search(query=question, top_k=top_k)

        if not search_results:
            return {
                "question": question,
                "answer": (
                    "I couldn't find relevant information " "in the provided documents."
                ),
                "sources": [],
            }

        # Step 2: Preparing context for gemini
        context_parts = []

        for result in search_results:
            context = f"""
                        Source: {result['source']}
                        Page: {result['page']}

                        Content:
                        {result['text']}
                        """

            context_parts.append(context)

        context_text = "\n\n".join(context_parts)

        print("Context prepared.")
        print("Generating AI answer...")

        # Step 3: Generate answer using Gemini
        answer = self.llm_service.generate_answer(
            question=question, context=context_text
        )

        # Step 4: Prepare source information
        sources = []

        for result in search_results:
            source = {
                "filename": result["source"],
                "page": result["page"],
                "chunk_id": result["chunk_id"],
                "score": round(result["score"], 4),
                "text": result["text"],
            }

            sources.append(source)

        # Step 5: Return structured response
        return {"question": question, "answer": answer, "sources": sources}
