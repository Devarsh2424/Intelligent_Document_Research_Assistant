from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.rag_pipeline import RAGPipeline

UPLOAD_DIR = Path("documents/uploads")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting application...")
    app.state.rag = RAGPipeline()
    print("Application started successfully!")
    yield


app = FastAPI(
    title="Intelligent Document Research Assistant",
    description=(
        "AI-powered document question answering using RAG, FAISS and Gemini."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

class QuestionRequest(BaseModel):
    question: str
    top_k: int = 3

@app.get("/")
def home():
    return {
        "message": ("Intelligent Document Research " "Assistant API is running."),
        "docs": "/docs",
    }


@app.get("/health")
def health_check():

    return {"status": "healthy"}

# Upload PDF endpoint
@app.post("/upload")
def upload_pdf(
    file: UploadFile = File(...)
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    file_content = file.file.read()

    max_file_size = 20 * 1024 * 1024

    if len(file_content) > max_file_size:
        raise HTTPException(status_code=413, detail="PDF file exceeds the 20 MB limit.")

    if not file_content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF file.")

    original_filename = Path(file.filename).name

    unique_filename = f"{uuid4().hex}_{original_filename}"

    file_path = UPLOAD_DIR / unique_filename

    # saving uploaded pdf
    with open(file_path, "wb") as f:
        f.write(file_content)

    try:
        # Process and index PDF
        result = app.state.rag.ingest_pdf(
            str(file_path)
        )

        return {
            "message": "PDF uploaded and processed successfully.",
            "document": result
        }

    except Exception as e:
        # Remove file if processing fails
        if file_path.exists():
            file_path.unlink()

        raise HTTPException(
            status_code=500, detail=f"Document processing failed: {str(e)}"
        )


@app.post("/ask")
def ask_question(request : QuestionRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if request.top_k < 1 or request.top_k > 10:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 10.")

    try:

        # Calling RAG pipeline
        response = app.state.rag.ask(question=request.question, top_k=request.top_k)

        return response

    except Exception as e:

        raise HTTPException(
            status_code=500, detail=f"Question processing failed: {str(e)}"
        )

@app.get("/documents")
def list_documents():
    try:
        rag = app.state.rag
        documents = rag.search_system.get_documents()

        return {
            "documents": documents,
            "total": len(documents)
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to retrieve documents: {str(e)}"
        )

@app.delete("/documents/{document_hash}")
def delete_document(document_hash : str):
    try:
        rag = app.state.rag
        deleted_document = rag.search_system.delete_document(document_hash)

        if deleted_document is None:
            raise HTTPException(
                    status_code=404,
                    detail="Document not found."
                )

        return {
            "message": "Document deleted successfully.",
            "document": deleted_document
            }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Document deletion failed: {str(e)}"
        )
