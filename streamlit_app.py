import requests
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(page_title="DocuMind AI", page_icon="📚", layout="wide")


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "documents" not in st.session_state:
    st.session_state.documents = []

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

DEFAULT_API_URL = "http://127.0.0.1:8000"


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown(
    """
    <style>

    .main {
        padding-top: 1rem;
    }

    .stChatMessage {
        border-radius: 12px;
    }

    div[data-testid="stSidebar"] {
        border-right: 1px solid rgba(128,128,128,0.2);
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("📚 DocuMind AI")

st.markdown("""
    ### Intelligent Document Research Assistant

    Upload your documents and ask questions.
    Get AI-powered answers grounded in your
    documents, with source references.
    """)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("⚙️ Settings")

    api_url = st.text_input("Backend API URL", value=DEFAULT_API_URL).rstrip("/")

    top_k = st.slider("Retrieved context chunks", min_value=1, max_value=10, value=3)

    st.divider()

    st.header("📄 Documents")

    uploaded_file = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"],
        help="Upload a PDF to add it to your knowledge base.",
    )

    if uploaded_file is not None:

        if st.button("🚀 Process Document", use_container_width=True):

            with st.spinner("Uploading and processing document..."):

                try:

                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf",
                        )
                    }

                    response = requests.post(
                        f"{api_url}/upload", files=files, timeout=300
                    )

                    response.raise_for_status()

                    result = response.json()

                    document_info = result["document"]

                    st.session_state.documents.append(document_info)

                    st.success("Document processed successfully!")

                    st.json(document_info)

                except requests.exceptions.ConnectionError:

                    st.error(
                        "Cannot connect to FastAPI. "
                        "Make sure your backend is running."
                    )

                except requests.exceptions.Timeout:

                    st.error("Document processing timed out. " "Try a smaller PDF.")

                except requests.exceptions.HTTPError:

                    try:
                        error_detail = response.json().get("detail", response.text)
                    except Exception:
                        error_detail = response.text

                    st.error(f"Upload failed: {error_detail}")

                except Exception as e:

                    st.error(f"Unexpected error: {str(e)}")

    # Uploaded documents
    if st.session_state.documents:

        st.subheader("Indexed Documents")

        for index, document in enumerate(st.session_state.documents, start=1):

            with st.expander(f"📄 {document['filename']}"):

                st.write(f"Pages: {document['pages']}")

                st.write(f"Chunks: {document['chunks']}")

    else:

        st.info("No documents uploaded yet.")

    st.divider()

    if st.button("🗑️ Clear Chat History", use_container_width=True):

        st.session_state.messages = []

        st.rerun()


# --------------------------------------------------
# CONNECTION STATUS
# --------------------------------------------------

try:

    health_response = requests.get(f"{api_url}/health", timeout=3)

    if health_response.status_code == 200:

        st.success("Backend connected successfully", icon="🟢")

    else:

        st.warning("Backend is responding but unhealthy.")

except requests.exceptions.ConnectionError:

    st.error("Backend disconnected. Start FastAPI first.")

except requests.exceptions.Timeout:

    st.warning("Backend health check timed out.")

st.sidebar.divider()

st.sidebar.subheader("📂 Manage Documents")

try:

    documents_response = requests.get(f"{api_url}/documents", timeout=10)

    if documents_response.status_code == 200:

        documents_data = documents_response.json()

        indexed_documents = documents_data.get("documents", [])

        if not indexed_documents:

            st.sidebar.info("No indexed documents found.")

        else:

            st.sidebar.caption(f"Total documents: {len(indexed_documents)}")

            for document in indexed_documents:

                filename = document["filename"]

                document_hash = document["document_hash"]

                with st.sidebar.expander(filename):

                    st.write(f"Pages: {document['pages']}")

                    st.write(f"Chunks: {document['chunks']}")

                    if st.button(
                        "🗑️ Delete Document",
                        key=f"delete_{document_hash}",
                    ):

                        delete_response = requests.delete(
                            f"{api_url}/documents/{document_hash}",
                            timeout=30,
                        )

                        if delete_response.status_code == 200:

                            st.sidebar.success(f"{filename} deleted successfully!")

                            st.rerun()

                        else:

                            st.sidebar.error(delete_response.text)

    else:

        st.sidebar.warning("Could not retrieve documents.")

except requests.exceptions.RequestException:

    st.sidebar.warning("Backend is unavailable.")


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Show sources for assistant responses
        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander(f"📚 View Sources ({len(sources)})"):

                    for index, source in enumerate(sources, start=1):

                        st.markdown(f"**Source {index}: " f"{source['filename']}**")

                        st.write(f"Page: {source['page']}")

                        st.write(f"Similarity: {source['score']}")

                        st.caption(source["text"])

                        st.divider()


# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------

question = st.chat_input("Ask a question about your documents...")


if question:

    # Display user question
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):

        st.markdown(question)

    # Generate response
    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            try:

                payload = {"question": question, "top_k": top_k}

                response = requests.post(f"{api_url}/ask", json=payload, timeout=180)

                response.raise_for_status()

                result = response.json()

                answer = result["answer"]

                sources = result.get("sources", [])

                st.markdown(answer)

                # Display sources
                if sources:

                    with st.expander(f"📚 View Sources ({len(sources)})"):

                        for index, source in enumerate(sources, start=1):

                            st.markdown(f"**Source {index}: " f"{source['filename']}**")

                            st.write(f"Page: {source['page']}")

                            st.write(f"Similarity: {source['score']}")

                            st.caption(source["text"])

                            st.divider()

                # Save answer to history
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )

            except requests.exceptions.ConnectionError:

                error_message = (
                    "Cannot connect to the backend. "
                    "Please make sure FastAPI is running."
                )

                st.error(error_message)

                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message, "sources": []}
                )

            except requests.exceptions.Timeout:

                error_message = (
                    "The request timed out. "
                    "The document or question may be too large."
                )

                st.error(error_message)

                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message, "sources": []}
                )

            except requests.exceptions.HTTPError:

                try:

                    error_detail = response.json().get("detail", response.text)

                except Exception:

                    error_detail = response.text

                error_message = f"Backend error: {error_detail}"

                st.error(error_message)

                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message, "sources": []}
                )

            except Exception as e:

                error_message = f"Unexpected error: {str(e)}"

                st.error(error_message)

                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message, "sources": []}
                )
