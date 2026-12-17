import os
import io
from typing import List, Dict

import numpy as np
import streamlit as st
from groq import Groq
from sentence_transformers import SentenceTransformer
import faiss
from pypdf import PdfReader
from docx import Document


# ------------------------- App configuration -------------------------
st.set_page_config(
    page_title="Document RAG Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Document RAG Assistant")
st.write(
    "Upload a PDF, DOCX, or TXT file, then ask questions. "
    "Answers are generated from the content retrieved from your document."
)

# Streamlit Cloud: add GROQ_API_KEY under App -> Settings -> Secrets.
# Local development: set GROQ_API_KEY as an environment variable.
groq_api_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))

# ------------------------- RAG helper functions -------------------------
@st.cache_resource
def load_embedding_model():
    """Load the embedding model once and reuse it across Streamlit reruns."""
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def extract_document(uploaded_file) -> List[Dict]:
    """Extract text and page metadata from PDF, DOCX, or TXT."""
    file_name = uploaded_file.name
    extension = file_name.lower().rsplit(".", 1)[-1]

    if extension == "pdf":
        pdf = PdfReader(io.BytesIO(uploaded_file.getvalue()))
        pages = []
        for page_number, page in enumerate(pdf.pages, start=1):
            pages.append({
                "text": page.extract_text() or "",
                "page": page_number,
            })
        return pages

    if extension == "docx":
        document = Document(io.BytesIO(uploaded_file.getvalue()))
        text = "\n".join(
            paragraph.text for paragraph in document.paragraphs
            if paragraph.text.strip()
        )
        return [{"text": text, "page": 1}]

    if extension == "txt":
        text = uploaded_file.getvalue().decode("utf-8", errors="ignore")
        return [{"text": text, "page": 1}]

    raise ValueError("Unsupported file format. Upload PDF, DOCX, or TXT.")


def split_into_chunks(
    pages: List[Dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> List[Dict]:
    """Split document text into overlapping chunks and preserve page numbers."""
    chunks = []

    for page in pages:
        text = " ".join(page["text"].split())
        if not text:
            continue

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "text": chunk_text,
                    "page": page["page"],
                })

            if end == len(text):
                break

            start = end - chunk_overlap

    return chunks


def create_vector_index(chunks: List[Dict], embedding_model):
    """Create normalized embeddings and a FAISS cosine-similarity index."""
    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def retrieve_relevant_chunks(
    question: str,
    chunks: List[Dict],
    index,
    embedding_model,
    top_k: int = 4,
) -> List[Dict]:
    """Retrieve the top-k chunks most similar to the user's question."""
    question_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    number_to_retrieve = min(top_k, len(chunks))
    scores, indices = index.search(question_embedding, number_to_retrieve)

    results = []
    for score, chunk_index in zip(scores[0], indices[0]):
        if chunk_index >= 0:
            result = dict(chunks[int(chunk_index)])
            result["score"] = float(score)
            results.append(result)

    return results


def generate_answer(
    question: str,
    retrieved_chunks: List[Dict],
    client: Groq,
) -> str:
    """Generate an answer grounded only in retrieved document context."""
    context_parts = []

    for i, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(
            f"[Source {i} | Page {chunk['page']}]\n{chunk['text']}"
        )

    context = "\n\n".join(context_parts)

    system_prompt = """
You are a careful document question-answering assistant.

Rules:
1. Answer using only the supplied document context.
2. Do not use outside knowledge to fill missing information.
3. If the answer is not present in the context, clearly say:
   "I could not find this information in the uploaded document."
4. Do not invent facts, quotations, page numbers, or references.
5. Keep the answer clear, useful, and appropriately detailed.
6. Cite supporting context using [Source 1], [Source 2], etc.
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0.1,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"DOCUMENT CONTEXT:\n{context}\n\n"
                    f"USER QUESTION:\n{question}"
                ),
            },
        ],
    )

    return response.choices[0].message.content or "No answer was generated."


# ------------------------- Streamlit interface -------------------------
with st.sidebar:
    st.header("Settings")
    top_k = st.slider(
        "Number of retrieved chunks",
        min_value=2,
        max_value=8,
        value=4,
    )
    st.caption(
        "A higher value provides more context, but may also include less relevant text."
    )

if not groq_api_key:
    st.warning(
        "Groq API key not found. Add GROQ_API_KEY in Streamlit Cloud Secrets "
        "or set it as an environment variable when running locally."
    )

uploaded_file = st.file_uploader(
    "Choose a document",
    type=["pdf", "docx", "txt"],
    help="Supported formats: PDF, DOCX, and TXT.",
)

# Keep the indexed document in session state between Streamlit reruns.
if "document_signature" not in st.session_state:
    st.session_state.document_signature = None
if "chunks" not in st.session_state:
    st.session_state.chunks = None
if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    signature = (uploaded_file.name, len(file_bytes), hash(file_bytes))

    if signature != st.session_state.document_signature:
        try:
            with st.spinner("Reading and indexing your document. This may take a moment..."):
                extracted_pages = extract_document(uploaded_file)
                new_chunks = split_into_chunks(extracted_pages)

                if not new_chunks:
                    raise ValueError(
                        "No readable text was found. If this is a scanned PDF, "
                        "you need OCR before uploading it."
                    )

                model = load_embedding_model()
                new_index = create_vector_index(new_chunks, model)

                st.session_state.chunks = new_chunks
                st.session_state.faiss_index = new_index
                st.session_state.document_signature = signature
                st.session_state.chat_history = []

            st.success(
                f"Document indexed successfully: {uploaded_file.name} "
                f"({len(new_chunks)} text chunks)"
            )
        except Exception as error:
            st.error(f"Could not process the document: {error}")

if st.session_state.chunks:
    st.divider()
    st.subheader(f"Ask questions about: {uploaded_file.name}")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("For example: What is the main objective of this document?")

    if question:
        st.session_state.chat_history.append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if not groq_api_key:
                st.error("Please configure your Groq API key first.")
            else:
                try:
                    with st.spinner("Finding relevant information and generating an answer..."):
                        embedding_model = load_embedding_model()
                        relevant_chunks = retrieve_relevant_chunks(
                            question=question,
                            chunks=st.session_state.chunks,
                            index=st.session_state.faiss_index,
                            embedding_model=embedding_model,
                            top_k=top_k,
                        )

                        groq_client = Groq(api_key=groq_api_key)
                        answer = generate_answer(
                            question=question,
                            retrieved_chunks=relevant_chunks,
                            client=groq_client,
                        )

                    st.markdown(answer)

                    with st.expander("View retrieved sources"):
                        for number, chunk in enumerate(relevant_chunks, start=1):
                            st.markdown(
                                f"**Source {number} — Page {chunk['page']}** "
                                f"(similarity: {chunk['score']:.3f})"
                            )
                            st.write(chunk["text"])
                            st.divider()

                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": answer}
                    )
                except Exception as error:
                    st.error(f"An error occurred: {error}")
else:
    st.info("Upload a document to create its searchable knowledge base.")

st.caption(
    "Note: This starter version processes one document per session. "
    "Scanned PDFs require OCR. Similarity scores are retrieval signals, "
    "not measures of answer accuracy."
)
