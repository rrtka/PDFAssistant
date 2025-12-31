import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import pickle
import faiss
import streamlit as st
import ollama
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ================= CONFIG =================
INDEX_DIR = "faiss_index"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 4
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "qwen2.5:0.5b"
# =========================================

st.set_page_config(
    page_title="PDFAssistant",
    page_icon="📄",
    layout="centered"
)

# ================= STYLES =================
st.markdown("""
<style>
.chat-user {
    background: linear-gradient(135deg, #4f46e5, #6366f1);
    color: white;
    padding: 12px 16px;
    border-radius: 16px;
    margin: 8px 0 8px auto;
    max-width: 80%;
}
.chat-ai {
    background-color: var(--secondary-background-color);
    padding: 12px 16px;
    border-radius: 16px;
    margin: 8px 0;
    max-width: 80%;
}
.source {
    font-size: 12px;
    opacity: 0.7;
}
</style>
""", unsafe_allow_html=True)

# ================= HEADER =================
st.markdown("## 📄 PDFAssistant")
st.caption("Upload PDFs → Index → Chat with sources")

os.makedirs(INDEX_DIR, exist_ok=True)

# ================= HELPERS =================
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(EMBED_MODEL)


def build_index_from_pdfs(uploaded_files):
    model = load_embedding_model()
    all_chunks = []

    for file in uploaded_files:
        reader = PdfReader(file)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if not text:
                continue

            for chunk in chunk_text(text):
                all_chunks.append({
                    "text": chunk,
                    "source": file.name,
                    "page": page_num
                })

    if not all_chunks:
        return None, None

    embeddings = model.encode(
        [c["text"] for c in all_chunks],
        convert_to_numpy=True,
        show_progress_bar=True
    )

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, f"{INDEX_DIR}/index.faiss")
    with open(f"{INDEX_DIR}/chunks.pkl", "wb") as f:
        pickle.dump(all_chunks, f)

    return index, all_chunks


def load_existing_index():
    index = faiss.read_index(f"{INDEX_DIR}/index.faiss")
    with open(f"{INDEX_DIR}/chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


def retrieve_context(query, index, chunks):
    model = load_embedding_model()
    q_emb = model.encode([query], convert_to_numpy=True)
    _, ids = index.search(q_emb, TOP_K)

    results = [chunks[i] for i in ids[0]]

    context = "\n\n".join(
        f"[{r['source']} | page {r['page']}]\n{r['text']}"
        for r in results
    )

    sources = sorted(
        {f"{r['source']} (page {r['page']})" for r in results}
    )

    return context, sources


# ================= SIDEBAR =================
with st.sidebar:
    st.markdown("### 📤 Upload PDFs")
    uploaded_files = st.file_uploader(
        "PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("🚀 Build Index", use_container_width=True):
        if uploaded_files:
            with st.spinner("Indexing PDFs..."):
                index, chunks = build_index_from_pdfs(uploaded_files)
                if index:
                    st.session_state.index = index
                    st.session_state.chunks = chunks
                    st.session_state.chat = []
                    st.success("✅ Index built successfully")
                else:
                    st.error("❌ No readable text found")
        else:
            st.warning("Upload PDFs first")

    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.chat = []

# ================= SESSION STATE =================
if "index" not in st.session_state:
    st.session_state.index = None
    st.session_state.chunks = None
    st.session_state.chat = []

# ================= LOAD EXISTING INDEX =================
if st.session_state.index is None:
    try:
        st.session_state.index, st.session_state.chunks = load_existing_index()
        st.info("📂 Loaded existing index")
    except:
        st.warning("⬅️ Upload PDFs to begin")

# ================= CHAT =================
if st.session_state.index:

    for role, msg in st.session_state.chat:
        css = "chat-user" if role == "user" else "chat-ai"
        st.markdown(f"<div class='{css}'>{msg}</div>", unsafe_allow_html=True)

    with st.form("chat_form", clear_on_submit=True):
        query = st.text_input("Ask a question", placeholder="Ask about your PDFs…")
        send = st.form_submit_button("Send")

    if send and query:
        st.session_state.chat.append(("user", query))

        context, sources = retrieve_context(
            query,
            st.session_state.index,
            st.session_state.chunks
        )

        prompt = f"""
You are a document question-answering assistant.

Rules:
- Use ONLY the provided context
- Be concise and factual
- If not found, say: "Not found in the document"

Context:
{context}

Question:
{query}
"""

        answer = ""
        placeholder = st.empty()

        response = ollama.chat(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            stream=True
        )

        for chunk in response:
            answer += chunk["message"]["content"]
            placeholder.markdown(
                f"<div class='chat-ai'>{answer}</div>",
                unsafe_allow_html=True
            )

        if sources:
            answer += "\n\n**Sources:**\n" + "\n".join(
                f"- {s}" for s in sources
            )

        st.session_state.chat.append(("assistant", answer))
