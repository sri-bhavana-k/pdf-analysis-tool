import os
import io
import streamlit as st
from dotenv import load_dotenv
from transformers import pipeline
import torch
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from utils import extract_text_from_pdf, smart_chunk

# ---------- Config ----------
load_dotenv()
st.set_page_config(page_title="AI PDF Analysis & Q&A", layout="wide")

@st.cache_resource(show_spinner=False)
def get_models():
    device = 0 if torch.cuda.is_available() else -1
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device='cuda' if device==0 else 'cpu')
    qa = pipeline("question-answering", model="deepset/roberta-base-squad2", device=device)
    summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6", device=device)
    return embedder, qa, summarizer

embedder, qa_model, summarizer = get_models()

# ---------- UI ----------
st.title("📄 AI-Based PDF Analysis & Q&A")
st.caption("Summarize PDFs and ask contextual questions. No API keys required.")

with st.sidebar:
    st.header("⚙️ Settings")
    chunk_size = st.slider("Chunk size (chars)", 800, 2200, 1200, 100)
    overlap = st.slider("Chunk overlap (chars)", 50, 400, 150, 10)
    top_k = st.slider("Retriever top-k", 1, 8, 4)
    show_sources = st.checkbox("Show source snippets", value=True)
    st.markdown("---")
    uploaded_files = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)
    build_btn = st.button("Build Index")

# ---------- State ----------
if "index" not in st.session_state:
    st.session_state.index = None
    st.session_state.chunks = []
    st.session_state.chunk_ids = []

def build_index_from_pdfs(files):
    all_chunks = []
    for f in files:
        text = extract_text_from_pdf(io.BytesIO(f.read()))
        if not text.strip():
            continue
        chunks = smart_chunk(text, chunk_size=chunk_size, overlap=overlap)
        # Tag chunks with source
        src_chunks = [f"[{f.name}] " + c for c in chunks]
        all_chunks.extend(src_chunks)

    if not all_chunks:
        return None, []

    embeddings = embedder.encode(all_chunks, convert_to_numpy=True, normalize_embeddings=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))

    return index, all_chunks

# ---------- Build Index ----------
if build_btn:
    with st.spinner("Indexing PDFs…"):
        idx, chunks = build_index_from_pdfs(uploaded_files or [])
        if idx is None:
            st.error("No text could be extracted from the uploaded PDFs.")
        else:
            st.session_state.index = idx
            st.session_state.chunks = chunks
            st.success(f"Indexed {len(chunks)} chunks.")

# ---------- Summarization ----------
st.subheader("🧠 Summarize")
col1, col2 = st.columns([3,1])
with col1:
    if st.button("Generate Summary", disabled=st.session_state.index is None):
        with st.spinner("Summarizing…"):
            # Summarize in passes for long content
            text = "\n\n".join(st.session_state.chunks)
            # Split for summarizer input limits (~1024-2048 tokens). Use ~2600 chars per pass.
            pieces = [text[i:i+2600] for i in range(0, len(text), 2600)]
            partials = []
            for p in pieces:
                partials.append(summarizer(p, max_length=220, min_length=60, do_sample=False)[0]["summary_text"])
            # Meta-summarize
            meta = "\n ".join(partials)
            final = summarizer(meta, max_length=260, min_length=80, do_sample=False)[0]["summary_text"]
            st.text_area("Summary", value=final, height=260)
with col2:
    st.info("Tip: Adjust chunk size & overlap in the sidebar for better summaries.")

# ---------- Q&A ----------
st.subheader("❓ Ask Questions")
question = st.text_input("Your question about the PDFs")
if st.button("Answer", disabled=(st.session_state.index is None or not question.strip())):
    with st.spinner("Retrieving context and answering…"):
        # Retrieve top-k chunks
        q_emb = embedder.encode([question], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        scores, idxs = st.session_state.index.search(q_emb, top_k)
        idxs = idxs[0].tolist()
        cands = [st.session_state.chunks[i] for i in idxs if i >= 0]

        # Run QA over retrieved chunks; pick best score
        best = {"answer": "", "score": -1, "context": ""}
        for ctx in cands:
            result = qa_model(question=question, context=ctx)
            if result.get("score", 0) > best["score"]:
                best = {"answer": result.get("answer", ""), "score": result.get("score", 0), "context": ctx}

        if best["answer"].strip():
            st.success(best["answer"])
            st.caption(f"Confidence: {best['score']:.2f}")
            if show_sources:
                st.markdown("**Source snippet:**")
                st.write(best["context"][:800] + ("…" if len(best["context"]) > 800 else ""))
        else:
            st.warning("I couldn't find a confident answer in the documents. Try rephrasing your question.")
