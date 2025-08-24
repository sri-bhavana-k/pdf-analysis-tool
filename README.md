# AI-Based PDF Analysis & Q&A Tool

An NLP-powered web app to **summarize PDFs** and run **contextual Q&A** over them.
- Cuts reading effort dramatically via high-quality summaries
- Answers questions grounded in retrieved PDF passages
- Works fully **offline** with local Transformer models (no API keys required)

## Features
- PDF extraction (pypdf)
- Smart sentence-aware chunking with overlap
- Dense retrieval with `all-MiniLM-L6-v2` + FAISS
- Extractive Q&A (`roberta-base-squad2`) over top-k chunks
- Abstractive summarization (DistilBART)
- Streamlit UI (responsive)

## Quickstart
```bash
git clone <your-repo-url>
cd ai-pdf-qa
python -m venv .venv && .venv\Scripts\activate  # (Windows) or source .venv/bin/activate (macOS/Linux)
pip install -r requirements.txt
streamlit run app.py
