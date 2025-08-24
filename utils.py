from pypdf import PdfReader
import re

def extract_text_from_pdf(file_like):
    reader = PdfReader(file_like)
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    text = "\n".join(pages)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()

def smart_chunk(text, chunk_size=1200, overlap=150):
    if not text:
        return []
    # Prefer sentence breaks; fall back to hard cuts
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, buf = [], ""
    for s in sentences:
        if len(buf) + len(s) + 1 <= chunk_size:
            buf = (buf + " " + s).strip()
        else:
            if buf:
                chunks.append(buf)
            # start new buffer with overlap from previous
            if overlap > 0 and chunks:
                tail = chunks[-1][-overlap:]
                buf = (tail + " " + s).strip()
            else:
                buf = s
    if buf:
        chunks.append(buf)
    return chunks
