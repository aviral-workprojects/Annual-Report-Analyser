import re
from typing import List, Dict, Any, Optional

import pdfplumber
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


# ---------------------------
# PDF to Text Extraction
# ---------------------------

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Robust text extraction from PDF.
    Using pdfplumber for easier install on Windows.
    """
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text += page_text + "\n"
    return text


# ---------------------------
# Text Cleaning + Chunking
# ---------------------------

def clean_text(raw_text: str) -> str:
    text = raw_text.replace("\xa0", " ").replace("\t", " ")
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"[ ]+", " ", text)
    return text.strip()


def smart_chunk_text(
    text: str,
    max_tokens: int = 512,
    min_chars: int = 500,
) -> List[str]:
    """
    Structure-aware chunking:
    - Split on double newlines and sentence boundaries.
    - Keep table-like lines intact.
    - Merge very small chunks.
    Rough: 1 token ≈ 4 chars.
    """
    approx_char_limit = max_tokens * 4
    paragraphs = re.split(r"\n{2,}|(?<=\.)\s{2,}", text)
    chunks: List[str] = []
    current = ""

    for p in paragraphs:
        p = p.strip()
        if not p:
            continue

        # Treat table-like lines separately (many spaces or pipes)
        if re.search(r"\s{3,}", p) or "|" in p:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(p)
            continue

        if len(current) + len(p) <= approx_char_limit:
            current += (" " if current else "") + p
        else:
            if current:
                chunks.append(current)
            current = p

    if current:
        chunks.append(current)

    # Merge very small chunks
    merged: List[str] = []
    buf = ""
    for c in chunks:
        if len(c) < min_chars:
            buf += (" " if buf else "") + c
        else:
            if buf:
                merged.append(buf)
                buf = ""
            merged.append(c)
    if buf:
        merged.append(buf)

    return merged


# ---------------------------
# Financial KPI extraction (regex baseline)
# ---------------------------

def _extract_number(pattern: str, text: str) -> Optional[float]:
    m = re.search(pattern, text, re.IGNORECASE)
    if not m:
        return None
    num = m.group(1).replace(",", "").replace(" ", "")
    try:
        return float(num)
    except Exception:
        return None


def extract_financial_kpis(text: str) -> Dict[str, Any]:
    """
    Lightweight baseline KPIs; LLM (FinGPT/Groq/HF) will refine with richer metrics.
    """
    return {
        "Revenue": _extract_number(r"total income[^0-9]*([\d,]+\.?\d*)", text)
                   or _extract_number(r"revenue[^0-9]*([\d,]+\.?\d*)", text),
        "NetIncome": _extract_number(r"net profit[^0-9]*([\d,]+\.?\d*)", text)
                     or _extract_number(r"profit after tax[^0-9]*([\d,]+\.?\d*)", text),
        "Assets": _extract_number(r"total assets[^0-9]*([\d,]+\.?\d*)", text),
        "Liabilities": _extract_number(r"total liabilities[^0-9]*([\d,]+\.?\d*)", text),
    }


# ---------------------------
# Embeddings + FAISS
# ---------------------------

class RAGIndex:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model: Optional[SentenceTransformer] = None
        self.index: Optional[faiss.IndexFlatL2] = None
        self.documents: List[str] = []

    def _ensure_model(self):
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)

    def build(self, sections: List[str]):
        if not sections:
            raise ValueError("No sections provided for FAISS index.")
        self._ensure_model()
        embeddings = self.model.encode(sections, convert_to_numpy=True, show_progress_bar=False)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)
        self.index = index
        self.documents = sections

    def query(self, query: str, top_k: int = 5) -> List[str]:
        if self.index is None or not self.documents:
            return []
        self._ensure_model()
        q_emb = self.model.encode([query], convert_to_numpy=True)
        D, I = self.index.search(q_emb, top_k)
        return [self.documents[i] for i in I[0] if 0 <= i < len(self.documents)]


# ---------------------------
# RAG Query Helper (improved)
# ---------------------------

def rag_query(query: str, index, documents, llm=None, top_k: int = 3) -> str:
    """
    Section-aware RAG:
    - Retrieve top_k sections.
    - Truncate context to avoid exceeding model limits.
    - Prompt LLM to give analytic, numeric, and interpretive answer.
    """
    if index is None or not documents:
        return "No index or documents available for RAG."

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    query_embedding = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_embedding, top_k)
    retrieved = [documents[i] for i in indices[0]]

    context = "\n\n---\n\n".join(retrieved)
    max_chars = 8000
    if len(context) > max_chars:
        context = context[:max_chars]

    if llm is None:
        return context

    prompt = (
        "You are an expert financial analyst answering questions about an annual report.\n"
        "The following CONTEXT is extracted from the report, with headings preserved. "
        "Focus on the most relevant sections for the question, especially if the question "
        "matches a heading (e.g., 'BOARD'S REPORT', 'CORPORATE GOVERNANCE REPORT').\n\n"
        "Use ONLY the context below. Answer in 3–6 bullet points with:\n"
        "- A direct answer to the question.\n"
        "- Key numbers (with units and year) if available.\n"
        "- Brief interpretation: better/worse vs previous year, strengths, risks.\n"
        "If the question is just a heading, summarize that section.\n"
        "If the answer involves numbers, always:\n"
        "- Quote the numbers with units and year.\n"
        "- Say whether they are higher or lower vs prior year if both years are present.\n"
        "- State whether this is positive or negative for the company.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {query}\n\n"
        "ANSWER:"
    )
    return llm.generate(prompt, max_tokens=450).text
