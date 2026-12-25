"""Turn a PDF or text file into overlapping chunks that remember their page."""
import io
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass
class Chunk:
    text: str
    source: str
    page: int


def read_pages(filename: str, data: bytes) -> list[str]:
    if filename.lower().endswith(".pdf"):
        return [page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages]
    return [data.decode("utf-8", errors="replace")]


def chunk_document(filename: str, data: bytes, size: int = 120, overlap: int = 30) -> list[Chunk]:
    """Split each page into windows of `size` words; neighbours share `overlap` words
    so that a sentence cut at one boundary is whole in the next chunk."""
    chunks = []
    for page_no, page in enumerate(read_pages(filename, data), start=1):
        words = page.split()
        start = 0
        while start < len(words):
            chunks.append(Chunk(" ".join(words[start:start + size]), filename, page_no))
            if start + size >= len(words):
                break
            start += size - overlap
    return chunks
