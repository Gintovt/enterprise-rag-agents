import hashlib
from io import BytesIO
from pathlib import PurePath

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.models import Chunk

MAX_PAGES = 150
MAX_CHUNKS = 256
MAX_CHARS = 240_000


class InvalidDocument(ValueError):
    pass


class DocumentLimit(InvalidDocument):
    pass


def _extract(content: bytes, pdf: bool) -> list[str]:
    if not pdf:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise InvalidDocument("TXT must use UTF-8") from exc
        if "\x00" in text:
            raise InvalidDocument("Binary TXT is unsupported")
        return [text]

    if not content.startswith(b"%PDF-"):
        raise InvalidDocument("Missing PDF header")
    try:
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            raise InvalidDocument("Encrypted PDF is unsupported")
        if len(reader.pages) > MAX_PAGES:
            raise DocumentLimit("Too many pages")
        pages: list[str] = []
        size = 0
        for page in reader.pages:
            text = page.extract_text()
            size += len(text)
            if size > MAX_CHARS:
                raise DocumentLimit("Too much extracted text")
            pages.append(text)
        return pages
    except InvalidDocument:
        raise
    except Exception as exc:
        # Damaged PDF streams can trigger several parser and decompression errors.
        raise InvalidDocument("Cannot parse PDF") from exc


def parse(filename: str, content: bytes) -> list[Chunk]:
    if (
        not filename
        or len(filename) > 255
        or not filename.isprintable()
        or any(char in filename for char in "/\\")
    ):
        raise InvalidDocument("Invalid filename")
    suffix = PurePath(filename).suffix.lower()
    if suffix not in {".txt", ".pdf"}:
        raise InvalidDocument("Expected PDF or TXT")
    pages = _extract(content, suffix == ".pdf")
    if sum(map(len, pages)) > MAX_CHARS:
        raise DocumentLimit("Too much extracted text")
    doc_id = hashlib.sha256(filename.encode() + b"\0" + content).hexdigest()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks: list[Chunk] = []
    for number, page in enumerate(pages, 1):
        for text in splitter.split_text(page):
            if len(chunks) >= MAX_CHUNKS:
                raise DocumentLimit("Too many chunks")
            if text.strip():
                chunks.append(
                    Chunk(
                        document_id=doc_id,
                        filename=filename,
                        page=number,
                        chunk_index=len(chunks),
                        text=text,
                    )
                )
    if not chunks:
        raise InvalidDocument("No extractable text")
    return chunks
