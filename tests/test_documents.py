from io import BytesIO

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.documents import InvalidDocument, parse


def make_pdf(encrypted: bool) -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=400, height=400)
    page = writer.add_blank_page(width=400, height=400)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 50 300 Td (Revenue grew 8%.) Tj ET")
    page.replace_contents(stream.flate_encode())
    if encrypted:
        writer.encrypt("example")
    data = BytesIO()
    writer.write(data)
    return data.getvalue()


def test_pdf_preserves_page_numbers() -> None:
    chunks = parse("report.PDF", make_pdf(False))
    assert len(chunks) == 1
    assert chunks[0].text == "Revenue grew 8%."
    assert chunks[0].page == 2


def test_encrypted_pdf() -> None:
    with pytest.raises(InvalidDocument, match="Encrypted"):
        parse("locked.pdf", make_pdf(True))


def test_text_splitter() -> None:
    chunks = parse("sales.txt", ("Quarterly results. " * 150).encode())
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 1000 for chunk in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
