import io

import pytest
from pypdf import PdfReader, PdfWriter

from app import documents


def make_pdf(*page_texts: str) -> bytes:
    """Build a small PDF with one page per string. An empty string is a blank page."""
    count = len(page_texts)
    kids = " ".join(f"{4 + i * 2} 0 R" for i in range(count))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(page_texts):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text else ""
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + i * 2} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    pdf = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    pdf += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    pdf += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode()
    pdf += f"startxref\n{xref}\n%%EOF\n".encode()
    return pdf


def encrypted_pdf() -> bytes:
    writer = PdfWriter()
    writer.append(PdfReader(io.BytesIO(make_pdf("secret"))))
    writer.encrypt("password", algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def upload(client, name, content):
    return client.post(
        "/documents",
        data={"name": name},
        files={"file": ("file.pdf", content, "application/pdf")},
    )


def test_upload_then_list(client):
    response = upload(client, "report", make_pdf("Hello", "", "World"))
    assert response.status_code == 201
    assert response.json() == {"name": "report", "pages": 2, "skipped_pages": 1, "chunks": 2}
    assert client.get("/documents").json() == {"documents": ["report"]}


def test_page_numbers_follow_position_in_file():
    pages, total = documents.extract_pages(make_pdf("", "Second"))
    assert pages == [(2, "Second")]
    assert total == 2


def test_duplicate_name_is_rejected(client):
    upload(client, "report", make_pdf("Hello"))
    assert upload(client, "REPORT", make_pdf("Hello")).status_code == 409


@pytest.mark.parametrize("name", ["../secret", "my file", "a" * 65])
def test_bad_name_is_rejected(client, name):
    assert upload(client, name, make_pdf("Hello")).status_code == 422


@pytest.mark.parametrize(
    "content, status",
    [
        (b"", 400),
        (b"just some text", 415),
        (b"%PDF-1.4 broken", 400),
        (make_pdf(""), 400),
        (encrypted_pdf(), 400),
        (make_pdf(*["x"] * 201), 413),
        (b"%PDF-" + b"0" * documents.MAX_BYTES, 413),
    ],
    ids=["empty", "not-pdf", "damaged", "scanned", "encrypted", "pages", "size"],
)
def test_bad_file_is_rejected(client, content, status):
    assert upload(client, "bad", content).status_code == status
    assert client.get("/documents").json() == {"documents": []}
