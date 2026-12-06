"""Smoke test dei formati documentali sulle librerie realmente installate."""
import io, os
from email.message import EmailMessage

import docx
import openpyxl
import pymupdf
import pytest

import diffuchat as D


@pytest.fixture(autouse=True)
def isolated_ingest(monkeypatch):
    monkeypatch.setattr(D, "INGEST", {})


def test_word_preserves_paragraphs_and_tables():
    document = docx.Document()
    document.add_paragraph("Contratto ZA FFIRO")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Penale"
    table.cell(0, 1).text = "15%"
    data = io.BytesIO()
    document.save(data)
    result = D.ingest_file("contratto.docx", data.getvalue())
    text = D.INGEST[result["id"]]["text"]
    assert result["kind"] == "doc" and "Contratto ZA FFIRO" in text and "Penale\t15%" in text


def test_excel_reads_sheet_names_and_cell_values():
    workbook = openpyxl.Workbook()
    workbook.active.title = "Fatture"
    workbook.active.append(["Cliente", "Totale"])
    workbook.active.append(["Zaffiro", 123.45])
    data = io.BytesIO()
    workbook.save(data)
    result = D.ingest_file("fatture.xlsx", data.getvalue())
    text = D.INGEST[result["id"]]["text"]
    assert "Fatture" in text and "Zaffiro\t123.45" in text


def test_email_extracts_html_body_without_scripts():
    message = EmailMessage()
    message["Subject"] = "Ordine Zaffiro"
    message.set_content("<p>Totale: <b>120 euro</b></p><script>secret()</script>", subtype="html")
    result = D.ingest_file("ordine.eml", message.as_bytes())
    text = D.INGEST[result["id"]]["text"]
    assert "Ordine Zaffiro" in text and "120 euro" in text and "secret" not in text


def test_pdf_export_is_readable_and_can_be_attached():
    data = D._html_to_pdf("<h1>Documento Zaffiro</h1><p>Il codice del progetto e ZA FFIRO-7731.</p>", "Gephid export")
    with pymupdf.open(stream=data, filetype="pdf") as document:
        assert len(document) == 1
        assert "Gephid export" in document[0].get_text()
    result = D.ingest_file("esportazione.pdf", data)
    assert result["kind"] == "doc" and "7731" in D.INGEST[result["id"]]["text"]


@pytest.mark.parametrize("filename", ["note.txt", "note.md", "dati.csv", "script.py"])
def test_text_attachments_preserve_unicode(filename):
    result = D.ingest_file(filename, "Città, quantità: 42\nZAFFIRO-7731".encode())
    assert result["kind"] == "doc" and D.INGEST[result["id"]]["text"] == "Città, quantità: 42\nZAFFIRO-7731"


def test_binario_scartato_e_errori_in_italiano():
    import os, binascii
    from extract import looks_binary, friendly_error, check_image
    assert looks_binary(os.urandom(5000)) and not looks_binary("città è ü 文件 testo\n".encode() * 50)
    with pytest.raises(ValueError, match="binario"):
        D._extract_text("x.bin", os.urandom(5000))
    with pytest.raises(ValueError, match="danneggiata"):
        check_image(b"\x89PNG\r\n\x1a\n" + b"rotta" * 100)
    assert "base64" not in friendly_error(binascii.Error("Invalid base64"))
    assert "password" in friendly_error(type("FileNotDecryptedError", (Exception,), {})("File has not been decrypted"))


def test_errore_pubblico_senza_percorsi():
    e = RuntimeError("Failed to load image from " + os.path.join(D.UPLOAD_DIR, "a.png") + ": Truncated")
    assert D.UPLOAD_DIR not in D._public_error(e) and "PNG" in D._public_error(e)
    assert os.path.expanduser("~") not in D._public_error(RuntimeError(os.path.expanduser("~/x/y")))
