"""Estrazione del testo dagli allegati e resa PDF<->immagini/HTML. Nessuno stato del modello."""
import io, os, tempfile

UPLOAD_DIR = os.path.join(tempfile.gettempdir(), "gephid-uploads")
IMG_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".heic", ".tiff"}

MAX_DECOMPRESSED = 300 * 1024 * 1024  # 300MB: difesa contro "zip bomb" in docx/xlsx
MAX_PDF_PAGES = 5000

def _html_to_text(s):
    import re, html as _h
    s = re.sub(r"(?is)<(script|style|head).*?</\1>", " ", s)
    s = re.sub(r"(?is)<br\s*/?>", "\n", s)
    s = re.sub(r"(?is)</(p|div|tr|li|h[1-6]|table)>", "\n", s)
    s = re.sub(r"(?s)<[^>]+>", " ", s)
    s = _h.unescape(s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n[ \t]*\n[ \t]*\n+", "\n\n", s)
    return s.strip()

def _check_zip_bomb(data):
    import zipfile
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            total = sum(i.file_size for i in z.infolist())
            if total > MAX_DECOMPRESSED:
                raise ValueError("File troppo grande una volta decompresso.")
    except zipfile.BadZipFile:
        raise ValueError("File non valido.")

def _extract_text(name, data):
    ext = os.path.splitext(name)[1].lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        r = PdfReader(io.BytesIO(data))
        if len(r.pages) > MAX_PDF_PAGES:
            raise ValueError(f"PDF con troppe pagine ({len(r.pages)}).")
        return "\n\n".join((p.extract_text() or "") for p in r.pages)
    if ext == ".docx":
        _check_zip_bomb(data)
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        doc = docx.Document(io.BytesIO(data))
        out = []
        # itera il body in ordine: paragrafi E tabelle (doc.paragraphs da solo perde le tabelle,
        # dove spesso stanno i dati). Le righe di tabella escono come TSV.
        for child in doc.element.body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                out.append(Paragraph(child, doc).text)
            elif tag == "tbl":
                for row in Table(child, doc).rows:
                    out.append("\t".join(c.text.strip() for c in row.cells))
        return "\n".join(out)
    if ext in (".xlsx", ".xlsm"):
        _check_zip_bomb(data)
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        out = []
        for ws in wb.worksheets:
            out.append("### Foglio: " + str(ws.title))
            for row in ws.iter_rows(values_only=True):
                out.append("\t".join("" if c is None else str(c) for c in row))
        return "\n".join(out)
    if ext == ".eml":
        import email
        from email import policy
        msg = email.message_from_bytes(data, policy=policy.default)
        out = []
        for h in ("From", "To", "Date", "Subject"):
            if msg[h]: out.append(f"{h}: {msg[h]}")
        out.append("")
        try:
            body = msg.get_body(preferencelist=("plain", "html"))
        except Exception:
            body = None
        if body is not None:
            content = body.get_content()
            if body.get_content_type() == "text/html":
                content = _html_to_text(content)
            out.append(content)
        else:  # niente body strutturato: ripiega sul testo grezzo ripulito
            out.append(_html_to_text(data.decode("utf-8", "ignore")))
        return "\n".join(out).strip()
    return data.decode("utf-8", "ignore")  # txt/md/csv/codice/json/...

MAX_PDF_RENDER_PAGES = 8  # PDF scansionato: quante pagine rendere in immagini per la vision

def _render_pdf_to_images(fid, data, pages=None):
    """Rende in PNG le pagine indicate (indici 0-based); default: le prime MAX_PDF_RENDER_PAGES."""
    import pymupdf
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    doc = pymupdf.open(stream=data, filetype="pdf")
    idxs = [i for i in (pages if pages is not None else range(MAX_PDF_RENDER_PAGES)) if i < doc.page_count]
    paths = []
    for i in idxs:
        pix = doc.load_page(i).get_pixmap(dpi=200)  # 200 dpi: buona resa per OCR
        p = os.path.join(UPLOAD_DIR, f"{fid}_p{i}.png")
        pix.save(p)
        paths.append(p)
    doc.close()
    return paths


def _html_to_pdf(html, footer=""):
    """Rende un documento HTML in un PDF con testo selezionabile (pymupdf/fitz Story).
    Usato dall'export chat in PDF: niente html2canvas lato browser (produceva PDF vuoti).
    `footer`: stringa stampata in fondo a OGNI pagina."""
    # 'pymupdf' è il nome vero del modulo; 'fitz' resta solo come shim legacy (`from pymupdf import *`)
    # e va verso la rimozione. Il resto del file importa già pymupdf: qui allineiamo.
    import pymupdf as fitz
    buf = io.BytesIO()
    story = fitz.Story(html=html)
    writer = fitz.DocumentWriter(buf)
    MEDIA = fitz.paper_rect("a4")
    AREA = MEDIA + (40, 40, -40, -52)  # margine inferiore extra: spazio per il footer
    more = 1
    while more:
        dev = writer.begin_page(MEDIA)
        more, _ = story.place(AREA)
        story.draw(dev)
        writer.end_page()
    writer.close()
    if not footer:
        return buf.getvalue()
    # footer in fondo a OGNI pagina: riapro il PDF e lo stampo con insert_textbox (più affidabile dello Story)
    doc = fitz.open("pdf", buf.getvalue())
    rect = fitz.Rect(40, MEDIA.height - 34, MEDIA.width - 40, MEDIA.height - 14)
    for pg in doc:
        pg.insert_textbox(rect, footer, fontsize=8, fontname="cour", color=(0.60, 0.64, 0.70), align=fitz.TEXT_ALIGN_CENTER)
    out = doc.tobytes()
    doc.close()
    return out

