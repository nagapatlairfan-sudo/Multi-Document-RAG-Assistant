import pymupdf
from docx import Document
from pathlib import Path


def load_pdf(file_path):
    """
    Extract text from digitally typed PDF documents.
    Preserve page numbers for source references.
    """

    extracted_pages = []

    with pymupdf.open(file_path) as pdf:
        total_pages = len(pdf)

        print(f"Processing PDF: {Path(file_path).name}")
        print(f"Total pages: {total_pages}")

        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text().strip()

            if text:
                extracted_pages.append({
                    "text": text,
                    "page": page_number
                })
            else:
                print(
                    f"Warning: No selectable text on page "
                    f"{page_number}"
                )

    print(
        f"Successfully extracted "
        f"{len(extracted_pages)} pages."
    )

    return extracted_pages


def load_docx(file_path):
    """
    Extract text from Word documents,
    including paragraphs and tables.
    """

    document = Document(file_path)
    text_parts = []

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            text_parts.append(paragraph.text.strip())

    for table in document.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip()
                for cell in row.cells
            )

            if row_text.strip():
                text_parts.append(row_text)

    text = "\n".join(text_parts)

    return [{
        "text": text,
        "page": None
    }]


def load_document(file_path):
    """
    Load supported PDF and DOCX documents.
    """

    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    elif extension == ".docx":
        return load_docx(file_path)

    else:
        raise ValueError(
            "Unsupported file format. "
            "Please upload PDF or DOCX files."
        )