
import argparse
import json
import re
import hashlib
from pathlib import Path

import fitz  # PyMuPDF


# ---------------- CONFIGURATION ----------------
BASE=Path(__file__).parent.parent
BOOK_NAME = "Atomic habits ( PDFDrive )"
PDF_PATH = BASE / "data_preprocess" / "raw_data" / f"{BOOK_NAME}.pdf"
OUTPUT_PATH = BASE / "data_preprocess" / "extracted_data" / f"extracted_{BOOK_NAME}.json"

CHUNK_SIZE = 1000       # characters per chunk
CHUNK_OVERLAP = 150     # overlap between adjacent chunks

# Supports headings such as:
# Chapter 1: Introduction
# CHAPTER 12
# Chapter IV - Applications
# 1. Introduction
# 1 Introduction
CHAPTER_PATTERN = re.compile(
    r"^\s*(?:"
    r"chapter\s+(?:\d+|[ivxlcdm]+|one|two|three|four|five|"
    r"six|seven|eight|nine|ten|eleven|twelve)"
    r"(?:\s*[:.\-–—]?\s*.*)?"
    r"|"
    r"\d{1,3}\s*[.:]\s+\S.*"
    r")\s*$",
    re.IGNORECASE,
)

# Stop before back matter that follows the final chapter.
END_PATTERN = re.compile(
    r"^\s*(appendix(?:\s+[a-z0-9]+)?|"
    r"bibliography|references|index|glossary|"
    r"acknowledgements|acknowledgments)\s*$",
    re.IGNORECASE,
)


# ---------------- TEXT CLEANING ----------------

def clean_text(text):
    """Normalize whitespace while preserving paragraph boundaries."""
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]*\n+", "\n\n", text)
    return text.strip()


def split_into_chunks(text, chunk_size=CHUNK_SIZE,
                      overlap=CHUNK_OVERLAP):
    """Split text into overlapping chunks, preferring word boundaries."""
    text = clean_text(text)

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks


# ---------------- PDF EXTRACTION ----------------

def extract_pages(pdf_path):
    """Extract text and preserve original 1-based PDF page numbers."""
    pages = []

    with fitz.open(pdf_path) as pdf:
        for page_index, page in enumerate(pdf):
            pages.append({
                "page_number": page_index + 1,
                "text": page.get_text("text", sort=True),
            })

    return pages


def find_chapter_boundaries(pages):
    """
    Find chapter headings and determine the extraction interval.

    Assumes headings match CHAPTER_PATTERN. If PDF bookmarks or
    a table of contents are available, use them to validate these
    boundaries for better reliability.
    """
    headings = []

    for page in pages:
        for line in page["text"].splitlines():
            line = line.strip()

            if CHAPTER_PATTERN.match(line):
                headings.append({
                    "page_number": page["page_number"],
                    "chapter_name": line,
                })

    if not headings:
        raise ValueError(
            "No chapter headings detected. Adjust CHAPTER_PATTERN "
            "to match the heading style in your PDF."
        )

    first_page = headings[0]["page_number"]
    last_chapter_page = headings[-1]["page_number"]

    # Exclude back matter after the final chapter.
    stop_page = None

    for page in pages:
        if page["page_number"] < last_chapter_page:
            continue

        for line in page["text"].splitlines():
            if END_PATTERN.match(line.strip()):
                stop_page = page["page_number"]
                break

        if stop_page is not None:
            break

    # End immediately before the detected back matter.
    last_page = (
        stop_page - 1
        if stop_page is not None
        else len(pages)
    )

    return headings, first_page, last_page


# ---------------- RECORD GENERATION ----------------

def extract_book(pdf_path):
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages = extract_pages(pdf_path)

    if not pages:
        raise ValueError("The PDF contains no pages.")

    headings, first_page, last_page = find_chapter_boundaries(
        pages
    )

    # Build a page-to-chapter mapping.
    chapter_by_page = {}
    current_chapter = None

    heading_map = {
        item["page_number"]: item["chapter_name"]
        for item in headings
    }

    records = []

    for page in pages:
        page_number = page["page_number"]

        # Skip preface, contents, and other front matter.
        if page_number < first_page:
            continue

        # Skip back matter after the final chapter.
        if page_number > last_page:
            break

        # Update the current chapter when a heading is encountered.
        # Multiple chapters starting on one page are handled below.
        lines = page["text"].splitlines()
        page_chapter = heading_map.get(page_number)

        if page_chapter:
            current_chapter = page_chapter

        if current_chapter is None:
            continue

        # Remove repeated running headers/footers only if you have
        # reliable rules for identifying them; do not remove blindly.
        text = clean_text("\n".join(lines))

        if not text:
            continue

        # Split the page into chapter-specific sections when a new
        # chapter heading appears partway through the page.
        sections = []
        section_lines = []
        section_chapter = current_chapter

        for line in lines:
            stripped = line.strip()

            if stripped in heading_map.values():
                if section_lines:
                    sections.append((
                        section_chapter,
                        "\n".join(section_lines),
                    ))

                section_chapter = stripped
                current_chapter = stripped
                section_lines = [stripped]
            else:
                section_lines.append(line)

        if section_lines:
            sections.append((
                section_chapter,
                "\n".join(section_lines),
            ))

        for chapter_name, section_text in sections:
            for chunk in split_into_chunks(section_text):
                record_id = hashlib.sha256(
                    f"{pdf_path.name}|{page_number}|"
                    f"{chapter_name}|{len(records)}".encode()
                ).hexdigest()[:16]

                records.append({
                    "id": record_id,
                    "chapter_name": chapter_name,
                    "page_number": page_number,
                    "text": chunk,
                })

    return {
        "book_name": pdf_path.stem,
        "records": records,
    }


# ---------------- RUN PIPELINE ----------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract text and chapter records from a PDF book.")
    parser.add_argument(
        "-b", "--book-name",
        default=BOOK_NAME,
        help="Book name, used to find raw_data/<book-name>.pdf",
    )
    parser.add_argument("--pdf", type=Path, help="Optional explicit PDF input path")
    parser.add_argument("--output", type=Path, help="Optional explicit extracted JSON output path")
    args = parser.parse_args()

    pdf_path = args.pdf or BASE / "data_preprocess" / "raw_data" / f"{args.book_name}.pdf"
    output_path = args.output or BASE / "data_preprocess" / "extracted_data" / f"extracted_{args.book_name}.json"

    result = extract_book(pdf_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    print(f"Book: {result['book_name']}")
    print(f"Extracted records: {len(result['records'])}")
    print(f"Output saved to: {output_path}")
