
"""
Robust cleaning and chunking pipeline for book-based RAG.

Input:
    extracted_book.json

Outputs:
    cleaned_book.json
    rag_chunks.jsonl
    cleaning_report.json

Input schema:
{
    "book_name": "Example Book",
    "records": [
        {
            "id": "chunk_0001",
            "chapter_name": "Chapter 1: Introduction",
            "page_number": 10,
            "text": "..."
        }
    ]
}
"""

import argparse
import json
import re
import hashlib
import logging
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import tiktoken


# =========================================================
# CONFIGURATION
# =========================================================
BASE = Path(__file__).parent.parent
BOOK_NAME = "Atomic habits ( PDFDrive )"
INPUT_FILE = BASE / "data_preprocess" / "extracted_data" / f"extracted_{BOOK_NAME}.json"
CLEANED_FILE = BASE / "data_preprocess" / "cleaned_data" / f"cleaned_{BOOK_NAME}.json"
CHUNKS_FILE = BASE / "data_preprocess" / "cleaned_data" / f"rag_chunks_{BOOK_NAME}.jsonl"
REPORT_FILE = BASE / "data_preprocess" / "cleaned_data" / f"cleaning_report_{BOOK_NAME}.json"

TOKEN_ENCODING = "cl100k_base"

# Initial tuning values; validate against retrieval quality.
CHUNK_SIZE_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 100
MIN_CHUNK_TOKENS = 30
MAX_CHUNK_TOKENS = 500

# A repeated line must occur on several distinct pages.
HEADER_MIN_PAGES = 3
HEADER_PAGE_FREQUENCY = 0.35

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

enc = tiktoken.get_encoding(TOKEN_ENCODING)


# =========================================================
# TEXT NORMALIZATION
# =========================================================

def normalize_text(text):
    """Normalize Unicode and whitespace conservatively."""

    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFC", text)

    # Normalize common invisible characters.
    text = text.replace("\ufeff", "")
    text = text.replace("\u00a0", " ")
    text = text.replace("\u200b", "")

    # Remove soft hyphens, which are often PDF line-break artifacts.
    text = text.replace("\u00ad", "")

    # Normalize line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    lines = []

    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        lines.append(line)

    # Join words split across PDF lines:
    # "retriev-\nal" -> "retrieval"
    # Do not join ordinary hyphenated phrases without a line break.
    joined = []

    for line in lines:
        if not line:
            if joined and joined[-1] != "":
                joined.append("")
            continue

        if (
            joined
            and joined[-1]
            and joined[-1].endswith("-")
            and line[0].islower()
            and joined[-1][-2:-1].isalnum()
        ):
            joined[-1] = joined[-1][:-1] + line
        else:
            joined.append(line)

    text = "\n".join(joined)

    # Limit excessive blank lines without flattening paragraphs.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def normalize_for_comparison(text):
    """Normalization used only for duplicate detection."""
    text = normalize_text(text).casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# =========================================================
# INPUT VALIDATION
# =========================================================

def load_input(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("Input must be a JSON object.")

    book_name = data.get("book_name")
    records = data.get("records")

    if not isinstance(book_name, str) or not book_name.strip():
        raise ValueError("Missing or invalid book_name.")

    if not isinstance(records, list):
        raise ValueError("'records' must be a list.")

    return book_name.strip(), records


def validate_records(records, report):
    """Validate records and retain source IDs for traceability."""

    valid = []

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            report["invalid_records"] += 1
            continue

        text = record.get("text")
        chapter = record.get("chapter_name")
        page = record.get("page_number")

        if not isinstance(text, str) or not text.strip():
            report["empty_records"] += 1
            continue

        if not isinstance(chapter, str) or not chapter.strip():
            report["invalid_records"] += 1
            continue

        if (
            isinstance(page, bool)
            or not isinstance(page, int)
            or page < 1
        ):
            report["invalid_records"] += 1
            continue

        valid.append({
            "source_id": str(
                record.get("id", f"source_{index:06d}")
            ),
            "chapter_name": chapter.strip(),
            "page_number": page,
            "text": normalize_text(text),
        })

    return valid


# =========================================================
# REPEATED HEADER / FOOTER DETECTION
# =========================================================

def detect_repeated_lines(records, report):
    """
    Identify short lines repeated on multiple pages.

    Detection is performed within a chapter to reduce the risk of
    removing meaningful lines repeated in different chapters.
    """

    occurrences = defaultdict(set)
    page_counts = defaultdict(set)

    for record in records:
        lines = record["text"].splitlines()

        for line in lines:
            line = line.strip()

            if not line or len(line) > 120:
                continue

            key = (
                record["chapter_name"],
                normalize_for_comparison(line),
            )

            occurrences[key].add(record["page_number"])
            page_counts[record["chapter_name"]].add(
                record["page_number"]
            )

    repeated = set()

    for (chapter, line), pages in occurrences.items():
        total_pages = len(page_counts[chapter])

        if total_pages < HEADER_MIN_PAGES:
            continue

        frequency = len(pages) / total_pages

        # Avoid removing common full sentences.
        looks_like_header = (
            len(line) <= 100
            and (
                len(line.split()) <= 12
                or bool(re.fullmatch(r"\d{1,5}", line))
            )
        )

        if (
            looks_like_header
            and len(pages) >= HEADER_MIN_PAGES
            and frequency >= HEADER_PAGE_FREQUENCY
        ):
            repeated.add((chapter, line))

    report["repeated_lines_detected"] = len(repeated)

    return repeated


def remove_repeated_lines(records, repeated_lines, report):
    cleaned = []

    for record in records:
        retained_lines = []

        for line in record["text"].splitlines():
            key = (
                record["chapter_name"],
                normalize_for_comparison(line),
            )

            if key in repeated_lines:
                report["repeated_lines_removed"] += 1
                continue

            retained_lines.append(line)

        text = normalize_text("\n".join(retained_lines))

        if not text:
            report["empty_after_cleaning"] += 1
            continue

        updated = dict(record)
        updated["text"] = text
        cleaned.append(updated)

    return cleaned


# =========================================================
# DEDUPLICATION
# =========================================================

def deduplicate_records(records, report):
    """
    Remove exact duplicate records after normalization.

    Keep the first occurrence. Near-duplicates are deliberately
    not deleted automatically because similar passages can be valid.
    """

    seen = set()
    unique = []

    for record in records:
        key = (
            record["chapter_name"],
            record["page_number"],
            normalize_for_comparison(record["text"]),
        )

        if key in seen:
            report["duplicate_records_removed"] += 1
            continue

        seen.add(key)
        unique.append(record)

    return unique


# =========================================================
# STRUCTURE-AWARE TOKEN CHUNKING
# =========================================================

def token_count(text):
    return len(enc.encode(text))


def split_oversized_text(text, max_tokens):
    """
    Split a very long paragraph or sentence by token count.
    This is a fallback, not the normal chunking path.
    """

    tokens = enc.encode(text)
    pieces = []

    for start in range(0, len(tokens), max_tokens):
        piece = enc.decode(tokens[start:start + max_tokens]).strip()

        if piece:
            pieces.append(piece)

    return pieces


def split_into_units(text):
    """
    Split on paragraphs first, then sentences.

    Retains punctuation and avoids splitting every sentence
    into a separate chunk.
    """

    paragraphs = re.split(r"\n\s*\n", text)
    units = []

    for paragraph in paragraphs:
        paragraph = paragraph.strip()

        if not paragraph:
            continue

        sentences = re.split(
            r'(?<=[.!?])\s+(?=["“‘(\[]?[A-Z0-9])',
            paragraph,
        )

        for sentence in sentences:
            sentence = sentence.strip()

            if not sentence:
                continue

            if token_count(sentence) > MAX_CHUNK_TOKENS:
                units.extend(
                    split_oversized_text(
                        sentence, MAX_CHUNK_TOKENS
                    )
                )
            else:
                units.append(sentence)

    return units


def chunk_page_records(records):
    """
    Chunk separately within each source page.

    This preserves precise page attribution. If cross-page chunks
    are desired, group consecutive records by chapter instead and
    track the contributing page numbers for every chunk.
    """

    output = []

    for record in records:
        units = split_into_units(record["text"])

        current_units = []
        current_tokens = 0

        def emit(units_to_emit):
            text = " ".join(units_to_emit).strip()

            if not text:
                return

            count = token_count(text)

            if count > MAX_CHUNK_TOKENS:
                raise ValueError("Chunk exceeds maximum token limit.")

            output.append({
                "chapter_name": record["chapter_name"],
                "start_page": record["page_number"],
                "end_page": record["page_number"],
                "source_ids": [record["source_id"]],
                "text": text,
                "token_count": count,
            })

        for unit in units:
            unit_tokens = token_count(unit)

            if (
                current_units
                and current_tokens + unit_tokens
                > CHUNK_SIZE_TOKENS
            ):
                emit(current_units)

                # Retain trailing units as overlap where possible.
                overlap_units = []
                overlap_count = 0

                for previous in reversed(current_units):
                    previous_count = token_count(previous)

                    if overlap_count + previous_count > CHUNK_OVERLAP_TOKENS:
                        break

                    overlap_units.insert(0, previous)
                    overlap_count += previous_count

                current_units = overlap_units
                current_tokens = overlap_count

            # An individual unit should already be within the cap.
            if unit_tokens > MAX_CHUNK_TOKENS:
                for piece in split_oversized_text(
                    unit, MAX_CHUNK_TOKENS
                ):
                    if current_units:
                        emit(current_units)
                        current_units = []
                        current_tokens = 0

                    emit([piece])

                continue

            if (
                current_units
                and current_tokens + unit_tokens > MAX_CHUNK_TOKENS
            ):
                emit(current_units)
                current_units = []
                current_tokens = 0

            current_units.append(unit)
            current_tokens += unit_tokens

        if current_units:
            emit(current_units)

    return output


# =========================================================
# CHUNK VALIDATION AND STABLE IDS
# =========================================================

def finalize_chunks(book_name, chunks, report):
    finalized = []
    seen_text = set()

    for chunk in chunks:
        text = normalize_text(chunk["text"])
        normalized = normalize_for_comparison(text)

        if not text:
            report["empty_chunks_removed"] += 1
            continue

        if token_count(text) > MAX_CHUNK_TOKENS:
            report["oversized_chunks"] += 1
            continue

        # Flag exact duplicate chunk text rather than deleting it
        # automatically across different pages or chapters.
        duplicate = normalized in seen_text
        seen_text.add(normalized)

        identifier_input = "|".join([
            book_name,
            chunk["chapter_name"],
            str(chunk["start_page"]),
            str(chunk["end_page"]),
            text,
        ])

        chunk_id = hashlib.sha256(
            identifier_input.encode("utf-8")
        ).hexdigest()[:24]

        finalized.append({
            "id": chunk_id,
            "book_name": book_name,
            "chapter_name": chunk["chapter_name"],
            "start_page": chunk["start_page"],
            "end_page": chunk["end_page"],
            "source_ids": chunk["source_ids"],
            "text": text,
            "token_count": token_count(text),
            "possible_duplicate": duplicate,
        })

    report["possible_duplicate_chunks"] = sum(
        chunk["possible_duplicate"] for chunk in finalized
    )

    return finalized


# =========================================================
# PIPELINE EXECUTION
# =========================================================

def run_pipeline(input_file=INPUT_FILE, cleaned_file=CLEANED_FILE,
                 chunks_file=CHUNKS_FILE, report_file=REPORT_FILE):
    report = {
        "input_records": 0,
        "invalid_records": 0,
        "empty_records": 0,
        "repeated_lines_detected": 0,
        "repeated_lines_removed": 0,
        "duplicate_records_removed": 0,
        "empty_after_cleaning": 0,
        "empty_chunks_removed": 0,
        "oversized_chunks": 0,
        "possible_duplicate_chunks": 0,
    }

    book_name, raw_records = load_input(input_file)
    report["input_records"] = len(raw_records)

    logger.info("Validating %d records", len(raw_records))
    records = validate_records(raw_records, report)

    # Stable processing order.
    records.sort(key=lambda r: (
        r["page_number"], r["chapter_name"], r["source_id"]
    ))

    logger.info("Detecting repeated headers and footers")
    repeated = detect_repeated_lines(records, report)

    records = remove_repeated_lines(records, repeated, report)
    records = deduplicate_records(records, report)

    # Output cleaned source records.
    cleaned_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cleaned_file, "w", encoding="utf-8") as f:
        json.dump({
            "book_name": book_name,
            "records": records,
        }, f, ensure_ascii=False, indent=2)

    logger.info("Chunking cleaned records")
    chunks = chunk_page_records(records)
    chunks = finalize_chunks(book_name, chunks, report)

    # JSONL is convenient for bulk ingestion into vector databases.
    chunks_file.parent.mkdir(parents=True, exist_ok=True)
    with open(chunks_file, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    report.update({
        "book_name": book_name,
        "valid_records_after_cleaning": len(records),
        "output_chunks": len(chunks),
        "chunk_size_tokens": CHUNK_SIZE_TOKENS,
        "chunk_overlap_tokens": CHUNK_OVERLAP_TOKENS,
        "token_encoding": TOKEN_ENCODING,
    })

    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    logger.info("Pipeline completed")
    logger.info("Cleaned records: %d", len(records))
    logger.info("Final chunks: %d", len(chunks))
    logger.info("Report: %s", report_file)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean extracted book records and build RAG chunks.")
    parser.add_argument(
        "-b", "--book-name",
        default=BOOK_NAME,
        help="Book name, used to find extracted_<book-name>.json",
    )
    parser.add_argument("-i", "--input", type=Path, help="Optional explicit extracted JSON input path")
    parser.add_argument("--cleaned-output", type=Path, help="Optional explicit cleaned JSON output path")
    parser.add_argument("--chunks-output", type=Path, help="Optional explicit JSONL chunks output path")
    parser.add_argument("--report-output", type=Path, help="Optional explicit report JSON output path")
    args = parser.parse_args()

    input_file = args.input or BASE / "data_preprocess" / "extracted_data" / f"extracted_{args.book_name}.json"
    cleaned_file = args.cleaned_output or BASE / "data_preprocess" / "cleaned_data" / f"cleaned_{args.book_name}.json"
    chunks_file = args.chunks_output or BASE / "data_preprocess" / "cleaned_data" / f"rag_chunks_{args.book_name}.jsonl"
    report_file = args.report_output or BASE / "data_preprocess" / "cleaned_data" / f"cleaning_report_{args.book_name}.json"

    run_pipeline(input_file, cleaned_file, chunks_file, report_file)
