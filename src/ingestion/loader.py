"""Document loading, validation, normalization, and deduplication for ForensicQuery."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.utils.config import (
    DATASET_DIR,
    DEFAULT_CASE_ID,
    DOCUMENTS_DIR,
    STRUCTURED_DATA_DIR,
    UPLOADS_DIR,
)

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}

CATEGORY_ALIASES = {
    "police_reports": "police_report",
    "witness_statements": "witness_statement",
    "cctv_logs": "cctv_log",
    "mobile_records": "mobile_record",
    "call_records": "call_record",
    "interviews": "interview",
    "messages": "message",
    "forensic_reports": "forensic_report",
}


@dataclass
class ForensicDocument:
    """Normalized representation of a single forensic case document."""

    document_id: str
    case_id: str
    document_type: str
    title: str
    date: str
    text: str
    relative_path: str
    source_format: str
    content_hash: str
    is_uploaded: bool = False
    pages: List[Tuple[int, str]] = field(default_factory=list)
    related_records: List[str] = field(default_factory=list)
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass
class IngestionReport:
    """Summary of loaded documents, skipped duplicates, and extraction errors."""

    documents: List[ForensicDocument] = field(default_factory=list)
    skipped_duplicates: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def normalize_text(raw: str) -> str:
    """Normalize line endings and whitespace while keeping forensic line structure intact."""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive blank lines and trailing spaces per line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned: List[str] = []
    prev_blank = False
    for line in lines:
        if not line:
            if not prev_blank and cleaned:
                cleaned.append("")
            prev_blank = True
        else:
            cleaned.append(line)
            prev_blank = False
    return "\n".join(cleaned).strip()


def _compute_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def _parse_header_metadata(text: str) -> Dict[str, str]:
    """Extract structured header fields from forensic TXT/PDF/DOCX documents."""
    meta: Dict[str, str] = {}
    patterns = {
        "case_id": r"^Case ID:\s*(.+)$",
        "document_id": r"^Document ID:\s*(.+)$",
        "document_type": r"^Document Type:\s*(.+)$",
        "title": r"^Title:\s*(.+)$",
        "date": r"^Document Date:\s*(.+)$",
        "related_records": r"^Related records:\s*(.+)$",
    }
    for line in text.splitlines()[:25]:
        for key, pattern in patterns.items():
            match = re.match(pattern, line.strip(), flags=re.IGNORECASE)
            if match:
                meta[key] = match.group(1).strip()
    # Also scan full text for Related records near the bottom
    if "related_records" not in meta:
        for line in reversed(text.splitlines()[-10:]):
            match = re.match(patterns["related_records"], line.strip(), flags=re.IGNORECASE)
            if match:
                meta["related_records"] = match.group(1).strip()
                break
    return meta


def _extract_txt(path: Path) -> Tuple[str, List[Tuple[int, str]]]:
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            text = normalize_text(path.read_text(encoding=enc))
            return text, [(1, text)] if text else []
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode text file with supported encodings: {path.name}")


def _extract_pdf(path: Path) -> Tuple[str, List[Tuple[int, str]]]:
    import pymupdf

    pages: List[Tuple[int, str]] = []
    with pymupdf.open(path) as doc:
        for idx, page in enumerate(doc, start=1):
            page_text = normalize_text(page.get_text("text"))
            if page_text:
                pages.append((idx, page_text))
    combined = "\n\n".join(p_text for _, p_text in pages)
    return combined, pages


def _extract_docx(path: Path) -> Tuple[str, List[Tuple[int, str]]]:
    from docx import Document

    doc = Document(str(path))
    parts: List[str] = []
    for para in doc.paragraphs:
        if para.text and para.text.strip():
            parts.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            row_vals = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_vals:
                parts.append(" | ".join(row_vals))
    combined = normalize_text("\n".join(parts))
    return combined, [(1, combined)] if combined else []


def extract_text_from_file(path: Path) -> Tuple[str, List[Tuple[int, str]]]:
    """Extract normalized text and page spans from TXT, PDF, or DOCX files."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{ext}' for {path.name}")
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"File is missing or empty: {path.name}")

    if ext == ".txt":
        return _extract_txt(path)
    if ext == ".pdf":
        return _extract_pdf(path)
    return _extract_docx(path)


def _normalize_doc_type(raw_type: str, parent_dir: str = "") -> str:
    if raw_type:
        norm = raw_type.strip().lower().replace(" ", "_")
        return norm
    return CATEGORY_ALIASES.get(parent_dir.lower(), "uploaded_document")


def load_single_file(
    path: Path,
    override_meta: Optional[Dict[str, str]] = None,
    base_dir: Optional[Path] = None,
    is_uploaded: bool = False,
) -> ForensicDocument:
    """Load and normalize one supported document into a ForensicDocument."""
    text, pages = extract_text_from_file(path)
    if not text:
        raise ValueError(f"No extractable text found in {path.name}")

    parsed = _parse_header_metadata(text)
    override = override_meta or {}

    document_id = override.get("document_id") or parsed.get("document_id") or path.stem
    case_id = override.get("case_id") or parsed.get("case_id") or DEFAULT_CASE_ID
    document_type = _normalize_doc_type(
        override.get("document_type") or parsed.get("document_type", ""),
        path.parent.name,
    )
    title = override.get("title") or parsed.get("title") or path.stem.replace("_", " ")
    date = override.get("date") or parsed.get("date") or "Unknown"

    related_raw = parsed.get("related_records", "")
    related = [
        item.strip().rstrip(".")
        for item in re.split(r"[,;]", related_raw)
        if item.strip()
    ]

    rel_path = (
        str(path.relative_to(base_dir)).replace("\\", "/")
        if base_dir and path.is_relative_to(base_dir)
        else path.name
    )

    return ForensicDocument(
        document_id=document_id,
        case_id=case_id,
        document_type=document_type,
        title=title,
        date=date,
        text=text,
        relative_path=rel_path,
        source_format=path.suffix.lower().lstrip("."),
        content_hash=_compute_hash(text),
        is_uploaded=is_uploaded,
        pages=pages,
        related_records=related,
        metadata={
            "filename": path.name,
            "category": document_type,
            "source_format": path.suffix.lower().lstrip("."),
        },
    )


def _load_document_index(structured_dir: Path) -> Dict[str, Dict[str, str]]:
    index_path = structured_dir / "document_index.csv"
    if not index_path.is_file():
        return {}
    df = pd.read_csv(index_path)
    mapping: Dict[str, Dict[str, str]] = {}
    for _, row in df.iterrows():
        rel = str(row.get("relative_path", "")).strip().replace("\\", "/")
        if not rel:
            continue
        mapping[rel] = {
            "document_id": str(row.get("document_id", "")).strip(),
            "document_type": str(row.get("document_type", "")).strip(),
            "title": str(row.get("title", "")).strip(),
            "date": str(row.get("date", "")).strip(),
        }
    return mapping


def load_case_documents(
    dataset_dir: Path = DATASET_DIR,
    uploads_dir: Path = UPLOADS_DIR,
    include_uploads: bool = True,
) -> IngestionReport:
    """Load the case TXT corpus (skipping matching PDF duplicates) plus uploaded files.

    TXT documents are used as the authoritative source for the built-in case corpus so
    matching PDF copies are not indexed twice. Uploaded PDF/TXT/DOCX files are validated
    and deduplicated by document ID and normalized content hash.
    """
    report = IngestionReport()
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()

    docs_dir = dataset_dir / "documents"
    structured_dir = dataset_dir / "structured_data"
    index_map = _load_document_index(structured_dir)

    candidate_files: List[Tuple[Path, bool]] = []
    if index_map:
        for rel_path in index_map:
            target = dataset_dir / rel_path
            if target.is_file():
                candidate_files.append((target, False))
            else:
                report.errors.append(f"Indexed document missing on disk: {rel_path}")
    elif docs_dir.is_dir():
        for txt_path in sorted(docs_dir.rglob("*.txt")):
            candidate_files.append((txt_path, False))

    if include_uploads and uploads_dir.is_dir():
        for upload_path in sorted(uploads_dir.iterdir()):
            if upload_path.is_file() and upload_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                candidate_files.append((upload_path, True))

    for file_path, is_uploaded in candidate_files:
        rel_key = (
            str(file_path.relative_to(dataset_dir)).replace("\\", "/")
            if not is_uploaded and file_path.is_relative_to(dataset_dir)
            else ""
        )
        override = index_map.get(rel_key)
        try:
            doc = load_single_file(
                file_path,
                override_meta=override,
                base_dir=dataset_dir if not is_uploaded else uploads_dir,
                is_uploaded=is_uploaded,
            )
        except Exception as exc:
            report.errors.append(f"{file_path.name}: {exc}")
            continue

        if doc.document_id in seen_ids or doc.content_hash in seen_hashes:
            report.skipped_duplicates.append(f"{doc.document_id} ({file_path.name})")
            continue

        seen_ids.add(doc.document_id)
        seen_hashes.add(doc.content_hash)
        report.documents.append(doc)

    return report


def save_uploaded_file(
    filename: str,
    file_bytes: bytes,
    uploads_dir: Path = UPLOADS_DIR,
) -> Tuple[Optional[Path], Optional[str]]:
    """Validate and persist an uploaded TXT/PDF/DOCX file safely into uploads_dir."""
    safe_name = Path(filename).name
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return None, f"Unsupported file type '{ext}'. Allowed: .txt, .pdf, .docx."
    if not file_bytes:
        return None, f"Uploaded file '{safe_name}' is empty."

    uploads_dir.mkdir(parents=True, exist_ok=True)
    dest = uploads_dir / safe_name
    dest.write_bytes(file_bytes)

    # Validate extractability immediately
    try:
        text, _ = extract_text_from_file(dest)
        if not text.strip():
            dest.unlink(missing_ok=True)
            return None, f"No readable text could be extracted from '{safe_name}'."
    except Exception as exc:
        dest.unlink(missing_ok=True)
        return None, f"Failed to parse '{safe_name}': {exc}"

    return dest, None
