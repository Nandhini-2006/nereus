"""Local PDF, TXT, and Markdown research paper ingestion with DoS and path-traversal guards."""

from __future__ import annotations

from pathlib import Path

from neuromind.schemas import DocumentRecord
from neuromind.utils.io_utils import sha256_text
from neuromind.utils.logging_utils import get_logger
from neuromind.utils.security import validate_safe_path

logger = get_logger("neuromind.sources.local_pdf")

MAX_FILE_BYTES = 50 * 1024 * 1024  # 50 MiB limit per local document
MAX_PDF_PAGES = 200                # Cap page extraction to prevent malformed-PDF DoS


def extract_text_from_pdf(pdf_path: Path, max_pages: int = MAX_PDF_PAGES) -> str:
    """Extract readable text from a local PDF safely using PyMuPDF (fitz)."""
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ImportError("PyMuPDF is required for PDF ingestion (`pip install PyMuPDF`).") from exc

    if pdf_path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"PDF exceeds max size ({MAX_FILE_BYTES // (1024**2)} MiB): {pdf_path.name}")

    pages: list[str] = []
    with fitz.open(str(pdf_path)) as doc:
        for i, page in enumerate(doc):
            if i >= max_pages:
                logger.warning("Truncating PDF %s at %d pages", pdf_path.name, max_pages)
                break
            pages.append(page.get_text("text"))
    return "\n\n".join(pages).strip()


class LocalPdfFetcher:
    """Scans a local folder for `.pdf`, `.txt`, and `.md` neurological papers safely."""

    source_name = "local_pdf"

    def load_directory(self, directory: str | Path) -> list[DocumentRecord]:
        root = Path(directory).resolve()
        if not root.exists():
            return []

        records: list[DocumentRecord] = []
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            try:
                safe_path = validate_safe_path(path, base_dir=root)
                if safe_path.stat().st_size > MAX_FILE_BYTES:
                    logger.warning("Skipping oversized file (>%d MiB): %s", MAX_FILE_BYTES // (1024**2), safe_path.name)
                    continue
                suffix = safe_path.suffix.lower()
                if suffix == ".pdf":
                    text = extract_text_from_pdf(safe_path)
                elif suffix in (".txt", ".md"):
                    text = safe_path.read_text(encoding="utf-8", errors="ignore").strip()
                else:
                    continue
            except Exception as exc:
                logger.warning("Failed to ingest %s safely: %s", path, exc)
                continue

            if len(text) < 50:
                continue
            digest = sha256_text(str(safe_path) + text[:500])[:12]
            records.append(
                DocumentRecord(
                    doc_id=f"local_{digest}",
                    title=safe_path.stem.replace("_", " ").replace("-", " ").strip(),
                    text=text,
                    source="local_pdf",
                    url=safe_path.as_uri(),
                    license="User-supplied local document",
                    metadata={"filename": safe_path.name, "extension": suffix},
                )
            )
        logger.info("Loaded %d local documents from %s", len(records), root)
        return records
