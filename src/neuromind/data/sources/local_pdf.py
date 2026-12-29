"""Local PDF, TXT, and Markdown research paper ingestion via PyMuPDF."""

from __future__ import annotations

from pathlib import Path

from neuromind.schemas import DocumentRecord
from neuromind.utils.io_utils import sha256_text
from neuromind.utils.logging_utils import get_logger

logger = get_logger("neuromind.sources.local_pdf")


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract readable text from a local PDF using PyMuPDF (fitz)."""
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ImportError("PyMuPDF is required for PDF ingestion (`pip install PyMuPDF`).") from exc

    pages: list[str] = []
    with fitz.open(str(pdf_path)) as doc:
        for page in doc:
            pages.append(page.get_text("text"))
    return "\n\n".join(pages).strip()


class LocalPdfFetcher:
    """Scans a local folder for `.pdf`, `.txt`, and `.md` neurological papers."""

    source_name = "local_pdf"

    def load_directory(self, directory: str | Path) -> list[DocumentRecord]:
        root = Path(directory)
        if not root.exists():
            return []

        records: list[DocumentRecord] = []
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            suffix = path.suffix.lower()
            try:
                if suffix == ".pdf":
                    text = extract_text_from_pdf(path)
                elif suffix in (".txt", ".md"):
                    text = path.read_text(encoding="utf-8", errors="ignore").strip()
                else:
                    continue
            except Exception as exc:
                logger.warning("Failed to extract %s: %s", path, exc)
                continue

            if len(text) < 50:
                continue
            digest = sha256_text(str(path) + text[:500])[:12]
            records.append(
                DocumentRecord(
                    doc_id=f"local_{digest}",
                    title=path.stem.replace("_", " ").replace("-", " ").strip(),
                    text=text,
                    source="local_pdf",
                    url=path.resolve().as_uri(),
                    license="User-supplied local document",
                    metadata={"filename": path.name, "extension": suffix},
                )
            )
        logger.info("Loaded %d local documents from %s", len(records), root)
        return records
