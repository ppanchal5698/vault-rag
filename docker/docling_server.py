"""
Docling Document Parsing FastAPI Service
========================================
Source: https://github.com/docling-project/docling
Pattern: https://github.com/aidotse/docling-inference

This microservice wraps the Docling library in a FastAPI HTTP API.
Docling parses PDF/DOCX/PPTX/HTML into structured Markdown with:
 - Layout-aware reading order
 - Table extraction with row/column relationships preserved
 - Code block detection
 - Document hierarchy via headings (AST)
"""
import asyncio
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Docling imports — https://github.com/docling-project/docling
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    AcceleratorDevice,
    AcceleratorOptions,
    PdfPipelineOptions,
    TesseractCliOcrOptions,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("docling_server")

app = FastAPI(
    title="Docling Document Parser",
    description="Layout-aware document parsing service",
    version="1.0.0",
)

def _env_bool(name: str, default: bool = False) -> bool:
    val = os.environ.get(name, str(default)).strip().lower()
    return val in ("1", "true", "yes", "on")


# ---------------------------------------------------------------------------
# Initialise Docling converter lazily on first request (heavy model load)
# PdfPipelineOptions controls OCR, table detection, layout analysis
# Ref: https://docling-project.github.io/docling/
# DOCLING_DO_OCR: enable Tesseract OCR for scanned PDFs (default off for text-native PDFs)
# ---------------------------------------------------------------------------
_do_ocr = _env_bool("DOCLING_DO_OCR", default=False)
_ocr_langs = [lang.strip() for lang in os.environ.get("DOCLING_OCR_LANG", "eng").split(",") if lang.strip()]
_docling_device = os.environ.get("DOCLING_DEVICE", "cuda").strip().lower()
# Path to models pre-downloaded at build time. When set, Docling loads layout/table
# models from disk instead of fetching them from HuggingFace at runtime.
_artifacts_path = os.environ.get("DOCLING_ARTIFACTS_PATH", "").strip() or None

pdf_options = PdfPipelineOptions()
if _artifacts_path:
    pdf_options.artifacts_path = _artifacts_path
pdf_options.do_ocr = _do_ocr
pdf_options.do_table_structure = True
pdf_options.table_structure_options.do_cell_matching = True
if _do_ocr:
    pdf_options.ocr_options = TesseractCliOcrOptions(lang=_ocr_langs)

if _docling_device in ("cuda", "gpu"):
    pdf_options.accelerator_options = AcceleratorOptions(
        device=AcceleratorDevice.CUDA,
        num_threads=8,
    )
else:
    pdf_options.accelerator_options = AcceleratorOptions(
        device=AcceleratorDevice.CPU,
        num_threads=8,
    )

logger.info(
    "Docling PDF pipeline: do_ocr=%s ocr_langs=%s device=%s",
    _do_ocr,
    _ocr_langs if _do_ocr else [],
    _docling_device,
)

# Build the converter lazily on first use. The DocumentConverter constructor loads heavy
# models, so deferring it keeps the import (and the /health endpoint) fast and ensures a
# model-loading failure surfaces as a clean 500 per request instead of crashing the worker
# at startup.
_CONVERTER: Optional[DocumentConverter] = None
_CONVERTER_LOCK = threading.Lock()


def get_converter() -> DocumentConverter:
    global _CONVERTER
    if _CONVERTER is None:
        with _CONVERTER_LOCK:
            if _CONVERTER is None:
                logger.info(
                    "Initialising Docling DocumentConverter (artifacts_path=%s)",
                    _artifacts_path,
                )
                _CONVERTER = DocumentConverter(
                    format_options={
                        InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
                    }
                )
    return _CONVERTER


def _export_markdown_with_page_markers(doc) -> str:
    """
    Export markdown with <!-- page:N --> markers when provenance is available.
    Falls back to plain export_to_markdown() if iteration fails.
    """
    try:
        parts: list[str] = []
        current_page: Optional[int] = None

        for item, _level in doc.iterate_items():
            prov = getattr(item, "prov", None)
            if prov:
                page_no = prov[0].page_no if isinstance(prov, list) else getattr(prov, "page_no", None)
                if page_no is not None and page_no != current_page:
                    parts.append(f"<!-- page:{page_no} -->")
                    current_page = page_no

            text = getattr(item, "text", None)
            if text and str(text).strip():
                parts.append(str(text).strip())

        if parts:
            return "\n\n".join(parts)
    except Exception as exc:
        logger.debug("Page-marker export failed, using plain markdown: %s", exc)

    return doc.export_to_markdown()


class ParseResponse(BaseModel):
    markdown: str
    num_pages: Optional[int] = None
    filename: str


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "docling"}


@app.post("/parse", response_model=ParseResponse)
async def parse_document(file: UploadFile = File(...)) -> ParseResponse:
    """
    Accept a document file (PDF, DOCX, PPTX, HTML, image) and return
    structured Markdown with preserved layout hierarchy.

    The conversion is CPU-bound so we run it in an executor to avoid
    blocking the async event loop under concurrent load.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    # Determine suffix for temp file so Docling can detect format
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pdf", ".docx", ".pptx", ".html", ".png", ".jpg", ".jpeg", ".tiff"}:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {suffix}. Supported: pdf, docx, pptx, html, png, jpg, tiff",
        )

    # Write upload to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = tmp.name
        content = await file.read()
        tmp.write(content)

    try:
        # Run CPU-bound Docling conversion in thread pool
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            lambda: get_converter().convert(tmp_path)
        )

        doc = result.document
        markdown_text = _export_markdown_with_page_markers(doc)

        # Extract page count if available (PDF only)
        num_pages = None
        if hasattr(doc, "pages") and doc.pages:
            num_pages = len(doc.pages)

        logger.info("Parsed %s: %d chars, %s pages", file.filename, len(markdown_text), num_pages)

        return ParseResponse(
            markdown=markdown_text,
            num_pages=num_pages,
            filename=file.filename,
        )

    except Exception as exc:
        logger.exception("Failed to parse %s: %s", file.filename, exc)
        raise HTTPException(status_code=500, detail=f"Parsing failed: {str(exc)}")

    finally:
        # Always clean up temp file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
