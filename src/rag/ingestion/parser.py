"""Layout-aware PDF parsing via Docling.

Docling's `DocumentConverter` runs a PDF through layout detection and text/
table extraction and returns a `DoclingDocument`: a single structured tree
of typed items (paragraphs, section headers, tables, pictures, captions,
...), each carrying page-number provenance. This is what "layout-aware"
buys over a plain text extractor (e.g. PyPDF2): a table stays a table
(exportable as markdown, preserving row/column structure) instead of being
flattened into a stream of numbers and words with no alignment — which is
exactly the failure mode that makes naive PDF-to-text pipelines useless for
tabular knowledge.

This module intentionally does its own walk over Docling's item tree
(rather than using the packaged `llama-index-readers-docling` reader) so
we control exactly what metadata lands on each node — `source_file`,
`page_number`, `section`, `element_type` — which is the substrate the
citation-enforcing prompts (Stage 1 `generation/prompts.py`) and the
confidence gate (Stage 3) both depend on.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DocItemLabel
from docling_core.types.doc.document import PictureItem, TableItem, TextItem


@dataclass
class RawElement:
    """One layout element extracted from a PDF, before chunking."""

    text: str
    element_type: str  # "text" | "table" | "picture" | "heading"
    page_number: int | None
    section: str | None
    source_file: str


_LABEL_TO_TYPE = {
    DocItemLabel.TABLE: "table",
    DocItemLabel.PICTURE: "picture",
    DocItemLabel.SECTION_HEADER: "heading",
    DocItemLabel.TITLE: "heading",
}


def _page_number(item) -> int | None:
    prov = getattr(item, "prov", None)
    if prov:
        return prov[0].page_no
    return None


def _table_to_markdown(item: TableItem, doc) -> str:
    # Docling has changed export_to_markdown's signature across versions
    # (some take the parent doc, some don't) — support both.
    try:
        return item.export_to_markdown(doc)
    except TypeError:
        return item.export_to_markdown()


def _picture_caption(item: PictureItem, doc) -> str:
    try:
        text = item.caption_text(doc)
        if text:
            return text
    except AttributeError:
        pass
    captions = getattr(item, "captions", None) or []
    resolved = []
    for ref in captions:
        try:
            resolved.append(ref.resolve(doc).text)
        except Exception:  # nosec B112 - one unresolvable caption ref shouldn't drop the rest
            continue
    return " ".join(resolved)


@lru_cache(maxsize=1)
def _get_converter() -> DocumentConverter:
    # Our knowledge base PDFs already carry a text layer, so OCR is
    # unneeded — and Docling's default OCR engine (RapidOCR) eagerly
    # downloads model weights on first use, which fails in network
    # environments that can't reach modelscope.cn. Disabling it avoids
    # that entirely. Built once and cached: constructing a DocumentConverter
    # loads layout/table-structure models, which is too expensive to redo
    # per PDF.
    pipeline_options = PdfPipelineOptions(do_ocr=False)
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )


def parse_pdf(path: Path) -> list[RawElement]:
    """Parse a single PDF into a flat list of `RawElement`s in document order."""
    converter = _get_converter()
    result = converter.convert(str(path))
    doc = result.document

    elements: list[RawElement] = []
    current_section: str | None = None

    for item, _level in doc.iterate_items():
        label = getattr(item, "label", None)
        element_type = _LABEL_TO_TYPE.get(label, "text")

        if element_type == "heading":
            current_section = getattr(item, "text", None)

        if isinstance(item, TableItem):
            text = _table_to_markdown(item, doc)
        elif isinstance(item, PictureItem):
            text = _picture_caption(item, doc)
            if not text.strip():
                continue  # a picture with no extractable caption has nothing to retrieve on
        elif isinstance(item, TextItem):
            text = item.text
        else:
            continue

        if not text or not text.strip():
            continue

        elements.append(
            RawElement(
                text=text,
                element_type=element_type,
                page_number=_page_number(item),
                section=current_section,
                source_file=path.name,
            )
        )

    return elements


def parse_knowledge_base(directory: Path) -> list[RawElement]:
    """Parse every PDF under `directory` (recursively) into `RawElement`s.

    One malformed/unreadable PDF shouldn't take down ingestion for the rest
    of the knowledge base, so per-file failures are logged and skipped
    rather than raised.
    """
    elements: list[RawElement] = []
    for pdf_path in sorted(Path(directory).rglob("*.pdf")):
        try:
            elements.extend(parse_pdf(pdf_path))
        except Exception as exc:  # noqa: BLE001 - broad on purpose, see docstring
            print(f"[parser] skipping {pdf_path.name}: {exc!r}")
    return elements
