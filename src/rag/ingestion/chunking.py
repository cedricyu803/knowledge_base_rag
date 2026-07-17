"""Turns the layout-aware elements produced by `parser.py` into LlamaIndex
`TextNode`s — the actual retrievable units.

The key design choice: prose and tables are chunked differently.
- Prose ("text"/"heading" elements) is split with `SentenceSplitter`
  (`chunk_size`, `chunk_overlap` are the parameters to tune), one document
  per element so a split never silently crosses a page or section boundary.
- Tables and pictures are never split. A table split across two nodes would
  retrieve a headerless fragment of rows with no way to know what the
  columns mean — layout-aware parsing is wasted if chunking throws that
  structure away again. Each table/picture becomes exactly one node.
"""

from __future__ import annotations

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode

from rag.ingestion.parser import RawElement

UNSPLITTABLE_TYPES = {"table", "picture"}


def build_nodes(
    elements: list[RawElement],
    chunk_size: int = 512,
    chunk_overlap: int = 50,
) -> list[TextNode]:
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    nodes: list[TextNode] = []

    for element in elements:
        metadata = {
            "source_file": element.source_file,
            "page_number": element.page_number,
            "section": element.section,
            "element_type": element.element_type,
        }

        if element.element_type in UNSPLITTABLE_TYPES:
            nodes.append(TextNode(text=element.text, metadata=metadata))
            continue

        doc = Document(text=element.text, metadata=metadata)
        nodes.extend(splitter.get_nodes_from_documents([doc]))

    return nodes
