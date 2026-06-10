"""Chunk the curated knowledge base, embed the chunks, and save a vector index.

The index is intentionally simple: a NumPy matrix of L2-normalized embeddings
plus a JSONL of chunk records. Cosine similarity is then a single dot product —
no external vector database needed, which keeps the project Windows-friendly.

Each chunk gets a stable citation id like ``cardiomegaly#2`` (source file stem +
paragraph ordinal) so the LLM layer can cite specific snippets.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from ..config import resolve_path
from ..utils import get_logger

logger = get_logger()


def chunk_markdown(text: str, source: str, chunk_size: int, overlap: int) -> list[dict]:
    """Split a KB markdown file into paragraph-sized chunks with citation ids."""
    title_match = re.search(r"^#\s+(.*)$", text, flags=re.MULTILINE)
    title = title_match.group(1).strip() if title_match else source

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[dict] = []
    ordinal = 0
    for para in paragraphs:
        if para.startswith("# "):  # the H1 title line on its own — skip
            continue
        words = para.split()
        if len(words) <= chunk_size:
            ordinal += 1
            chunks.append({"source": source, "ord": ordinal, "title": title, "text": para})
        else:  # rare: split an over-long paragraph with overlap
            step = max(1, chunk_size - overlap)
            for i in range(0, len(words), step):
                ordinal += 1
                seg = " ".join(words[i : i + chunk_size])
                chunks.append({"source": source, "ord": ordinal, "title": title, "text": seg})
    for c in chunks:
        c["id"] = f"{c['source']}#{c['ord']}"
    return chunks


def _load_embedder(model_name: str):
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model: %s", model_name)
    return SentenceTransformer(model_name)


def build_index(cfg) -> Path:
    kb_dir = resolve_path(cfg.rag.kb_dir)
    files = sorted(kb_dir.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"No .md files found in knowledge base {kb_dir}")

    chunks: list[dict] = []
    for f in files:
        chunks += chunk_markdown(
            f.read_text(encoding="utf-8"), f.stem, cfg.rag.chunk_size, cfg.rag.chunk_overlap
        )

    embedder = _load_embedder(cfg.rag.embed_model)
    texts = [f"{c['title']}: {c['text']}" for c in chunks]
    embeddings = embedder.encode(
        texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True
    ).astype("float32")

    index_dir = resolve_path(cfg.rag.index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "embeddings.npy", embeddings)
    with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    (index_dir / "meta.json").write_text(
        json.dumps(
            {
                "embed_model": cfg.rag.embed_model,
                "num_chunks": len(chunks),
                "dim": int(embeddings.shape[1]),
            },
            indent=2,
        )
    )
    logger.info("Indexed %d chunks from %d KB files -> %s", len(chunks), len(files), index_dir)
    return index_dir
