"""Load the vector index and retrieve the most relevant knowledge-base chunks."""
from __future__ import annotations

import json

import numpy as np

from ..config import resolve_path
from ..utils import get_logger

logger = get_logger()


class Retriever:
    """Cosine-similarity retriever over the curated knowledge base."""

    def __init__(self, cfg):
        index_dir = resolve_path(cfg.rag.index_dir)
        emb_path = index_dir / "embeddings.npy"
        if not emb_path.exists():
            raise FileNotFoundError(
                f"RAG index not found in {index_dir}. Build it with scripts/06_build_rag.py."
            )
        self.embeddings = np.load(emb_path)
        self.chunks = [
            json.loads(line)
            for line in (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        meta = json.loads((index_dir / "meta.json").read_text())
        self.embed_model_name = meta["embed_model"]
        self._embedder = None

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embed_model_name)
        return self._embedder

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Return the top-k chunks (each with a cosine ``score``) for a query."""
        q = self.embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = self.embeddings @ q
        top = np.argsort(scores)[::-1][:top_k]
        results = []
        for i in top:
            chunk = dict(self.chunks[int(i)])
            chunk["score"] = float(scores[int(i)])
            results.append(chunk)
        return results

    def get_by_source(self, source: str) -> list[dict]:
        """Return all chunks from a given KB file (e.g. '01_limitations_and_disclaimer')."""
        return [dict(c) for c in self.chunks if c["source"] == source]
