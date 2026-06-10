"""Chunk + embed the curated knowledge base into a local vector index."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config


def main():
    ap = argparse.ArgumentParser(description="Build the RAG vector index from the knowledge base.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--override", "-o", action="append", default=[], help="key=value config override")
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)

    from src.rag.build_index import build_index

    build_index(cfg)


if __name__ == "__main__":
    main()
