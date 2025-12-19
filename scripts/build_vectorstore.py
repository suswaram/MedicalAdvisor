from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Allow running this script directly (so `medsafe/` is importable).
sys.path.append(str(Path(__file__).resolve().parents[1]))

from medsafe.config import DEFAULT_PATHS
from medsafe.corpus import load_corpus_from_raw_dir
from medsafe.rag import VectorStoreConfig, build_vectorstore


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a Chroma vector DB from downloaded OpenFDA labels")
    parser.add_argument(
        "--raw",
        type=str,
        default=str(DEFAULT_PATHS.raw_dir),
        help="Directory with raw OpenFDA label JSON files (default: data/raw)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(DEFAULT_PATHS.chroma_dir),
        help="Chroma persist directory (default: data/chroma)",
    )
    parser.add_argument(
        "--reset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reset (delete) the existing Chroma directory before rebuilding (default: true)",
    )
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=150)

    args = parser.parse_args()

    corpus = load_corpus_from_raw_dir(DEFAULT_PATHS.repo_root / args.raw)
    if not corpus:
        print("No corpus documents found. First run scripts/download_openfda_labels.py")
        return 1

    out_dir = DEFAULT_PATHS.repo_root / args.out
    if args.reset and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = VectorStoreConfig(persist_directory=out_dir)
    vs = build_vectorstore(corpus=corpus, config=cfg, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)

    print("Vector DB built.")
    print(f"- collection: {cfg.collection_name}")
    print(f"- persist dir: {cfg.persist_directory}")
    print(f"- chunks stored: {vs._collection.count()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
