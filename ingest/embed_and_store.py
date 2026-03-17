"""
embed_and_store.py — Embeds chunks with sentence-transformers and stores in ChromaDB.

Usage:
    python ingest/embed_and_store.py [--config config.yaml] [--force]

    --force  Skip the re-ingest prompt and always re-ingest.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import yaml

# Ensure project root is on the path when run directly
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_embedder(model_name: str):
    from sentence_transformers import SentenceTransformer
    logger.info(f"Loading embedding model: {model_name}")
    return SentenceTransformer(model_name)


def get_chroma_client(persist_dir: str):
    import chromadb
    return chromadb.PersistentClient(path=persist_dir)


def collection_exists_and_has_data(client, collection_name: str) -> bool:
    try:
        col = client.get_collection(collection_name)
        return col.count() > 0
    except Exception:
        return False


def run_ingestion(config_path: str = "config.yaml", force: bool = False):
    config = load_config(config_path)

    pdf_path = config["pdf"]["path"]
    strategy = config["chunking"]["strategy"]
    collection_name = config["retrieval"]["collection_name"]
    model_name = config["embeddings"]["model"]
    vectordb_dir = str(ROOT / "vectordb")

    # -----------------------------------------------------------------------
    # Check for existing collection
    # -----------------------------------------------------------------------
    client = get_chroma_client(vectordb_dir)

    if not force and collection_exists_and_has_data(client, collection_name):
        print(
            f'\n⚠️  Collection "{collection_name}" already exists with data.'
        )
        answer = input("Re-ingest? This will replace all existing chunks. (y/n): ").strip().lower()
        if answer != "y":
            print("Skipping ingestion.")
            return

        # Delete and recreate
        client.delete_collection(collection_name)
        logger.info(f"Deleted existing collection: {collection_name}")

    # -----------------------------------------------------------------------
    # Parse PDF
    # -----------------------------------------------------------------------
    from ingest.parse_pdf import parse_pdf

    t0 = time.time()
    print(f"\n📄 Parsing PDF: {pdf_path}")
    pages = parse_pdf(str(ROOT / pdf_path))
    total_pages = len(pages)
    print(f"   ✓ {total_pages} pages parsed")

    # -----------------------------------------------------------------------
    # Chunk
    # -----------------------------------------------------------------------
    from ingest.chunkers import get_chunker

    print(f"\n✂️  Chunking with strategy: '{strategy}'")
    chunker = get_chunker(strategy, config)
    chunks = chunker.chunk(pages)
    total_chunks = len(chunks)
    print(f"   ✓ {total_chunks} chunks created")

    if total_chunks == 0:
        print("❌ No chunks produced. Check your PDF and chunking strategy.")
        return

    # -----------------------------------------------------------------------
    # Embed
    # -----------------------------------------------------------------------
    embedder = get_embedder(model_name)

    print(f"\n🔢 Embedding {total_chunks} chunks (model: {model_name})…")
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    print(f"   ✓ Embeddings done — shape: {embeddings.shape}")

    # -----------------------------------------------------------------------
    # Store in ChromaDB
    # -----------------------------------------------------------------------
    print(f"\n💾 Storing in ChromaDB collection: '{collection_name}'…")
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # ChromaDB requires string IDs
    ids = [f"chunk_{i}" for i in range(total_chunks)]
    metadatas = [c["metadata"] for c in chunks]
    # Convert all metadata values to str/int/float (ChromaDB requirement)
    safe_metadatas = []
    for m in metadatas:
        safe_metadatas.append({k: (str(v) if not isinstance(v, (int, float)) else v) for k, v in m.items()})

    # Insert in batches of 500
    BATCH = 500
    for start in range(0, total_chunks, BATCH):
        end = min(start + BATCH, total_chunks)
        collection.add(
            ids=ids[start:end],
            embeddings=embeddings[start:end].tolist(),
            documents=texts[start:end],
            metadatas=safe_metadatas[start:end],
        )
        print(f"   Stored batch {start}–{end}")

    elapsed = time.time() - t0
    print(
        f"\n✅ Ingestion complete!"
        f"\n   Pages   : {total_pages}"
        f"\n   Chunks  : {total_chunks}"
        f"\n   Strategy: {strategy}"
        f"\n   Time    : {elapsed:.1f}s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest OCPP PDF into ChromaDB")
    parser.add_argument(
        "--config", default="config.yaml", help="Path to config.yaml"
    )
    parser.add_argument(
        "--force", action="store_true", help="Force re-ingestion without prompting"
    )
    args = parser.parse_args()
    run_ingestion(config_path=args.config, force=args.force)
