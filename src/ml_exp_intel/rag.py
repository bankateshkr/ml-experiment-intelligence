"""Heading-aware Markdown chunking + L2-normalized FAISS IndexFlatIP retriever."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from ml_exp_intel.schemas import RetrievedChunk

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def chunk_markdown(
    doc_id: str,
    title: str,
    text: str,
    max_chars: int = 700,
    overlap: int = 120,
) -> list[dict]:
    """Split Markdown by heading boundaries first, then apply sliding window with overlap."""
    sections = re.split(r"(?m)^(?=#{1,3}\s)", text.strip())
    chunks: list[dict] = []
    idx = 0

    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        if lines[0].startswith("#"):
            section_heading = lines[0].lstrip("# ").strip()
            body = "\n".join(lines[1:]).strip()
        else:
            section_heading = "Overview"
            body = sec

        if not body:
            continue

        start = 0
        while start < len(body):
            piece = body[start : start + max_chars].strip()
            if piece:
                chunks.append({
                    "doc_id": doc_id,
                    "chunk_id": f"{doc_id}#c{idx:03d}",
                    "title": title,
                    "section": section_heading,
                    "text": piece,
                    "content_hash": hashlib.sha256(piece.encode("utf-8")).hexdigest()[:12],
                })
                idx += 1
            if start + max_chars >= len(body):
                break
            start += max_chars - overlap

    return chunks


class FaissKnowledgeBase:
    """Local, deterministic FAISS vector index with exact cosine similarity (IndexFlatIP)."""

    def __init__(self, index_dir: str | Path = "data/index", model_name: str = DEFAULT_EMBED_MODEL):
        self.index_dir = Path(index_dir)
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[dict] = []

    def build_from_docs(
        self,
        docs_dir: str | Path = "data/docs",
        max_chars: int = 700,
        overlap: int = 120,
    ) -> int:
        docs_path = Path(docs_dir)
        md_files = sorted(docs_path.glob("*.md"))
        if not md_files:
            raise FileNotFoundError(f"No .md files found in {docs_path}")

        all_chunks: list[dict] = []
        for md_path in md_files:
            doc_id = md_path.stem
            raw = md_path.read_text(encoding="utf-8")
            first_line = raw.splitlines()[0].lstrip("# ").strip() if raw.strip() else doc_id
            all_chunks.extend(chunk_markdown(doc_id, first_line, raw, max_chars=max_chars, overlap=overlap))

        # Prepend title & section heading to text before embedding for richer semantic context
        texts_to_embed = [f"{c['title']} | {c['section']}\n{c['text']}" for c in all_chunks]
        embeddings = self.model.encode(
            texts_to_embed, normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_dir / "faiss.index"))
        with (self.index_dir / "chunks_meta.jsonl").open("w", encoding="utf-8") as f:
            for c in all_chunks:
                f.write(json.dumps(c) + "\n")

        manifest = {
            "embedding_model": self.model_name,
            "vector_dim": int(embeddings.shape[1]),
            "num_docs": len(md_files),
            "num_chunks": len(all_chunks),
            "max_chars": max_chars,
            "overlap": overlap,
        }
        (self.index_dir / "index_manifest.json").write_text(json.dumps(manifest, indent=2))

        self.index, self.chunks = index, all_chunks
        return len(all_chunks)

    def load(self) -> None:
        idx_file = self.index_dir / "faiss.index"
        meta_file = self.index_dir / "chunks_meta.jsonl"
        if not idx_file.exists() or not meta_file.exists():
            raise FileNotFoundError(f"Index not built yet in {self.index_dir}. Run scripts/build_index.py first.")
        self.index = faiss.read_index(str(idx_file))
        self.chunks = [
            json.loads(line)
            for line in meta_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def retrieve(self, query: str, top_k: int = 4, min_score: float = 0.25) -> list[RetrievedChunk]:
        if self.index is None:
            self.load()
        q_emb = self.model.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")
        scores, indices = self.index.search(q_emb, top_k)  # type: ignore[union-attr]

        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or float(score) < min_score:
                continue
            c = self.chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    doc_id=c["doc_id"],
                    chunk_id=c["chunk_id"],
                    title=c["title"],
                    section=c["section"],
                    text=c["text"],
                    score=round(float(score), 4),
                )
            )
        return results