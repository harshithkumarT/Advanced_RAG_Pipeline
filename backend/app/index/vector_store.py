"""Semantic search over chunks, stored in ChromaDB."""

from pathlib import Path
from typing import Protocol

from app.models import Chunk, ScoredChunk

_BATCH = 256


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def make_embedder(settings) -> Embedder:
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _to_where(filters: dict | None) -> dict | None:
    if not filters:
        return None
    if len(filters) == 1:
        return dict(filters)
    return {"$and": [{key: value} for key, value in filters.items()]}


def _to_chunk(text: str, metadata: dict) -> Chunk:
    return Chunk(text=text, **metadata)


class VectorStore:
    def __init__(self, chroma_dir: Path, collection_name: str, embedder: Embedder):
        import chromadb
        from chromadb.config import Settings as ChromaSettings
        from langchain_chroma import Chroma

        Path(chroma_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(chroma_dir), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._store = Chroma(
            client=self._client,
            collection_name=collection_name,
            embedding_function=embedder,
            collection_metadata={"hnsw:space": "cosine"},
        )

    @property
    def _collection(self):
        return self._store._collection

    def add(self, chunks: list[Chunk]) -> None:
        for start in range(0, len(chunks), _BATCH):
            batch = chunks[start : start + _BATCH]
            self._store.add_texts(
                texts=[c.text for c in batch],
                metadatas=[c.model_dump(exclude={"text"}) for c in batch],
                ids=[c.chunk_id for c in batch],
            )

    def delete_document(self, doc_id: str) -> None:
        self._collection.delete(where={"doc_id": doc_id})

    def search(self, query: str, k: int, where: dict | None = None) -> list[ScoredChunk]:
        total = self.count()
        if total == 0:
            return []
        results = self._store.similarity_search_with_score(query=query, k=min(k, total), filter=_to_where(where))
        # Cosine distance -> similarity, so that higher is better everywhere in the pipeline.
        return [
            ScoredChunk(chunk=_to_chunk(document.page_content, document.metadata), score=1.0 - float(distance))
            for document, distance in results
        ]

    def all_chunks(self) -> list[Chunk]:
        stored = self._collection.get(include=["documents", "metadatas"])
        chunks = [_to_chunk(text, metadata) for text, metadata in zip(stored["documents"], stored["metadatas"])]
        return sorted(chunks, key=lambda c: c.chunk_id)

    def count(self) -> int:
        return self._collection.count()

    def count_document(self, doc_id: str) -> int:
        return len(self._collection.get(where={"doc_id": doc_id}, include=[])["ids"])

    def warm(self) -> None:
        """Load the embedding model now instead of on the first question."""
        self._store.embeddings.embed_query("warm up")

    def close(self) -> None:
        """Release the on-disk database (needed before the directory can be removed on Windows)."""
        system = getattr(self._client, "_system", None)
        if system is not None:
            try:
                system.stop()
            except Exception:  # best effort: the process is about to drop the client anyway
                pass
