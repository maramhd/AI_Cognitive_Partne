"""
Embedding generator for the AI Cognitive Partner.

Primary model: intfloat/multilingual-e5-small (384-dim, multilingual).
  - Document chunks are prefixed with "passage: "
  - Queries are prefixed with "query: "
  - Stored under E5_MODEL_DIR (project-local models/embeddings by default)

Fallback: a multilingual ONNX model via FastEmbed when the E5 runtime is unavailable.
The FastEmbed model cache defaults to ``models/embeddings/fastembed`` under the
project root; application startup pins it there to keep downloads off C:.

All embedding generation is local. No external API calls.
"""

import hashlib
import logging
import os
import re
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

import numpy as np

from src.document_processing.doc_processor import DocumentChunk

logger = logging.getLogger(__name__)

# Primary model configuration
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_E5_MODEL_DIR = (
    _PROJECT_ROOT / "models" / "embeddings" / "multilingual-e5-small"
)
E5_MODEL_DIR = os.getenv("E5_MODEL_DIR", str(_DEFAULT_E5_MODEL_DIR))
E5_MODEL_NAME = "intfloat/multilingual-e5-small"
E5_DIMENSION = 384

# Fallback model
BGE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
BGE_DIMENSION = 384
MULTILINGUAL_FASTEMBED_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
_DEFAULT_FASTEMBED_CACHE_DIR = _PROJECT_ROOT / "models" / "embeddings" / "fastembed"


@dataclass
class EmbeddedChunk:
    """Document chunk with its embedding vector."""
    chunk: DocumentChunk
    embedding: np.ndarray
    embedding_model: str

    def to_vector_db_format(self) -> Dict[str, Any]:
        return {
            "id": self.chunk.chunk_id,
            "vector": self.embedding.tolist(),
            "content": self.chunk.content,
            "source_file": self.chunk.source_file,
            "source_type": self.chunk.source_type,
            "page_number": self.chunk.page_number,
            "chunk_index": self.chunk.chunk_index,
            "start_char": self.chunk.start_char,
            "end_char": self.chunk.end_char,
            "metadata": self.chunk.metadata,
            "embedding_model": self.embedding_model,
        }


class EmbeddingGenerator:
    """
    Unified embedding generator.

    Uses multilingual-e5-small (transformers) by default.
    Falls back to a real multilingual FastEmbed ONNX model if E5 is unavailable.
    """

    def __init__(self, model_name: Optional[str] = None):
        self._backend: str = "unknown"
        self._model = None
        self._tokenizer = None
        self._fastembed_model = None
        self.embedding_dim: int = E5_DIMENSION
        self.embedding_model: str = E5_MODEL_NAME

        requested = model_name or os.getenv("EMBEDDING_MODEL")
        requested_name = requested.lower() if requested else ""

        if requested and (
            "hash" in requested_name or "deterministic" in requested_name
        ):
            self._init_hash_fallback()
        elif requested and "e5" in requested_name:
            if not self._init_e5():
                if not self._init_fastembed(MULTILINGUAL_FASTEMBED_MODEL):
                    raise RuntimeError(
                        "The configured E5 embedding model is unavailable and "
                        "the multilingual FastEmbed model could not be loaded. "
                        "Configure a local embedding model before using RAG."
                    )
        elif requested and "bge" in requested_name:
            if not self._init_fastembed(requested):
                raise RuntimeError(f"Could not load embedding model: {requested}")
        elif requested and "paraphrase-multilingual-minilm" in requested_name:
            if not self._init_fastembed(requested):
                raise RuntimeError(f"Could not load embedding model: {requested}")
        else:
            # Unconfigured developer/test environments can still use the
            # deterministic fallback. Normal application startup sets an
            # explicit multilingual model and fails visibly if it is missing.
            if not self._init_e5():
                if not self._init_fastembed(MULTILINGUAL_FASTEMBED_MODEL):
                    self._init_hash_fallback()

        if self._backend == "unknown":
            self._init_hash_fallback()

    # ------------------------------------------------------------------
    # E5 backend (transformers)
    # ------------------------------------------------------------------
    def _init_e5(self) -> bool:
        """Initialize multilingual-e5-small via transformers. Returns True on success."""
        try:
            import torch
            from transformers import AutoTokenizer, AutoModel

            model_dir = E5_MODEL_DIR
            if not os.path.isdir(model_dir):
                logger.warning(f"E5 model dir not found: {model_dir}")
                return False

            logger.info(f"Loading E5 embedding model from {model_dir}")
            self._tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self._model = AutoModel.from_pretrained(model_dir)
            self._model.eval()

            self._backend = "e5"
            self.embedding_model = E5_MODEL_NAME
            self.embedding_dim = E5_DIMENSION
            logger.info(f"E5 model loaded. Dimension: {self.embedding_dim}")
            return True

        except Exception as e:
            logger.warning(f"Failed to load E5 model: {e}")
            self._tokenizer = None
            self._model = None
            return False

    # ------------------------------------------------------------------
    # ONNX backend (fastembed)
    # ------------------------------------------------------------------
    def _init_fastembed(self, model_name: str) -> bool:
        """Initialize a FastEmbed model from its project-local H: cache."""
        try:
            from fastembed import TextEmbedding

            cache_dir = os.getenv(
                "FASTEMBED_CACHE_PATH", str(_DEFAULT_FASTEMBED_CACHE_DIR)
            )
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            logger.info(
                "Loading FastEmbed model %s from cache %s", model_name, cache_dir
            )
            self._fastembed_model = TextEmbedding(
                model_name=model_name,
                cache_dir=cache_dir,
            )
            sample = list(self._fastembed_model.embed(["test"]))[0]
            self.embedding_dim = len(sample)

            self._backend = "fastembed"
            self.embedding_model = model_name
            logger.info(
                "FastEmbed model loaded: %s (%s dimensions)",
                model_name,
                self.embedding_dim,
            )
            return True

        except Exception as e:
            logger.error("Failed to load FastEmbed model %s: %s", model_name, e)
            self._fastembed_model = None
            return False

    # ------------------------------------------------------------------
    # Embedding generation
    # ------------------------------------------------------------------
    def _e5_embed(self, texts: List[str], prefix: str) -> np.ndarray:
        """Generate E5 embeddings with the appropriate prefix."""
        import torch

        prefixed = [f"{prefix}{t}" for t in texts]
        inputs = self._tokenizer(
            prefixed, padding=True, truncation=True, return_tensors="pt", max_length=512
        )
        with torch.no_grad():
            outputs = self._model(**inputs)
        # Mean pooling
        embeddings = outputs.last_hidden_state.mean(dim=1)
        # L2 normalize
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings.numpy().astype(np.float32)

    def _fastembed_embed(self, texts: List[str]) -> np.ndarray:
        """Generate ONNX embeddings via FastEmbed."""
        embeddings = list(self._fastembed_model.embed(texts))
        return np.array(embeddings, dtype=np.float32)

    def _init_hash_fallback(self) -> bool:
        """Initialize a deterministic last-resort embedding backend when no model is available."""
        self._fastembed_model = None
        self._tokenizer = None
        self._model = None
        self._backend = "hash"
        self.embedding_model = "deterministic-hash-fallback"
        self.embedding_dim = E5_DIMENSION
        logger.warning("No embedding backend available; using deterministic hash fallback.")
        return True

    def _hash_embed(self, texts: List[str]) -> np.ndarray:
        """Create stable 384-dim embeddings from token hashes without external dependencies."""
        vectors = []
        for text in texts:
            values = np.zeros(self.embedding_dim, dtype=np.float32)
            if text and text.strip():
                text = re.sub(r"\s+", " ", text.lower())
                tokens = re.findall(r"[\w]+", text)
                if not tokens:
                    tokens = [text]
                for token in tokens:
                    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
                    index = int(digest[:8], 16) % self.embedding_dim
                    values[index] += 1.0
                norm = float(np.linalg.norm(values))
                if norm > 0:
                    values /= norm
            vectors.append(values)
        return np.vstack(vectors)

    def generate_embeddings(self, chunks: List[DocumentChunk]) -> List[EmbeddedChunk]:
        if not chunks:
            return []

        logger.info(f"Generating embeddings for {len(chunks)} chunks (backend={self._backend})")

        try:
            texts = [chunk.content for chunk in chunks]

            if self._backend == "e5":
                embeddings = self._e5_embed(texts, prefix="passage: ")
            elif self._backend == "fastembed":
                embeddings = self._fastembed_embed(texts)
            else:
                embeddings = self._hash_embed(texts)

            embedded_chunks = []
            for chunk, embedding in zip(chunks, embeddings):
                embedded_chunk = EmbeddedChunk(
                    chunk=chunk,
                    embedding=embedding,
                    embedding_model=self.embedding_model,
                )
                embedded_chunks.append(embedded_chunk)

            logger.info(f"Successfully generated {len(embedded_chunks)} embeddings")
            return embedded_chunks

        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            raise

    def generate_query_embedding(self, query_text: str) -> np.ndarray:
        if self._backend == "e5":
            embedding = self._e5_embed([query_text], prefix="query: ")
            return embedding[0]
        elif self._backend == "fastembed":
            embedding = self._fastembed_embed([query_text])
            return embedding[0]
        else:
            embedding = self._hash_embed([query_text])
            return embedding[0]

    def get_embedding_dimension(self) -> int:
        return self.embedding_dim

    def get_backend(self) -> str:
        return self._backend

    def get_model_name(self) -> str:
        return self.embedding_model

    def batch_generate_embeddings(
        self,
        chunks_batches: List[List[DocumentChunk]],
        batch_size: int = 32,
    ) -> List[List[EmbeddedChunk]]:
        all_embedded_batches = []
        for i, chunk_batch in enumerate(chunks_batches):
            logger.info(f"Processing batch {i + 1}/{len(chunks_batches)}")
            embedded_batch = []
            for j in range(0, len(chunk_batch), batch_size):
                sub_batch = chunk_batch[j : j + batch_size]
                embedded_sub_batch = self.generate_embeddings(sub_batch)
                embedded_batch.extend(embedded_sub_batch)
            all_embedded_batches.append(embedded_batch)
        return all_embedded_batches

    def unload(self) -> None:
        """Free model memory."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        self._fastembed_model = None
        logger.info("Embedding model unloaded")


if __name__ == "__main__":
    from src.document_processing.doc_processor import DocumentProcessor

    gen = EmbeddingGenerator()
    print(f"Backend: {gen.get_backend()}")
    print(f"Model: {gen.get_model_name()}")
    print(f"Dimension: {gen.get_embedding_dimension()}")

    doc_processor = DocumentProcessor()
    try:
        chunks = doc_processor.process_document("data/raft.pdf")
        embedded_chunks = gen.generate_embeddings(chunks[:5])
        if embedded_chunks:
            sample = embedded_chunks[0]
            print(f"Sample embedding shape: {sample.embedding.shape}")

        query_emb = gen.generate_query_embedding("What is the main topic?")
        print(f"Query embedding shape: {query_emb.shape}")
    except Exception as e:
        print(f"Error: {e}")
