"""Step 4: store chunk embeddings in a local FAISS index so we can search them later."""

import os
from langchain_community.vectorstores import FAISS

from hr_assistant import config
from hr_assistant.embeddings import get_embeddings_model
from hr_assistant.logger import get_logger

logger = get_logger(__name__)


def build_vector_store(chunks, index_path: str = config.FAISS_INDEX_PATH):
    """Embed every chunk and save it to a local FAISS index."""
    logger.info(
        "Embedding %d chunk(s) and building FAISS index at '%s'...",
        len(chunks),
        index_path,
    )
    embeddings_model = get_embeddings_model()
    vector_store = FAISS.from_documents(chunks, embedding=embeddings_model)
    os.makedirs(index_path, exist_ok=True)
    vector_store.save_local(index_path)
    logger.info("Saved FAISS index to '%s'", index_path)
    return vector_store


def load_vector_store(index_path: str = config.FAISS_INDEX_PATH):
    """Load an existing local FAISS index from disk."""
    logger.info("Loading existing FAISS index from '%s'", index_path)
    embeddings_model = get_embeddings_model()
    return FAISS.load_local(
        index_path,
        embeddings=embeddings_model,
        allow_dangerous_deserialization=True,
    )


def vector_store_exists(index_path: str = config.FAISS_INDEX_PATH) -> bool:
    """Check if the local FAISS index files already exist on disk."""
    return (
        os.path.isfile(os.path.join(index_path, "index.faiss"))
        and os.path.isfile(os.path.join(index_path, "index.pkl"))
    )


def get_retriever(vector_store, k: int = config.TOP_K_RESULTS):
    """Turn a vector store into a retriever
    that returns the top-k matching chunks."""
    logger.info("Creating retriever with top_k=%d", k)
    return vector_store.as_retriever(search_kwargs={"k": k})
