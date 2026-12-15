"""Pinecone-backed vector storage for the HR policy RAG assistant."""

from pinecone import Pinecone
from pinecone.exceptions import NotFoundException
from langchain_pinecone import PineconeVectorStore

from hr_assistant import config
from hr_assistant.embeddings import get_embeddings_model
from hr_assistant.logger import get_logger

logger = get_logger(__name__)


def _get_pinecone_index():
    """Connect to the configured Pinecone index."""
    if not config.PINECONE_API_KEY:
        raise ValueError(
            "Missing PINECONE_API_KEY. Add it to your .env file."
        )

    client = Pinecone(api_key=config.PINECONE_API_KEY)

    if not client.has_index(config.PINECONE_INDEX_NAME):
        raise ValueError(
            f"Pinecone index '{config.PINECONE_INDEX_NAME}' does not exist. "
            "Create it in the Pinecone Console with dimension "
            f"{config.PINECONE_DIMENSION} and metric 'cosine'."
        )

    return client.Index(config.PINECONE_INDEX_NAME)


def build_vector_store(chunks):
    """Embed chunks and upsert them into the configured Pinecone namespace.

    Existing vectors in this namespace are cleared first so force_rebuild
    does not create duplicate chunks.
    """
    if not chunks:
        raise ValueError("No document chunks were provided for indexing.")

    logger.info(
        "Embedding %d chunk(s) and uploading to Pinecone index '%s', "
        "namespace '%s'...",
        len(chunks),
        config.PINECONE_INDEX_NAME,
        config.PINECONE_NAMESPACE,
    )

    index = _get_pinecone_index()

    # Rebuild this namespace cleanly rather than appending duplicate chunks.
    # Serverless indexes return 404 if the namespace has not been created yet.
    try:
        index.delete(delete_all=True, namespace=config.PINECONE_NAMESPACE)
    except NotFoundException:
        logger.info(
            "Namespace '%s' does not exist yet in index '%s'; skipping delete.",
            config.PINECONE_NAMESPACE,
            config.PINECONE_INDEX_NAME,
        )

    embeddings_model = get_embeddings_model()
    vector_store = PineconeVectorStore(
        index=index,
        embedding=embeddings_model,
        namespace=config.PINECONE_NAMESPACE,
    )
    vector_store.add_documents(chunks)

    logger.info(
        "Uploaded %d chunk(s) to Pinecone index '%s'.",
        len(chunks),
        config.PINECONE_INDEX_NAME,
    )
    return vector_store


def load_vector_store():
    """Connect to an existing Pinecone index and namespace."""
    logger.info(
        "Connecting to Pinecone index '%s', namespace '%s'.",
        config.PINECONE_INDEX_NAME,
        config.PINECONE_NAMESPACE,
    )

    index = _get_pinecone_index()
    embeddings_model = get_embeddings_model()

    return PineconeVectorStore(
        index=index,
        embedding=embeddings_model,
        namespace=config.PINECONE_NAMESPACE,
    )


def vector_store_exists() -> bool:
    """Return True when the configured Pinecone namespace has vectors."""
    index = _get_pinecone_index()
    stats = index.describe_index_stats()
    namespaces = getattr(stats, "namespaces", None) or {}

    namespace_stats = namespaces.get(config.PINECONE_NAMESPACE)
    if namespace_stats is None:
        return False

    if isinstance(namespace_stats, dict):
        vector_count = namespace_stats.get("vector_count", 0)
    else:
        vector_count = getattr(namespace_stats, "vector_count", 0)

    return vector_count > 0


def get_retriever(vector_store, k: int = config.TOP_K_RESULTS):
    """Return a retriever that fetches the top-k matching policy chunks."""
    logger.info("Creating retriever with top_k=%d", k)
    return vector_store.as_retriever(search_kwargs={"k": k})
