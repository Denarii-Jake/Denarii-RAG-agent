"""
Embedding utilities for the Agentic RAG system.
"""
from functools import lru_cache
from langchain_openai import OpenAIEmbeddings
from config import get_settings


@lru_cache()
def get_embedding_function() -> OpenAIEmbeddings:
    """
    Get a cached embedding function instance.

    Returns:
        OpenAIEmbeddings instance configured from settings.
    """
    settings = get_settings()
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        openai_api_key=settings.openai_api_key,
    )


def get_embedding(text: str) -> list[float]:
    """
    Generate embedding for a single text string.

    Args:
        text: Text to embed.

    Returns:
        Embedding vector as list of floats.
    """
    embeddings = get_embedding_function()
    return embeddings.embed_query(text)


def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for multiple texts.

    Args:
        texts: List of texts to embed.

    Returns:
        List of embedding vectors.
    """
    embeddings = get_embedding_function()
    return embeddings.embed_documents(texts)
