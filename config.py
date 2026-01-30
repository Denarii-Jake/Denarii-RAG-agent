"""
Configuration management for the Agentic RAG system.
"""
import os
from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Anthropic
    anthropic_api_key: str

    # Pinecone
    pinecone_api_key: str
    pinecone_index_name: str = "client-documents"
    pinecone_environment: str = "us-east-1"

    # Apify
    apify_api_token: str

    # Firecrawl
    firecrawl_api_key: str | None = None

    # Embeddings
    embedding_model: str = "text-embedding-3-small"
    openai_api_key: str | None = None

    # Chunking defaults
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Agent defaults
    max_iterations: int = 10

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
