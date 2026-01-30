"""
Vector Search Tool - Pinecone integration for document retrieval.
"""
from typing import Any
from langchain_core.tools import BaseTool
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone
from pydantic import Field

from config import get_settings


class VectorSearchTool(BaseTool):
    """Tool for searching client documents in Pinecone."""

    name: str = "vector_search"
    description: str = """Search the client's document knowledge base for relevant information.
Use this tool for questions about policies, contracts, files, historical data,
internal documents, procedures, or any static client information."""

    client_id: str = Field(..., description="Client ID for namespace isolation")

    def _run(self, query: str) -> str:
        """Execute vector search against Pinecone."""
        settings = get_settings()

        pc = Pinecone(api_key=settings.pinecone_api_key)
        index = pc.Index(settings.pinecone_index_name)

        embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            openai_api_key=settings.openai_api_key,
        )

        vector_store = PineconeVectorStore(
            index=index,
            embedding=embeddings,
            namespace=self.client_id,
        )

        docs = vector_store.similarity_search(query, k=5)

        if not docs:
            return f"No relevant documents found for query: '{query}'"

        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source_file", "Unknown")
            chunk_idx = doc.metadata.get("chunk_index", "N/A")
            results.append(
                f"[Source {i}: {source} (chunk {chunk_idx})]\n{doc.page_content}"
            )

        return "\n\n---\n\n".join(results)

    async def _arun(self, query: str) -> str:
        """Async version - falls back to sync."""
        return self._run(query)
