"""
Document Ingestion Engine for the Agentic RAG System.

This module handles:
- Loading PDFs, DOCX, and TXT files from client_data/
- Chunking documents using RecursiveCharacterTextSplitter
- Generating embeddings and upserting to Pinecone
"""
import os
import logging
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    DirectoryLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from langchain.schema import Document

from config import get_settings

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentIngestionEngine:
    """Handles document loading, processing, and vector storage."""

    SUPPORTED_EXTENSIONS = {
        ".pdf": PyPDFLoader,
        ".docx": Docx2txtLoader,
        ".txt": TextLoader,
    }

    def __init__(
        self,
        client_id: str,
        data_dir: str = "client_data",
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ):
        """
        Initialize the ingestion engine.

        Args:
            client_id: Unique identifier for the client (used as namespace).
            data_dir: Directory containing client documents.
            chunk_size: Size of text chunks (default from settings).
            chunk_overlap: Overlap between chunks (default from settings).
        """
        self.settings = get_settings()
        self.client_id = client_id
        self.data_dir = Path(data_dir)
        self.chunk_size = chunk_size or self.settings.chunk_size
        self.chunk_overlap = chunk_overlap or self.settings.chunk_overlap

        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(
            model=self.settings.embedding_model,
            openai_api_key=self.settings.openai_api_key,
        )

        # Initialize Pinecone
        self.pc = Pinecone(api_key=self.settings.pinecone_api_key)
        self._ensure_index_exists()

    def _ensure_index_exists(self) -> None:
        """Create Pinecone index if it doesn't exist."""
        index_name = self.settings.pinecone_index_name

        existing_indexes = [idx.name for idx in self.pc.list_indexes()]

        if index_name not in existing_indexes:
            logger.info(f"Creating Pinecone index: {index_name}")
            self.pc.create_index(
                name=index_name,
                dimension=1536,  # OpenAI embedding dimension
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region=self.settings.pinecone_environment,
                ),
            )
            logger.info(f"Index {index_name} created successfully")
        else:
            logger.info(f"Using existing index: {index_name}")

    def load_documents(self) -> list[Document]:
        """
        Load all supported documents from the data directory.

        Returns:
            List of loaded Document objects with metadata.
        """
        documents = []

        if not self.data_dir.exists():
            logger.warning(f"Data directory not found: {self.data_dir}")
            return documents

        for file_path in self._iter_supported_files():
            try:
                loader_class = self.SUPPORTED_EXTENSIONS[file_path.suffix.lower()]
                loader = loader_class(str(file_path))
                docs = loader.load()

                # Add metadata
                for doc in docs:
                    doc.metadata.update({
                        "client_id": self.client_id,
                        "source_file": file_path.name,
                        "file_type": file_path.suffix.lower(),
                    })

                documents.extend(docs)
                logger.info(f"Loaded {len(docs)} pages from {file_path.name}")

            except Exception as e:
                logger.error(f"Failed to load {file_path}: {e}")

        logger.info(f"Total documents loaded: {len(documents)}")
        return documents

    def _iter_supported_files(self) -> Iterator[Path]:
        """Iterate over supported files in the data directory."""
        for ext in self.SUPPORTED_EXTENSIONS:
            yield from self.data_dir.glob(f"**/*{ext}")

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """
        Split documents into chunks using RecursiveCharacterTextSplitter.

        Args:
            documents: List of loaded documents.

        Returns:
            List of chunked Document objects.
        """
        chunks = self.text_splitter.split_documents(documents)

        # Add chunk index to metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i

        logger.info(
            f"Split {len(documents)} documents into {len(chunks)} chunks "
            f"(size={self.chunk_size}, overlap={self.chunk_overlap})"
        )
        return chunks

    def upsert_to_pinecone(self, chunks: list[Document]) -> int:
        """
        Generate embeddings and upsert chunks to Pinecone.

        Args:
            chunks: List of document chunks.

        Returns:
            Number of vectors upserted.
        """
        if not chunks:
            logger.warning("No chunks to upsert")
            return 0

        index_name = self.settings.pinecone_index_name

        # Create vector store and add documents
        vector_store = PineconeVectorStore.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            index_name=index_name,
            namespace=self.client_id,
        )

        logger.info(
            f"Upserted {len(chunks)} vectors to Pinecone "
            f"(index={index_name}, namespace={self.client_id})"
        )
        return len(chunks)

    def run(self) -> dict:
        """
        Execute the full ingestion pipeline.

        Returns:
            Dictionary with ingestion statistics.
        """
        logger.info(f"Starting ingestion for client: {self.client_id}")

        # Step 1: Load documents
        documents = self.load_documents()
        if not documents:
            return {
                "client_id": self.client_id,
                "documents_loaded": 0,
                "chunks_created": 0,
                "vectors_upserted": 0,
                "status": "no_documents_found",
            }

        # Step 2: Chunk documents
        chunks = self.chunk_documents(documents)

        # Step 3: Upsert to Pinecone
        vectors_count = self.upsert_to_pinecone(chunks)

        result = {
            "client_id": self.client_id,
            "documents_loaded": len(documents),
            "chunks_created": len(chunks),
            "vectors_upserted": vectors_count,
            "status": "success",
        }

        logger.info(f"Ingestion complete: {result}")
        return result


def ingest_client_documents(
    client_id: str,
    data_dir: str = "client_data",
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> dict:
    """
    Convenience function to run document ingestion.

    Args:
        client_id: Unique client identifier.
        data_dir: Path to documents directory.
        chunk_size: Optional chunk size override.
        chunk_overlap: Optional chunk overlap override.

    Returns:
        Ingestion statistics dictionary.
    """
    engine = DocumentIngestionEngine(
        client_id=client_id,
        data_dir=data_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return engine.run()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest client documents to Pinecone")
    parser.add_argument(
        "--client-id",
        required=True,
        help="Unique identifier for the client",
    )
    parser.add_argument(
        "--data-dir",
        default="client_data",
        help="Directory containing documents (default: client_data)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Size of text chunks (default: from settings)",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=None,
        help="Overlap between chunks (default: from settings)",
    )

    args = parser.parse_args()

    result = ingest_client_documents(
        client_id=args.client_id,
        data_dir=args.data_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    print(f"\nIngestion Results:")
    for key, value in result.items():
        print(f"  {key}: {value}")
