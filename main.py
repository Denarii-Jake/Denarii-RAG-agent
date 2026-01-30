"""
FastAPI Wrapper for the Agentic RAG System.

Provides REST API endpoints for:
- Chat interactions with session management
- Document ingestion
- File uploads
- Web UI
"""
import os
import uuid
import shutil
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from agent import chat, session_store, SessionStore
from ingest_docs import ingest_client_documents

load_dotenv()

# Base directory
BASE_DIR = Path(__file__).parent
UPLOADS_DIR = BASE_DIR / "uploads"
TEMPLATES_DIR = BASE_DIR / "templates"

# Ensure uploads directory exists
UPLOADS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Request/Response Models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    """Request model for chat endpoint."""

    client_id: str = Field(..., description="Unique client identifier")
    message: str = Field(..., min_length=1, description="User message")
    session_id: str | None = Field(
        default=None,
        description="Session ID for conversation continuity. Auto-generated if not provided.",
    )


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""

    response: str = Field(..., description="Agent's response")
    client_id: str = Field(..., description="Client identifier")
    session_id: str = Field(..., description="Session identifier")


class IngestRequest(BaseModel):
    """Request model for document ingestion."""

    client_id: str = Field(..., description="Client identifier for namespace isolation")
    data_dir: str = Field(default="client_data", description="Directory with documents")
    chunk_size: int | None = Field(default=None, description="Chunk size override")
    chunk_overlap: int | None = Field(default=None, description="Chunk overlap override")


class IngestResponse(BaseModel):
    """Response model for document ingestion."""

    client_id: str
    documents_loaded: int
    chunks_created: int
    vectors_upserted: int
    status: str


class SessionHistoryResponse(BaseModel):
    """Response model for session history."""

    client_id: str
    session_id: str
    messages: list[dict[str, str]]


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str
    version: str


class UploadResponse(BaseModel):
    """Response model for file upload."""

    client_id: str
    files_uploaded: int
    filenames: list[str]
    status: str


# ---------------------------------------------------------------------------
# Application Setup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    print("Agentic RAG API starting up...")
    print(f"  - Templates: {TEMPLATES_DIR}")
    print(f"  - Uploads: {UPLOADS_DIR}")
    yield
    print("Agentic RAG API shutting down...")


app = FastAPI(
    title="Agentic RAG API",
    description="Multi-tenant RAG system with real-time social data integration",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files if directory exists
static_dir = BASE_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ---------------------------------------------------------------------------
# Web UI
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse, tags=["UI"])
async def serve_ui():
    """Serve the main web UI."""
    index_path = TEMPLATES_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return index_path.read_text()


# ---------------------------------------------------------------------------
# File Upload
# ---------------------------------------------------------------------------

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB


@app.post("/upload", response_model=UploadResponse, tags=["Upload"])
async def upload_files(
    client_id: str = Form(...),
    files: list[UploadFile] = File(...),
):
    """
    Upload documents for a specific client.

    Files are stored in a client-specific directory for later ingestion.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    # Create client upload directory
    client_dir = UPLOADS_DIR / client_id
    client_dir.mkdir(parents=True, exist_ok=True)

    uploaded_files = []

    for file in files:
        # Validate extension
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            continue

        # Validate file size
        file.file.seek(0, 2)
        size = file.file.tell()
        file.file.seek(0)

        if size > MAX_FILE_SIZE:
            continue

        # Save file
        safe_filename = "".join(
            c for c in file.filename if c.isalnum() or c in "._- "
        )
        file_path = client_dir / safe_filename

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        uploaded_files.append(safe_filename)

    if not uploaded_files:
        raise HTTPException(
            status_code=400,
            detail="No valid files uploaded. Allowed: PDF, DOCX, TXT (max 50MB)",
        )

    return UploadResponse(
        client_id=client_id,
        files_uploaded=len(uploaded_files),
        filenames=uploaded_files,
        status="success",
    )


# ---------------------------------------------------------------------------
# Chat Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check API health status."""
    return HealthResponse(status="healthy", version="1.0.0")


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat_endpoint(request: ChatRequest):
    """
    Send a message to the agentic RAG system.

    The agent will automatically:
    - Route to vector search for document-related queries
    - Route to Twitter search for real-time social queries
    - Use both tools when appropriate

    Session history is maintained for multi-turn conversations.
    """
    try:
        session_id = request.session_id or str(uuid.uuid4())

        response = chat(
            client_id=request.client_id,
            session_id=session_id,
            message=request.message,
        )

        return ChatResponse(
            response=response,
            client_id=request.client_id,
            session_id=session_id,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat processing error: {str(e)}")


@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_documents(request: IngestRequest):
    """
    Ingest documents for a specific client.

    Documents are loaded from the specified directory, chunked,
    embedded, and stored in Pinecone under the client's namespace.
    """
    try:
        result = ingest_client_documents(
            client_id=request.client_id,
            data_dir=request.data_dir,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
        )

        return IngestResponse(**result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion error: {str(e)}")


# ---------------------------------------------------------------------------
# Session Management
# ---------------------------------------------------------------------------

@app.get(
    "/sessions/{client_id}/{session_id}",
    response_model=SessionHistoryResponse,
    tags=["Sessions"],
)
async def get_session_history(client_id: str, session_id: str):
    """Get conversation history for a specific session."""
    session = session_store.get(client_id, session_id)

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    return SessionHistoryResponse(
        client_id=client_id,
        session_id=session_id,
        messages=session.get_history(),
    )


@app.delete("/sessions/{client_id}/{session_id}", tags=["Sessions"])
async def delete_session(client_id: str, session_id: str):
    """Delete a specific session and its history."""
    deleted = session_store.delete(client_id, session_id)

    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")

    return {"status": "deleted", "client_id": client_id, "session_id": session_id}


@app.post("/sessions/{client_id}/{session_id}/clear", tags=["Sessions"])
async def clear_session_history(client_id: str, session_id: str):
    """Clear conversation history for a session without deleting the session."""
    session = session_store.get(client_id, session_id)

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    session.clear_history()

    return {"status": "cleared", "client_id": client_id, "session_id": session_id}


# ---------------------------------------------------------------------------
# Streaming Endpoint
# ---------------------------------------------------------------------------

import asyncio


@app.post("/chat/stream", tags=["Chat"])
async def chat_stream_endpoint(request: ChatRequest):
    """
    Stream a chat response.

    Note: Full streaming requires LangGraph async streaming which
    can be added as an enhancement.
    """
    try:
        session_id = request.session_id or str(uuid.uuid4())

        response = chat(
            client_id=request.client_id,
            session_id=session_id,
            message=request.message,
        )

        async def generate():
            words = response.split()
            for word in words:
                yield f"data: {word} \n\n"
                await asyncio.sleep(0.02)
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "X-Session-ID": session_id,
                "X-Client-ID": request.client_id,
            },
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Streaming error: {str(e)}")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
