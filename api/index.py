"""
Vercel Serverless Entry Point for Agentic RAG API.

This module adapts the FastAPI application for Vercel's serverless environment.
"""
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from mangum import Mangum

# Import from parent modules
from config import get_settings
from agent import chat, session_store
from ingest_docs import ingest_client_documents


# ---------------------------------------------------------------------------
# Request/Response Models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    client_id: str = Field(..., description="Unique client identifier")
    message: str = Field(..., min_length=1, description="User message")
    session_id: str | None = Field(default=None)


class ChatResponse(BaseModel):
    response: str
    client_id: str
    session_id: str


class IngestRequest(BaseModel):
    client_id: str
    data_dir: str = Field(default="client_data")
    chunk_size: int | None = None
    chunk_overlap: int | None = None


class IngestResponse(BaseModel):
    client_id: str
    documents_loaded: int
    chunks_created: int
    vectors_upserted: int
    status: str


# ---------------------------------------------------------------------------
# Application Setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Agentic RAG API",
    description="Multi-tenant RAG system with real-time social data integration",
    version="1.0.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# UI Template (Embedded for Serverless)
# ---------------------------------------------------------------------------

UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Agentic RAG Console</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <script>
        tailwind.config = {
            theme: {
                extend: {
                    fontFamily: { sans: ['Inter', 'system-ui', 'sans-serif'] },
                    colors: {
                        dark: {
                            100: '#ececf1', 400: '#acacbe', 500: '#8e8ea0',
                            600: '#565869', 700: '#40414f', 800: '#343541',
                            900: '#202123', 950: '#0d0d0f',
                        },
                        accent: { DEFAULT: '#6366f1', hover: '#4f46e5' }
                    }
                }
            }
        }
    </script>
    <style>
        body { font-family: 'Inter', sans-serif; }
        .message-enter { animation: messageEnter 0.3s ease-out; }
        @keyframes messageEnter {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        .typing-indicator span { animation: typing 1.4s infinite; }
        .typing-indicator span:nth-child(2) { animation-delay: 0.2s; }
        .typing-indicator span:nth-child(3) { animation-delay: 0.4s; }
        @keyframes typing {
            0%, 80%, 100% { transform: scale(0.8); opacity: 0.5; }
            40% { transform: scale(1); opacity: 1; }
        }
    </style>
</head>
<body class="bg-dark-900 text-dark-100 min-h-screen">
    <div class="flex h-screen">
        <aside class="w-72 bg-dark-950 border-r border-dark-700 flex flex-col">
            <div class="p-4 border-b border-dark-700">
                <div class="flex items-center gap-3">
                    <div class="w-9 h-9 rounded-lg bg-gradient-to-br from-accent to-purple-500 flex items-center justify-center">
                        <svg class="w-5 h-5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z"/>
                        </svg>
                    </div>
                    <div>
                        <h1 class="font-semibold text-white">Agentic RAG</h1>
                        <p class="text-xs text-dark-400">AI Research Console</p>
                    </div>
                </div>
            </div>
            <div class="p-4 border-b border-dark-700">
                <label class="block text-xs font-medium text-dark-400 mb-2">Client Workspace</label>
                <input type="text" id="clientId" value="default_client"
                    class="w-full px-3 py-2 bg-dark-800 border border-dark-600 rounded-lg text-sm text-white focus:outline-none focus:border-accent">
            </div>
            <div class="flex-1"></div>
            <div class="p-4 border-t border-dark-700">
                <div class="flex items-center justify-between text-xs">
                    <span class="text-dark-400">Session</span>
                    <button onclick="newSession()" class="text-accent hover:text-accent-hover">New</button>
                </div>
                <p id="sessionDisplay" class="text-dark-500 text-xs mt-1 font-mono truncate"></p>
            </div>
        </aside>
        <main class="flex-1 flex flex-col">
            <div id="messagesContainer" class="flex-1 overflow-y-auto p-6 space-y-4">
                <div class="max-w-3xl mx-auto text-center py-12">
                    <div class="w-16 h-16 mx-auto mb-6 rounded-2xl bg-gradient-to-br from-accent/20 to-purple-500/20 flex items-center justify-center">
                        <svg class="w-8 h-8 text-accent" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z"/>
                        </svg>
                    </div>
                    <h2 class="text-2xl font-semibold text-white mb-2">How can I help you today?</h2>
                    <p class="text-dark-400 max-w-md mx-auto">Ask about your documents, request social media insights, or research industry benchmarks.</p>
                </div>
            </div>
            <div class="border-t border-dark-700 p-4">
                <div class="max-w-3xl mx-auto">
                    <form id="chatForm" class="relative">
                        <textarea id="messageInput" rows="1"
                            class="w-full px-4 py-3 pr-12 bg-dark-800 border border-dark-600 rounded-xl text-white placeholder-dark-500 resize-none focus:outline-none focus:border-accent"
                            placeholder="Ask about your documents or request live data..."
                            onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();document.getElementById('chatForm').dispatchEvent(new Event('submit'));}"
                        ></textarea>
                        <button type="submit" id="sendBtn"
                            class="absolute right-2 bottom-2 p-2 bg-accent hover:bg-accent-hover text-white rounded-lg transition-colors disabled:opacity-50">
                            <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 19l9 2-9-18-9 18 9-2zm0 0v-8"/>
                            </svg>
                        </button>
                    </form>
                    <p class="text-xs text-dark-500 mt-2 text-center">Powered by Claude 3.5 Sonnet</p>
                </div>
            </div>
        </main>
    </div>
    <script>
        let sessionId = crypto.randomUUID();
        let isProcessing = false;
        document.getElementById('sessionDisplay').textContent = sessionId.slice(0, 8) + '...';

        function newSession() {
            sessionId = crypto.randomUUID();
            document.getElementById('sessionDisplay').textContent = sessionId.slice(0, 8) + '...';
            document.getElementById('messagesContainer').innerHTML = `
                <div class="max-w-3xl mx-auto text-center py-12">
                    <h2 class="text-2xl font-semibold text-white mb-2">New conversation started</h2>
                </div>`;
        }

        document.getElementById('chatForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const input = document.getElementById('messageInput');
            const message = input.value.trim();
            if (!message || isProcessing) return;

            const clientId = document.getElementById('clientId').value.trim() || 'default_client';
            input.value = '';
            addMessage(message, 'user');
            const typingId = showTyping();
            isProcessing = true;

            try {
                const response = await fetch('/api/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ client_id: clientId, session_id: sessionId, message })
                });
                const data = await response.json();
                removeTyping(typingId);
                addMessage(response.ok ? data.response : `Error: ${data.detail}`, response.ok ? 'assistant' : 'error');
            } catch (error) {
                removeTyping(typingId);
                addMessage(`Connection error: ${error.message}`, 'error');
            } finally {
                isProcessing = false;
            }
        });

        function addMessage(content, role) {
            const container = document.getElementById('messagesContainer');
            const welcome = container.querySelector('.text-center.py-12');
            if (welcome) welcome.remove();

            const div = document.createElement('div');
            div.className = `message-enter max-w-3xl mx-auto ${role === 'user' ? 'flex justify-end' : ''}`;
            const bg = role === 'user' ? 'bg-accent' : (role === 'error' ? 'bg-red-500/20' : 'bg-dark-800');
            div.innerHTML = `<div class="max-w-[85%] ${bg} text-white px-4 py-3 rounded-2xl"><div class="whitespace-pre-wrap">${content.replace(/</g,'&lt;').replace(/>/g,'&gt;')}</div></div>`;
            container.appendChild(div);
            container.scrollTop = container.scrollHeight;
        }

        function showTyping() {
            const container = document.getElementById('messagesContainer');
            const id = 'typing-' + Date.now();
            const div = document.createElement('div');
            div.id = id;
            div.className = 'message-enter max-w-3xl mx-auto';
            div.innerHTML = `<div class="bg-dark-800 px-4 py-3 rounded-2xl inline-block"><div class="typing-indicator flex gap-1"><span class="w-2 h-2 bg-dark-400 rounded-full"></span><span class="w-2 h-2 bg-dark-400 rounded-full"></span><span class="w-2 h-2 bg-dark-400 rounded-full"></span></div></div>`;
            container.appendChild(div);
            container.scrollTop = container.scrollHeight;
            return id;
        }

        function removeTyping(id) {
            const el = document.getElementById(id);
            if (el) el.remove();
        }
    </script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    """Serve the main web UI."""
    return UI_HTML


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "version": "1.0.0", "runtime": "vercel-serverless"}


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Send a message to the agentic RAG system."""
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
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")


@app.post("/api/ingest", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest):
    """Ingest documents for a specific client."""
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


# Vercel serverless handler
handler = Mangum(app, lifespan="off")
