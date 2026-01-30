"""
Agentic Brain - LangGraph State Machine for RAG.

This module implements the core agent logic with:
- Tool A (Vector_Search): Queries Pinecone for historical/static documents
- Tool B (Twitter_Search): Fetches real-time social context via Apify
- Tool C (Web_Research): Searches and scrapes web content via Firecrawl

Routing Logic:
- "latest", "recent", "trends" -> Twitter_Search
- "policies", "contracts", "files" -> Vector_Search
- "research", "how does X work", "examples of" -> Web_Research
- Complex queries -> Multiple tools
"""
import operator
import logging
from typing import Annotated, TypedDict, Literal
from dotenv import load_dotenv

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from pinecone import Pinecone

from config import get_settings
from twitter_connector import TwitterConnector
from client_config import get_client_twitter_config, get_client_handles

logger = logging.getLogger(__name__)

load_dotenv()


# ---------------------------------------------------------------------------
# State Definition
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    """State schema for the agentic workflow."""

    messages: Annotated[list[BaseMessage], operator.add]
    client_id: str
    session_id: str
    tool_calls_made: list[str]
    final_response: str | None


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def create_vector_search_tool(client_id: str):
    """
    Factory function to create a vector search tool bound to a specific client.

    Uses Pinecone namespaces for multi-tenant data isolation.
    """
    settings = get_settings()

    @tool
    def vector_search(query: str) -> str:
        """
        Search the client's document knowledge base for relevant information.

        Use this tool for questions about policies, contracts, files,
        historical data, internal documents, or any static client information.

        Args:
            query: The search query to find relevant documents.

        Returns:
            Relevant document excerpts with source information.
        """
        # Initialize Pinecone with namespace isolation
        pc = Pinecone(api_key=settings.pinecone_api_key)
        index = pc.Index(settings.pinecone_index_name)

        embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            openai_api_key=settings.openai_api_key,
        )

        # Create vector store scoped to client's namespace
        vector_store = PineconeVectorStore(
            index=index,
            embedding=embeddings,
            namespace=client_id,  # Multi-tenant isolation
        )

        # Perform similarity search
        docs = vector_store.similarity_search(query, k=5)

        if not docs:
            return f"No relevant documents found for query: '{query}'"

        # Format results with source attribution
        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source_file", "Unknown")
            chunk_idx = doc.metadata.get("chunk_index", "N/A")
            results.append(
                f"[Source {i}: {source} (chunk {chunk_idx})]\n{doc.page_content}"
            )

        return "\n\n---\n\n".join(results)

    return vector_search


def create_twitter_search_tool(client_id: str):
    """
    Factory function to create a Twitter search tool bound to a client.

    Uses client_config.py to determine default handles and keywords.
    """
    # Load client's Twitter configuration
    client_config = get_client_twitter_config(client_id)
    default_handles = client_config.get("handles", [])
    client_keywords = client_config.get("keywords", [])

    @tool
    def twitter_search(
        handle: str | None = None,
        topic: str | None = None,
        search_all_configured: bool = False,
    ) -> str:
        """
        Fetch recent tweets from Twitter/X handles configured for this client.

        Use this tool for questions about latest news, recent updates,
        trends, social media activity, or real-time information.

        Args:
            handle: Specific Twitter handle to search (without @).
                    If not provided, uses the client's configured handles.
            topic: Optional topic to filter tweets by relevance.
            search_all_configured: If True, search all configured handles
                                   (primary + competitors).

        Returns:
            Formatted recent tweets with timestamps.
        """
        connector = TwitterConnector()

        # Determine which handles to search
        if handle:
            handles_to_search = [handle.lstrip("@")]
        elif search_all_configured:
            handles_to_search = get_client_handles(client_id)
        elif default_handles:
            handles_to_search = default_handles[:2]  # Limit to first 2 by default
        else:
            return (
                "No Twitter handle specified and no default handles configured. "
                "Please specify a handle like '@elonmusk' or configure default "
                "handles in client_config.py"
            )

        all_tweets = []

        try:
            for h in handles_to_search:
                tweets = connector.fetch_recent_tweets(handle=h, max_tweets=20)
                all_tweets.extend(tweets)

            if not all_tweets:
                searched = ", ".join(f"@{h}" for h in handles_to_search)
                return f"No recent tweets found for {searched}"

            # Filter by topic if provided (user-specified takes priority)
            filter_terms = []
            if topic:
                filter_terms.append(topic.lower())

            # Also apply client's configured keywords
            filter_terms.extend(kw.lower() for kw in client_keywords)

            if filter_terms:
                all_tweets = [
                    t for t in all_tweets
                    if any(term in t.get("text", "").lower() for term in filter_terms)
                ]

            if not all_tweets and filter_terms:
                return (
                    f"Found tweets but none matched filters: {', '.join(filter_terms)}. "
                    "Try a broader search or different topic."
                )

            # Format results
            formatted = connector.format_tweets_for_context(all_tweets)
            return formatted

        except Exception as e:
            searched = ", ".join(f"@{h}" for h in handles_to_search)
            return f"Error fetching tweets for {searched}: {str(e)}"

    return twitter_search


def create_web_research_tool():
    """
    Factory function to create a Firecrawl-powered web research tool.

    This tool can search the web, scrape pages, and return clean markdown
    for the agent to analyze. Useful for researching tokenomics, whitepapers,
    competitor strategies, industry benchmarks, etc.
    """
    settings = get_settings()

    @tool
    def web_research(
        query: str,
        sites: list[str] | None = None,
        search_type: str = "general",
        max_results: int = 3,
    ) -> str:
        """
        Search the web and scrape relevant pages for research.

        Use this tool when you need to:
        - Research how other protocols/companies structured something
        - Find whitepapers, documentation, or technical specs
        - Look up industry benchmarks or best practices
        - Get current information not in the client's documents

        Args:
            query: The research query (e.g., "Uniswap V3 vesting schedule")
            sites: Optional list of domains to restrict search to
                   (e.g., ["docs.uniswap.org", "medium.com"])
            search_type: Type of research - "general", "tokenomics",
                        "whitepaper", "documentation", "news"
            max_results: Maximum number of pages to scrape (1-5)

        Returns:
            Scraped content in markdown format with source URLs.
        """
        if not settings.firecrawl_api_key:
            return (
                "Firecrawl API key not configured. "
                "Add FIRECRAWL_API_KEY to your .env file."
            )

        try:
            from firecrawl import FirecrawlApp

            app = FirecrawlApp(api_key=settings.firecrawl_api_key)

            # Build search query with site restrictions
            search_query = query

            # Add domain restrictions if specified
            if sites:
                site_filter = " OR ".join(f"site:{s}" for s in sites)
                search_query = f"({site_filter}) {query}"

            # Add search type context
            type_contexts = {
                "tokenomics": "tokenomics vesting schedule token distribution",
                "whitepaper": "whitepaper technical documentation",
                "documentation": "docs documentation guide",
                "news": "announcement news update",
            }

            if search_type in type_contexts:
                search_query = f"{search_query} {type_contexts[search_type]}"

            # Execute search with Firecrawl
            max_results = min(max(1, max_results), 5)

            search_result = app.search(
                query=search_query,
                params={
                    "limit": max_results,
                    "scrapeOptions": {
                        "formats": ["markdown"],
                        "onlyMainContent": True,
                    },
                },
            )

            if not search_result or not search_result.get("data"):
                return f"No results found for: {query}"

            # Format results
            formatted_results = []
            for i, result in enumerate(search_result.get("data", []), 1):
                url = result.get("url", "Unknown URL")
                title = result.get("metadata", {}).get("title", "Untitled")
                content = result.get("markdown", result.get("content", ""))

                # Truncate very long content
                if len(content) > 3000:
                    content = content[:3000] + "\n\n... [Content truncated]"

                formatted_results.append(
                    f"## Source {i}: {title}\n"
                    f"**URL:** {url}\n\n"
                    f"{content}"
                )

            return "\n\n---\n\n".join(formatted_results)

        except ImportError:
            return (
                "Firecrawl package not installed. "
                "Run: pip install firecrawl-py"
            )
        except Exception as e:
            logger.error(f"Firecrawl error: {e}")
            return f"Error performing web research: {str(e)}"

    return web_research


# ---------------------------------------------------------------------------
# Agent Node Functions
# ---------------------------------------------------------------------------

def should_continue(state: AgentState) -> Literal["tools", "end"]:
    """Determine whether to continue with tool execution or end."""
    messages = state["messages"]
    last_message = messages[-1]

    # If LLM made tool calls, continue to tool execution
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    return "end"


def create_agent_node(client_id: str):
    """Create the main agent reasoning node."""
    settings = get_settings()

    # Initialize Claude
    llm = ChatAnthropic(
        model="claude-sonnet-4-20250514",
        anthropic_api_key=settings.anthropic_api_key,
        temperature=0,
        max_tokens=4096,
    )

    # Create tools bound to this client
    vector_tool = create_vector_search_tool(client_id)
    twitter_tool = create_twitter_search_tool(client_id)
    web_research_tool = create_web_research_tool()
    tools = [vector_tool, twitter_tool, web_research_tool]

    # Bind tools to LLM
    llm_with_tools = llm.bind_tools(tools)

    # Get client's configured Twitter handles for context
    client_twitter_config = get_client_twitter_config(client_id)
    configured_handles = client_twitter_config.get("handles", [])
    configured_keywords = client_twitter_config.get("keywords", [])

    def agent_node(state: AgentState) -> dict:
        """Main agent reasoning node."""
        messages = state["messages"]

        # Build dynamic system message with client context
        handles_info = ""
        if configured_handles:
            handles_list = ", ".join(f"@{h}" for h in configured_handles)
            handles_info = f"\n\n**Configured Twitter handles for this client:** {handles_list}"

        keywords_info = ""
        if configured_keywords:
            keywords_info = f"\n**Auto-filter keywords:** {', '.join(configured_keywords)}"

        system_message = f"""You are an intelligent research assistant with access to three tools:

1. **vector_search**: Query the client's internal document database for information about
   policies, contracts, files, historical data, procedures, or any static organizational knowledge.

2. **twitter_search**: Fetch recent tweets from Twitter/X handles for real-time information
   about news, trends, announcements, or social media activity.
   - If the user doesn't specify a handle, the tool will use pre-configured handles.
   - You can specify a handle explicitly if the user mentions one.
   - Set search_all_configured=True to search all monitored accounts including competitors.{handles_info}{keywords_info}

3. **web_research**: Search and scrape the web for external research, documentation, whitepapers,
   and industry benchmarks. Use this to find how other companies/protocols have solved similar problems.
   - search_type options: "general", "tokenomics", "whitepaper", "documentation", "news"
   - Can restrict to specific sites (e.g., ["docs.uniswap.org", "ethereum.org"])
   - Returns clean markdown content with source URLs

## Tool Selection Logic:
- **vector_search**: "policy", "contract", "document", "file", "procedure", "internal", "our"
- **twitter_search**: "latest", "recent", "trending", "news", "updates", "social media", "@handle"
- **web_research**: "how does X work", "research", "examples of", "benchmark", "whitepaper",
  "what did [company] do", "industry standard", "best practices"
- Use MULTIPLE tools when the query requires both internal knowledge AND external research
- Example: "How should we structure our vesting? Look at what Uniswap did."
  -> Use vector_search (client's existing plans) + web_research (Uniswap's approach)

Be concise but thorough. Always cite sources with URLs when using web_research."""

        # Prepend system message if not present
        if not any(getattr(m, "type", None) == "system" for m in messages):
            from langchain_core.messages import SystemMessage
            messages = [SystemMessage(content=system_message)] + messages

        # Invoke LLM
        response = llm_with_tools.invoke(messages)

        return {"messages": [response]}

    return agent_node, tools


# ---------------------------------------------------------------------------
# Graph Construction
# ---------------------------------------------------------------------------

def create_agent_graph(client_id: str) -> StateGraph:
    """
    Build the LangGraph state machine for the agent.

    Args:
        client_id: Client identifier for multi-tenant data isolation.

    Returns:
        Compiled StateGraph ready for invocation.
    """
    # Create agent node and get tools
    agent_node, tools = create_agent_node(client_id)

    # Create tool node
    tool_node = ToolNode(tools)

    # Build graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)

    # Set entry point
    workflow.set_entry_point("agent")

    # Add edges
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "end": END,
        },
    )
    workflow.add_edge("tools", "agent")

    # Compile
    return workflow.compile()


# ---------------------------------------------------------------------------
# Session Manager
# ---------------------------------------------------------------------------

class ConversationSession:
    """Manages conversation history for a client session."""

    def __init__(self, client_id: str, session_id: str):
        self.client_id = client_id
        self.session_id = session_id
        self.messages: list[BaseMessage] = []
        self.graph = create_agent_graph(client_id)

    def chat(self, user_message: str) -> str:
        """
        Process a user message and return the agent's response.

        Args:
            user_message: The user's input message.

        Returns:
            The agent's response string.
        """
        # Add user message to history
        self.messages.append(HumanMessage(content=user_message))

        # Create initial state
        state = AgentState(
            messages=self.messages.copy(),
            client_id=self.client_id,
            session_id=self.session_id,
            tool_calls_made=[],
            final_response=None,
        )

        # Run the graph
        result = self.graph.invoke(state)

        # Extract final response
        final_messages = result["messages"]

        # Find the last AI message (non-tool-call response)
        response_content = ""
        for msg in reversed(final_messages):
            if isinstance(msg, AIMessage) and msg.content:
                if not (hasattr(msg, "tool_calls") and msg.tool_calls):
                    response_content = msg.content
                    break
                elif msg.content:
                    response_content = msg.content
                    break

        # Update conversation history with new messages
        self.messages = final_messages

        return response_content

    def get_history(self) -> list[dict]:
        """Get conversation history in a serializable format."""
        history = []
        for msg in self.messages:
            if isinstance(msg, HumanMessage):
                history.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                history.append({"role": "assistant", "content": msg.content})
        return history

    def clear_history(self) -> None:
        """Clear conversation history."""
        self.messages = []


# ---------------------------------------------------------------------------
# Session Store (In-Memory)
# ---------------------------------------------------------------------------

class SessionStore:
    """In-memory store for conversation sessions."""

    def __init__(self):
        self._sessions: dict[str, ConversationSession] = {}

    def get_or_create(self, client_id: str, session_id: str) -> ConversationSession:
        """Get existing session or create a new one."""
        key = f"{client_id}:{session_id}"
        if key not in self._sessions:
            self._sessions[key] = ConversationSession(client_id, session_id)
        return self._sessions[key]

    def get(self, client_id: str, session_id: str) -> ConversationSession | None:
        """Get existing session or None."""
        key = f"{client_id}:{session_id}"
        return self._sessions.get(key)

    def delete(self, client_id: str, session_id: str) -> bool:
        """Delete a session. Returns True if deleted."""
        key = f"{client_id}:{session_id}"
        if key in self._sessions:
            del self._sessions[key]
            return True
        return False


# Global session store
session_store = SessionStore()


# ---------------------------------------------------------------------------
# Main Interface
# ---------------------------------------------------------------------------

def chat(
    client_id: str,
    session_id: str,
    message: str,
) -> str:
    """
    Main entry point for chat interactions.

    Args:
        client_id: Client identifier for multi-tenant isolation.
        session_id: Session identifier for conversation continuity.
        message: User's message.

    Returns:
        Agent's response.
    """
    session = session_store.get_or_create(client_id, session_id)
    return session.chat(message)


if __name__ == "__main__":
    # Interactive testing
    import uuid

    client_id = "test_client"
    session_id = str(uuid.uuid4())

    print("Agentic RAG System - Interactive Mode")
    print(f"Client: {client_id} | Session: {session_id[:8]}...")
    print("Type 'quit' to exit, 'clear' to reset history\n")

    session = session_store.get_or_create(client_id, session_id)

    while True:
        try:
            user_input = input("You: ").strip()

            if user_input.lower() == "quit":
                break
            elif user_input.lower() == "clear":
                session.clear_history()
                print("History cleared.\n")
                continue
            elif not user_input:
                continue

            response = session.chat(user_input)
            print(f"\nAssistant: {response}\n")

        except KeyboardInterrupt:
            print("\nExiting...")
            break
