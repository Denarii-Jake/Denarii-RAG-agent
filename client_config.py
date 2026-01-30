"""
Client-specific configuration for the Agentic RAG system.

Define Twitter handles, keywords, and other settings per client.
"""
from typing import TypedDict


class ClientTwitterConfig(TypedDict, total=False):
    """Twitter monitoring configuration for a client."""

    # Primary handles to monitor (searched when user asks about "latest" without specifying)
    handles: list[str]

    # Competitor handles to track
    competitors: list[str]

    # Keywords/topics to filter by
    keywords: list[str]

    # Industry hashtags
    hashtags: list[str]


# ---------------------------------------------------------------------------
# Client Configurations
# ---------------------------------------------------------------------------

CLIENT_TWITTER_CONFIG: dict[str, ClientTwitterConfig] = {
    # Example: Tech startup client
    "acme_corp": {
        "handles": ["acikinocorporation", "AcmeCEO"],
        "competitors": ["competitor1", "competitor2"],
        "keywords": ["AI", "machine learning", "automation"],
        "hashtags": ["#AI", "#MLOps"],
    },

    # Example: Marketing agency client
    "marketing_agency": {
        "handles": ["agencyhandle", "agencyCEO"],
        "competitors": ["ogilvy", "wunderman"],
        "keywords": ["branding", "digital marketing", "campaigns"],
        "hashtags": ["#marketing", "#adtech"],
    },

    # Default fallback for unconfigured clients
    "default": {
        "handles": [],
        "competitors": [],
        "keywords": [],
        "hashtags": [],
    },
}


def get_client_twitter_config(client_id: str) -> ClientTwitterConfig:
    """
    Get Twitter configuration for a specific client.

    Args:
        client_id: The client identifier.

    Returns:
        ClientTwitterConfig for the client, or default if not configured.
    """
    return CLIENT_TWITTER_CONFIG.get(client_id, CLIENT_TWITTER_CONFIG["default"])


def get_client_handles(client_id: str) -> list[str]:
    """Get all monitored handles for a client (primary + competitors)."""
    config = get_client_twitter_config(client_id)
    return config.get("handles", []) + config.get("competitors", [])


def get_client_keywords(client_id: str) -> list[str]:
    """Get keywords to filter tweets for a client."""
    config = get_client_twitter_config(client_id)
    return config.get("keywords", [])
