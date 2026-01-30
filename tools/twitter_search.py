"""
Twitter Search Tool - Apify integration for real-time social data.
"""
from typing import Any
from langchain_core.tools import BaseTool
from pydantic import Field

from twitter_connector import TwitterConnector


class TwitterSearchTool(BaseTool):
    """Tool for fetching recent tweets via Apify."""

    name: str = "twitter_search"
    description: str = """Fetch recent tweets from a specific Twitter/X handle.
Use this tool for questions about latest news, recent updates, trends,
social media activity, or real-time information about a person or company."""

    def _run(self, handle: str, topic: str | None = None) -> str:
        """Execute Twitter search via Apify."""
        connector = TwitterConnector()

        try:
            tweets = connector.fetch_recent_tweets(handle=handle, max_tweets=20)

            if not tweets:
                return f"No recent tweets found for @{handle}"

            if topic:
                tweets = [
                    t for t in tweets
                    if topic.lower() in t.get("text", "").lower()
                ]

            return connector.format_tweets_for_context(tweets)

        except Exception as e:
            return f"Error fetching tweets for @{handle}: {str(e)}"

    async def _arun(self, handle: str, topic: str | None = None) -> str:
        """Async version - falls back to sync."""
        return self._run(handle, topic)
