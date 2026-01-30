"""
Live Social Connector - Twitter/X Integration via Apify.

This module handles:
- Triggering the Apify Twitter scraper actor
- Fetching recent tweets for a given handle
- Formatting tweets into searchable context blocks
"""
import logging
from datetime import datetime
from typing import Any

from apify_client import ApifyClient
from dotenv import load_dotenv

from config import get_settings

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TwitterConnector:
    """Handles Twitter/X data fetching via Apify actors."""

    # Apify actor for Twitter scraping
    ACTOR_ID = "apify/twitter-scraper-lite"

    def __init__(self):
        """Initialize the Twitter connector with Apify client."""
        self.settings = get_settings()
        self.client = ApifyClient(self.settings.apify_api_token)

    def fetch_recent_tweets(
        self,
        handle: str,
        max_tweets: int = 20,
        include_replies: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Fetch recent tweets for a specific Twitter/X handle.

        Args:
            handle: Twitter handle (without @).
            max_tweets: Maximum number of tweets to fetch.
            include_replies: Whether to include reply tweets.

        Returns:
            List of tweet dictionaries with text, timestamp, and metadata.
        """
        handle = handle.lstrip("@")

        logger.info(f"Fetching up to {max_tweets} tweets for @{handle}")

        # Prepare actor input
        run_input = {
            "handles": [handle],
            "tweetsDesired": max_tweets,
            "includeReplies": include_replies,
            "proxyConfiguration": {
                "useApifyProxy": True,
            },
        }

        try:
            # Run the actor synchronously
            run = self.client.actor(self.ACTOR_ID).call(run_input=run_input)

            # Fetch results from the dataset
            tweets = []
            for item in self.client.dataset(run["defaultDatasetId"]).iterate_items():
                tweets.append(self._normalize_tweet(item))

            logger.info(f"Retrieved {len(tweets)} tweets for @{handle}")
            return tweets

        except Exception as e:
            logger.error(f"Error fetching tweets for @{handle}: {e}")
            raise

    def _normalize_tweet(self, raw_tweet: dict) -> dict[str, Any]:
        """
        Normalize raw tweet data into a consistent format.

        Args:
            raw_tweet: Raw tweet data from Apify.

        Returns:
            Normalized tweet dictionary.
        """
        return {
            "id": raw_tweet.get("id") or raw_tweet.get("tweet_id"),
            "text": raw_tweet.get("text") or raw_tweet.get("full_text", ""),
            "author": raw_tweet.get("author", {}).get("userName")
            or raw_tweet.get("user", {}).get("screen_name", "unknown"),
            "created_at": raw_tweet.get("createdAt")
            or raw_tweet.get("created_at", ""),
            "retweet_count": raw_tweet.get("retweetCount")
            or raw_tweet.get("retweet_count", 0),
            "like_count": raw_tweet.get("likeCount")
            or raw_tweet.get("favorite_count", 0),
            "reply_count": raw_tweet.get("replyCount")
            or raw_tweet.get("reply_count", 0),
            "url": raw_tweet.get("url") or raw_tweet.get("tweet_url", ""),
            "is_retweet": raw_tweet.get("isRetweet", False),
            "is_reply": raw_tweet.get("isReply", False),
        }

    def format_tweets_for_context(
        self,
        tweets: list[dict[str, Any]],
        max_chars: int = 4000,
    ) -> str:
        """
        Format tweets into a searchable text block for the agent.

        Args:
            tweets: List of normalized tweet dictionaries.
            max_chars: Maximum characters for the output block.

        Returns:
            Formatted string of tweets with metadata.
        """
        if not tweets:
            return "No tweets found."

        formatted_parts = []
        total_chars = 0
        header = f"=== Recent Tweets ({len(tweets)} total) ===\n\n"
        total_chars += len(header)

        for i, tweet in enumerate(tweets, 1):
            # Format individual tweet
            tweet_block = self._format_single_tweet(tweet, i)
            block_len = len(tweet_block)

            # Check if we'd exceed max chars
            if total_chars + block_len > max_chars:
                formatted_parts.append(
                    f"\n... ({len(tweets) - i + 1} more tweets truncated)"
                )
                break

            formatted_parts.append(tweet_block)
            total_chars += block_len

        return header + "\n".join(formatted_parts)

    def _format_single_tweet(self, tweet: dict[str, Any], index: int) -> str:
        """Format a single tweet for display."""
        timestamp = tweet.get("created_at", "Unknown time")
        author = tweet.get("author", "unknown")
        text = tweet.get("text", "").replace("\n", " ").strip()

        # Engagement metrics
        likes = tweet.get("like_count", 0)
        retweets = tweet.get("retweet_count", 0)
        replies = tweet.get("reply_count", 0)

        # Tweet type indicator
        tweet_type = ""
        if tweet.get("is_retweet"):
            tweet_type = "[RT] "
        elif tweet.get("is_reply"):
            tweet_type = "[Reply] "

        return (
            f"[{index}] @{author} - {timestamp}\n"
            f"{tweet_type}{text}\n"
            f"   Likes: {likes} | Retweets: {retweets} | Replies: {replies}\n"
        )

    def search_tweets_by_keyword(
        self,
        keyword: str,
        max_tweets: int = 20,
    ) -> list[dict[str, Any]]:
        """
        Search for tweets containing a specific keyword.

        Note: This uses a different Apify actor for search functionality.

        Args:
            keyword: Search term or phrase.
            max_tweets: Maximum tweets to return.

        Returns:
            List of matching tweets.
        """
        logger.info(f"Searching tweets for keyword: '{keyword}'")

        # Use search-specific actor
        run_input = {
            "searchTerms": [keyword],
            "maxTweets": max_tweets,
            "proxyConfiguration": {
                "useApifyProxy": True,
            },
        }

        try:
            run = self.client.actor("apify/twitter-scraper").call(run_input=run_input)

            tweets = []
            for item in self.client.dataset(run["defaultDatasetId"]).iterate_items():
                tweets.append(self._normalize_tweet(item))

            logger.info(f"Found {len(tweets)} tweets for '{keyword}'")
            return tweets

        except Exception as e:
            logger.error(f"Error searching tweets for '{keyword}': {e}")
            raise


# Convenience function
def fetch_tweets(handle: str, max_tweets: int = 20) -> str:
    """
    Fetch and format recent tweets for a handle.

    Args:
        handle: Twitter handle (with or without @).
        max_tweets: Maximum tweets to fetch.

    Returns:
        Formatted tweets string.
    """
    connector = TwitterConnector()
    tweets = connector.fetch_recent_tweets(handle, max_tweets)
    return connector.format_tweets_for_context(tweets)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Fetch recent tweets")
    parser.add_argument("handle", help="Twitter handle to fetch")
    parser.add_argument(
        "--max-tweets",
        type=int,
        default=20,
        help="Maximum tweets to fetch (default: 20)",
    )
    parser.add_argument(
        "--include-replies",
        action="store_true",
        help="Include reply tweets",
    )

    args = parser.parse_args()

    result = fetch_tweets(args.handle, args.max_tweets)
    print(result)
