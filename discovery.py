import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from apify_client import ApifyClient
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

APIFY_ACTOR_ID = "harvestapi/linkedin-post-search"
DEFAULT_CACHE_PATH = Path("data/k12_b2b_sales_cache.json")


class DiscoveredPost(BaseModel):
    post_id: str
    post_url: str
    author_name: str
    author_url: str = ""
    author_headline: str = ""
    posted_at: str = ""
    posted_ago: str = ""
    snippet: str = ""
    full_text: str = ""
    likes_count: int = 0
    comments_count: int = 0
    extracted_comments_count: int = 0


class CommentAppearance(BaseModel):
    post_id: str
    post_url: str
    post_author: str = ""
    comment_text: str = ""
    commented_at: str = ""
    is_reply: bool = False


class CommenterProfile(BaseModel):
    profile_key: str
    name: str
    linkedin_url: str
    headline: str = ""
    picture_url: str = ""
    appearances: List[CommentAppearance] = Field(default_factory=list)
    post_urls: List[str] = Field(default_factory=list)
    post_count: int = 0


class DiscoveryResult(BaseModel):
    phrase: str
    source: str
    posts: List[DiscoveredPost]
    commenters: List[CommenterProfile]
    total_raw_items: int = 0
    total_raw_comments_matched: int = 0


def normalize_linkedin_url(url: Optional[str]) -> str:
    """Strip query params and trailing slash for consistent deduplication."""
    if not url:
        return ""
    cleaned = url.strip()
    try:
        parsed = urlparse(cleaned)
        if parsed.scheme and parsed.netloc:
            path = parsed.path.rstrip("/")
            return f"{parsed.scheme}://{parsed.netloc}{path}".lower()
    except Exception:
        pass
    return cleaned.split("?")[0].rstrip("/").lower()


def make_snippet(text: str, max_len: int = 240) -> str:
    collapsed = re.sub(r"\s+", " ", (text or "")).strip()
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max_len - 3].rstrip() + "..."


def _extract_comment_records(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collect top-level comments and non-author replies from raw Apify dataset items."""
    records: List[Dict[str, Any]] = []

    for item in items:
        if item.get("type") != "comment":
            continue

        post_id = str(item.get("postId") or "").strip()
        post_url = str((item.get("query") or {}).get("post") or "").strip()
        actor = item.get("actor") or {}

        if not actor.get("author", False):
            records.append(
                {
                    "post_id": post_id,
                    "post_url": post_url,
                    "comment_text": item.get("commentary") or "",
                    "commented_at": item.get("createdAt") or "",
                    "actor": actor,
                    "is_reply": False,
                }
            )

        for reply in item.get("replies") or []:
            reply_actor = reply.get("actor") or {}
            if reply_actor.get("author", False):
                continue
            records.append(
                {
                    "post_id": post_id or str(reply.get("postId") or "").strip(),
                    "post_url": post_url,
                    "comment_text": reply.get("commentary") or "",
                    "commented_at": reply.get("createdAt") or "",
                    "actor": reply_actor,
                    "is_reply": True,
                }
            )

    return records


def parse_apify_dataset(
    items: List[Dict[str, Any]],
    phrase: str,
    source: str,
    top_posts: int = 5,
) -> DiscoveryResult:
    """Parse flat Apify post+comment dataset into top posts and deduplicated commenters."""
    raw_posts = [item for item in items if item.get("type") == "post"]
    raw_comments = _extract_comment_records(items)

    # Map comments by post_id and normalized post_url
    comments_by_post_id: Dict[str, List[Dict[str, Any]]] = {}
    comments_by_post_url: Dict[str, List[Dict[str, Any]]] = {}

    for rec in raw_comments:
        pid = rec["post_id"]
        purl = normalize_linkedin_url(rec["post_url"])
        if pid:
            comments_by_post_id.setdefault(pid, []).append(rec)
        if purl:
            comments_by_post_url.setdefault(purl, []).append(rec)

    parsed_posts: List[DiscoveredPost] = []
    for post in raw_posts:
        post_id = str(post.get("id") or post.get("entityId") or "").strip()
        post_url = str(post.get("linkedinUrl") or "").strip()
        norm_post_url = normalize_linkedin_url(post_url)

        matched_comments = comments_by_post_id.get(post_id) or comments_by_post_url.get(norm_post_url) or []
        author = post.get("author") or {}
        posted_info = post.get("postedAt") or {}
        engagement = post.get("engagement") or {}
        full_text = post.get("content") or ""

        parsed_posts.append(
            DiscoveredPost(
                post_id=post_id,
                post_url=post_url,
                author_name=author.get("name") or "Unknown Author",
                author_url=author.get("linkedinUrl") or "",
                author_headline=author.get("info") or "",
                posted_at=posted_info.get("date") or "",
                posted_ago=posted_info.get("postedAgoShort") or "",
                snippet=make_snippet(full_text),
                full_text=full_text,
                likes_count=int(engagement.get("likes") or 0),
                comments_count=int(engagement.get("comments") or 0),
                extracted_comments_count=len(matched_comments),
            )
        )

    # Prioritize posts with extracted comments and most recent date, then keep top N
    parsed_posts.sort(
        key=lambda p: (
            1 if p.extracted_comments_count > 0 else 0,
            p.posted_at,
            p.extracted_comments_count,
        ),
        reverse=True,
    )
    selected_posts = parsed_posts[:top_posts]
    selected_ids = {p.post_id: p for p in selected_posts if p.post_id}
    selected_urls = {normalize_linkedin_url(p.post_url): p for p in selected_posts if p.post_url}

    # Extract and deduplicate commenters across the selected posts
    commenters_map: Dict[str, CommenterProfile] = {}
    matched_comment_total = 0

    for rec in raw_comments:
        post_obj = selected_ids.get(rec["post_id"]) or selected_urls.get(normalize_linkedin_url(rec["post_url"]))
        if not post_obj:
            continue

        matched_comment_total += 1
        actor = rec["actor"]
        raw_url = str(actor.get("linkedinUrl") or "").strip()
        norm_url = normalize_linkedin_url(raw_url)
        actor_id = str(actor.get("id") or "").strip()
        name = str(actor.get("name") or "").strip()

        if not name or (not norm_url and not actor_id):
            continue

        profile_key = norm_url or actor_id
        appearance = CommentAppearance(
            post_id=post_obj.post_id,
            post_url=post_obj.post_url,
            post_author=post_obj.author_name,
            comment_text=rec["comment_text"].strip(),
            commented_at=rec["commented_at"],
            is_reply=rec["is_reply"],
        )

        if profile_key not in commenters_map:
            commenters_map[profile_key] = CommenterProfile(
                profile_key=profile_key,
                name=name,
                linkedin_url=raw_url or f"https://www.linkedin.com/in/{actor_id}",
                headline=str(actor.get("position") or "").strip(),
                picture_url=str(actor.get("pictureUrl") or "").strip(),
                appearances=[appearance],
                post_urls=[post_obj.post_url],
                post_count=1,
            )
        else:
            existing = commenters_map[profile_key]
            existing.appearances.append(appearance)
            if post_obj.post_url not in existing.post_urls:
                existing.post_urls.append(post_obj.post_url)
                existing.post_count = len(existing.post_urls)
            if not existing.headline and actor.get("position"):
                existing.headline = str(actor.get("position")).strip()

    commenters = sorted(
        commenters_map.values(),
        key=lambda c: (c.post_count, len(c.appearances)),
        reverse=True,
    )

    return DiscoveryResult(
        phrase=phrase,
        source=source,
        posts=selected_posts,
        commenters=commenters,
        total_raw_items=len(items),
        total_raw_comments_matched=matched_comment_total,
    )


def fetch_from_apify(
    phrase: str,
    max_posts: int = 15,
    max_comments: int = 50,
    top_posts: int = 5,
    api_token: Optional[str] = None,
) -> DiscoveryResult:
    """Run compliant Apify LinkedIn Post Search actor for a phrase and parse results."""
    token = (api_token or os.getenv("APIFY_API_TOKEN") or "").strip()
    if not token:
        raise ValueError("APIFY_API_TOKEN is missing. Add it to .env or enter it in the sidebar.")

    client = ApifyClient(token)
    run_input = {
        "searchQueries": [phrase],
        "maxPosts": max_posts,
        "scrapeComments": True,
        "maxComments": max_comments,
        "commentsProfileScraperMode": "short",
        "postNestedComments": False,
        "postNestedReactions": False,
        "scrapeReactions": False,
    }

    run = client.actor(APIFY_ACTOR_ID).call(run_input=run_input)
    dataset_id = run.get("defaultDatasetId")
    if not dataset_id:
        raise RuntimeError("Apify actor run completed without a defaultDatasetId.")

    items = list(client.dataset(dataset_id).iterate_items())
    return parse_apify_dataset(
        items=items,
        phrase=phrase,
        source=f"Apify Live Run ({APIFY_ACTOR_ID})",
        top_posts=top_posts,
    )


def load_from_json_file(
    file_path: Path | str = DEFAULT_CACHE_PATH,
    phrase: str = "K12 B2B Sales",
    top_posts: int = 5,
) -> DiscoveryResult:
    """Load real scraped Apify JSON dataset from disk for zero-cost offline testing/demo."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Cached dataset not found at {path}")

    with path.open("r", encoding="utf-8") as f:
        items = json.load(f)

    if not isinstance(items, list):
        raise ValueError("Expected a JSON list of Apify post/comment objects.")

    return parse_apify_dataset(
        items=items,
        phrase=phrase,
        source=f"Cached Real Apify Dataset ({path.name})",
        top_posts=top_posts,
    )


def load_from_json_bytes(
    raw_bytes: bytes,
    phrase: str,
    source_name: str = "Uploaded Apify JSON",
    top_posts: int = 5,
) -> DiscoveryResult:
    """Parse real scraped Apify JSON bytes uploaded directly in the UI."""
    items = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(items, list):
        raise ValueError("Expected a JSON list of Apify post/comment objects.")

    return parse_apify_dataset(
        items=items,
        phrase=phrase,
        source=f"Supplied Real Dataset ({source_name})",
        top_posts=top_posts,
    )
