import io
import json
from datetime import datetime, timezone
from typing import Dict, List

import pandas as pd

from discovery import DiscoveredPost
from ranker import RankedCommenter


def build_commenters_dataframe(ranked: List[RankedCommenter]) -> pd.DataFrame:
    """Convert ranked commenters into a clean tabular DataFrame with post traceability."""
    rows: List[Dict] = []
    for c in ranked:
        comment_snips = " || ".join(
            f"[{a.post_author}] {a.comment_text[:140]}"
            for a in c.appearances
            if a.comment_text
        )
        rows.append(
            {
                "Rank": c.rank,
                "Name": c.name,
                "Relevance Score": c.relevance_score,
                "Embedding Score": c.embedding_score,
                "LLM Score": c.llm_score if c.llm_score is not None else "",
                "Persona Category": c.persona_category,
                "Current Role": c.current_role,
                "Organization": c.organization,
                "Location": c.location,
                "School Ecosystem Indicators": "; ".join(c.school_ecosystem_indicators),
                "AI Explanation": c.explanation,
                "LinkedIn Profile URL": c.linkedin_url,
                "Posts Commented Count": c.post_count,
                "Traceable Post URLs": " | ".join(c.post_urls),
                "Comments Preview": comment_snips,
                "Raw Headline": c.headline,
                "Scoring Method": c.scoring_method,
            }
        )
    return pd.DataFrame(rows)


def export_csv_bytes(ranked: List[RankedCommenter]) -> bytes:
    df = build_commenters_dataframe(ranked)
    buf = io.StringIO()
    df.to_csv(buf, index=False, encoding="utf-8-sig")
    return buf.getvalue().encode("utf-8-sig")


def export_json_bytes(
    phrase: str,
    source: str,
    posts: List[DiscoveredPost],
    ranked: List[RankedCommenter],
) -> bytes:
    """Export complete JSON with bidirectional post <-> commenter traceability."""
    post_to_commenters: Dict[str, List[Dict[str, str]]] = {p.post_url: [] for p in posts}
    for c in ranked:
        for app in c.appearances:
            post_to_commenters.setdefault(app.post_url, []).append(
                {
                    "rank": c.rank,
                    "name": c.name,
                    "linkedin_url": c.linkedin_url,
                    "relevance_score": c.relevance_score,
                    "comment_text": app.comment_text,
                }
            )

    payload = {
        "metadata": {
            "search_phrase": phrase,
            "data_source": source,
            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            "posts_analyzed": len(posts),
            "unique_commenters": len(ranked),
        },
        "discovered_posts": [
            {
                **p.model_dump(),
                "traceable_commenters": post_to_commenters.get(p.post_url, []),
            }
            for p in posts
        ],
        "ranked_commenters": [c.model_dump() for c in ranked],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")