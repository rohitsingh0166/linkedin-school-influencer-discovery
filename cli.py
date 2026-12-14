import argparse
from pathlib import Path

from discovery import DEFAULT_CACHE_PATH, fetch_from_apify, load_from_json_file
from exporter import export_csv_bytes, export_json_bytes
from ranker import analyze_and_rank_commenters


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LinkedIn School Influencer Discovery Tool (CLI)"
    )
    parser.add_argument(
        "--phrase",
        default="K12 B2B Sales",
        help='Target LinkedIn search phrase (default: "K12 B2B Sales")',
    )
    parser.add_argument(
        "--mode",
        choices=["cached", "live", "file"],
        default="cached",
        help="Data source: cached Apify dataset, live Apify scrape, or custom JSON file",
    )
    parser.add_argument(
        "--input-json",
        default=str(DEFAULT_CACHE_PATH),
        help="Path to Apify JSON dataset when --mode file or cached",
    )
    parser.add_argument("--max-posts", type=int, default=15)
    parser.add_argument("--max-comments", type=int, default=50)
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM layer and use embeddings only")
    parser.add_argument("--out-dir", default="outputs", help="Directory to save CSV & JSON reports")
    args = parser.parse_args()

    if args.mode == "live":
        discovery = fetch_from_apify(
            phrase=args.phrase,
            max_posts=args.max_posts,
            max_comments=args.max_comments,
            top_posts=5,
        )
    else:
        discovery = load_from_json_file(
            file_path=args.input_json,
            phrase=args.phrase,
            top_posts=5,
        )

    ranked = analyze_and_rank_commenters(
        commenters=discovery.commenters,
        phrase=args.phrase,
        use_llm=not args.no_llm,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "linkedin_school_influencers.csv"
    json_path = out_dir / "linkedin_school_influencers.json"

    csv_path.write_bytes(export_csv_bytes(ranked))
    json_path.write_bytes(
        export_json_bytes(
            phrase=discovery.phrase,
            source=discovery.source,
            posts=discovery.posts,
            ranked=ranked,
        )
    )

    print(f"Phrase: {discovery.phrase}")
    print(f"Source: {discovery.source}")
    print(f"Discovered Posts ({len(discovery.posts)}):")
    for idx, p in enumerate(discovery.posts, start=1):
        print(f"  {idx}. {p.author_name} ({p.posted_at[:10]}) -> {p.post_url}")

    print(f"\nUnique Commenters: {len(ranked)} | Scoring: {ranked[0].scoring_method if ranked else 'N/A'}")
    print("Top 10 Ranked Influencers:")
    for c in ranked[:10]:
        print(
            f"  #{c.rank} [{c.relevance_score}] {c.name} | {c.current_role} | "
            f"{c.organization} | {c.linkedin_url} (Posts: {c.post_count})"
        )

    print(f"\nSaved CSV : {csv_path}")
    print(f"Saved JSON: {json_path}")


if __name__ == "__main__":
    main()
