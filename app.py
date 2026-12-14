import html
import os
from datetime import datetime
from typing import Dict, List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from discovery import (
    DEFAULT_CACHE_PATH,
    DiscoveryResult,
    fetch_from_apify,
    load_from_json_bytes,
    load_from_json_file,
)
from exporter import build_commenters_dataframe, export_csv_bytes, export_json_bytes
from ranker import RankedCommenter, analyze_and_rank_commenters

load_dotenv()

st.set_page_config(
    page_title="LinkedIn School Influencer Discovery | EDXSO",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean light-mode CSS styling
st.markdown(
    """
    <style>
      .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
      }
      .block-container {
        padding-top: 2.2rem;
        padding-bottom: 2.5rem;
      }
      section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
      }
      .hero-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #1D4ED8;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 14px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      }
      .hero-title {
        font-size: 1.50rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 4px 0;
        letter-spacing: -0.01em;
      }
      .hero-subtitle {
        font-size: 0.94rem;
        color: #475569;
        margin: 0;
        line-height: 1.45;
      }
      .compliance-pill {
        display: inline-block;
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 3px 10px;
        margin-top: 10px;
      }
      .stage-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 16px;
      }
      .stage-chip {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 5px 10px;
        font-size: 0.76rem;
        font-weight: 600;
        color: #334155;
      }
      .stage-chip span {
        color: #1D4ED8;
        margin-right: 4px;
      }
      .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 14px 16px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
      }
      .metric-label {
        font-size: 0.75rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.03em;
      }
      .metric-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 2px;
      }
      .lead-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 10px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
      }
      .score-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 700;
      }
      .score-high {
        background: #DCFCE7;
        color: #166534;
        border: 1px solid #BBF7D0;
      }
      .score-mid {
        background: #FEF9C3;
        color: #854D0E;
        border: 1px solid #FEF08A;
      }
      .score-low {
        background: #F1F5F9;
        color: #475569;
        border: 1px solid #CBD5E1;
      }
      .tag-pill {
        display: inline-block;
        background: #F1F5F9;
        color: #334155;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.75rem;
        margin: 2px 4px 2px 0;
      }
      .trace-line {
        margin-top: 8px;
        padding-top: 8px;
        border-top: 1px solid #F1F5F9;
        font-size: 0.79rem;
        color: #475569;
      }
      .post-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 10px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _format_iso_date(iso_str: str) -> str:
    if not iso_str:
        return "Date not listed"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%d %b %Y")
    except Exception:
        return iso_str[:10]


def _score_class(score: float) -> str:
    if score >= 65:
        return "score-high"
    if score >= 40:
        return "score-mid"
    return "score-low"


@st.cache_data(ttl=3600, show_spinner=False)
def _load_cached_pipeline(
    phrase: str,
    use_llm: bool,
    has_llm_key: bool,
) -> tuple[DiscoveryResult, List[RankedCommenter]]:
    discovery_res = load_from_json_file(
        file_path=DEFAULT_CACHE_PATH,
        phrase=phrase,
        top_posts=5,
    )
    ranked_res = analyze_and_rank_commenters(
        commenters=discovery_res.commenters,
        phrase=phrase,
        use_llm=use_llm and has_llm_key,
    )
    return discovery_res, ranked_res


def _run_pipeline(
    phrase: str,
    mode: str,
    apify_token: str,
    max_posts: int,
    max_comments: int,
    uploaded_bytes: bytes | None,
    uploaded_name: str,
    use_llm: bool,
    gemini_key: str,
    groq_key: str,
) -> tuple[DiscoveryResult, List[RankedCommenter]]:
    if mode == "Live Apify Search (Real LinkedIn Scrape)":
        discovery_res = fetch_from_apify(
            phrase=phrase,
            max_posts=max_posts,
            max_comments=max_comments,
            top_posts=5,
            api_token=apify_token,
        )
    elif mode == "Upload Real Apify JSON":
        if not uploaded_bytes:
            raise ValueError("Please upload a valid Apify JSON dataset file.")
        discovery_res = load_from_json_bytes(
            raw_bytes=uploaded_bytes,
            phrase=phrase,
            source_name=uploaded_name or "uploaded.json",
            top_posts=5,
        )
    else:
        using_env_keys = (
            gemini_key == os.getenv("GEMINI_API_KEY", "")
            and groq_key == os.getenv("GROQ_API_KEY", "")
        )
        if using_env_keys:
            return _load_cached_pipeline(
                phrase=phrase,
                use_llm=use_llm,
                has_llm_key=bool(gemini_key.strip() or groq_key.strip()),
            )
        discovery_res = load_from_json_file(
            file_path=DEFAULT_CACHE_PATH,
            phrase=phrase,
            top_posts=5,
        )

    ranked_res = analyze_and_rank_commenters(
        commenters=discovery_res.commenters,
        phrase=phrase,
        gemini_api_key=gemini_key,
        groq_api_key=groq_key,
        use_llm=use_llm,
    )
    return discovery_res, ranked_res


# Header Banner & 6-Stage Pipeline Indicator
st.markdown(
    """
    <div class="hero-card">
      <div class="hero-title">LinkedIn School Influencer Discovery Tool</div>
      <p class="hero-subtitle">
        Discover recent LinkedIn posts, extract &amp; de-duplicate commenters, and rank K-12 school ecosystem decision-makers using semantic embeddings and LLM analysis.
      </p>
      <span class="compliance-pill">Compliant Public Discovery • Real LinkedIn Data Only • Post-to-Commenter Traceability</span>
    </div>
    <div class="stage-strip">
      <div class="stage-chip"><span>1</span>Phrase Input</div>
      <div class="stage-chip"><span>2</span>Top 5 Recent Posts</div>
      <div class="stage-chip"><span>3</span>De-duplicated Commenters</div>
      <div class="stage-chip"><span>4</span>Role &amp; Indicator Extraction</div>
      <div class="stage-chip"><span>5</span>Semantic + LLM Ranking</div>
      <div class="stage-chip"><span>6</span>Traceable CSV &amp; JSON</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Workflow Configuration
with st.sidebar:
    st.subheader("1. Discovery Configuration")
    phrase = st.text_input("Search Phrase", value="K12 B2B Sales", help="Target LinkedIn post search phrase.")

    data_mode = st.radio(
        "Data Source (Real LinkedIn Data)",
        options=[
            "Cached Real Apify Run (Instant / $0)",
            "Live Apify Search (Real LinkedIn Scrape)",
            "Upload Real Apify JSON",
        ],
        index=0,
    )

    uploaded_file = None
    max_posts = 15
    max_comments = 50
    has_env_apify = bool(os.getenv("APIFY_API_TOKEN", "").strip())
    apify_override_input = ""

    if data_mode == "Live Apify Search (Real LinkedIn Scrape)":
        if has_env_apify:
            st.caption("🔐 Apify token loaded securely from server environment (`.env`).")
            apify_override_input = st.text_input(
                "Override Apify Token (optional)",
                value="",
                type="password",
                placeholder="Leave blank to use configured token",
                help="Uses compliant Apify actor harvestapi/linkedin-post-search (~$0.10-$0.18 per run).",
            )
        else:
            apify_override_input = st.text_input(
                "Apify API Token",
                value="",
                type="password",
                placeholder="apify_api_...",
                help="Uses compliant Apify actor harvestapi/linkedin-post-search (~$0.10-$0.18 per run).",
            )
        col_p, col_c = st.columns(2)
        with col_p:
            max_posts = st.number_input("Fetch Pool", min_value=5, max_value=30, value=15, help="Candidate pool fetched before selecting top 5 recent posts with active comments.")
        with col_c:
            max_comments = st.number_input("Max Comments", min_value=10, max_value=100, value=50)
    elif data_mode == "Upload Real Apify JSON":
        uploaded_file = st.file_uploader("Upload Apify Dataset JSON", type=["json"])

    st.divider()
    st.subheader("2. AI Ranking Engine")
    has_env_gemini = bool(os.getenv("GEMINI_API_KEY", "").strip())
    has_env_groq = bool(os.getenv("GROQ_API_KEY", "").strip())
    use_llm = st.checkbox(
        "Enable LLM Classification & Enrichment",
        value=(has_env_gemini or has_env_groq),
        help="Combines all-MiniLM-L6-v2 semantic embeddings with Gemini or Groq structured reasoning when an API key is provided.",
    )
    gemini_override = ""
    groq_override = ""
    if use_llm:
        if has_env_gemini or has_env_groq:
            configured = [name for name, ok in (("Gemini", has_env_gemini), ("Groq", has_env_groq)) if ok]
            st.caption(f"🔐 Server LLM key active: **{', '.join(configured)}** (`.env`)")
        gemini_override = st.text_input(
            "Gemini API Key (optional)" if not has_env_gemini else "Override Gemini Key (optional)",
            value="",
            type="password",
        )
        groq_override = st.text_input(
            "Groq API Key (optional)" if not has_env_groq else "Override Groq Key (optional)",
            value="",
            type="password",
        )

    apify_token_input = apify_override_input.strip() or os.getenv("APIFY_API_TOKEN", "")
    gemini_input = gemini_override.strip() or os.getenv("GEMINI_API_KEY", "")
    groq_input = groq_override.strip() or os.getenv("GROQ_API_KEY", "")

    run_clicked = st.button("Run Discovery & AI Ranking", type="primary", use_container_width=True)

# Auto-load cached dataset on initial visit for immediate usability
if "discovery_res" not in st.session_state and DEFAULT_CACHE_PATH.exists():
    with st.spinner("Loading cached real Apify LinkedIn dataset & running semantic ranking..."):
        d_init, r_init = _run_pipeline(
            phrase="K12 B2B Sales",
            mode="Cached Real Apify Run (Instant / $0)",
            apify_token=apify_token_input,
            max_posts=15,
            max_comments=50,
            uploaded_bytes=None,
            uploaded_name="",
            use_llm=use_llm,
            gemini_key=os.getenv("GEMINI_API_KEY", ""),
            groq_key=os.getenv("GROQ_API_KEY", ""),
        )
        st.session_state["discovery_res"] = d_init
        st.session_state["ranked_res"] = r_init

if run_clicked:
    if not phrase.strip():
        st.error("Please enter a search phrase.")
    else:
        try:
            with st.spinner(f"Running discovery & semantic ranking for '{phrase.strip()}'..."):
                raw_bytes = uploaded_file.read() if uploaded_file is not None else None
                raw_name = uploaded_file.name if uploaded_file is not None else ""
                d_res, r_res = _run_pipeline(
                    phrase=phrase.strip(),
                    mode=data_mode,
                    apify_token=apify_token_input,
                    max_posts=int(max_posts),
                    max_comments=int(max_comments),
                    uploaded_bytes=raw_bytes,
                    uploaded_name=raw_name,
                    use_llm=use_llm,
                    gemini_key=gemini_input,
                    groq_key=groq_input,
                )
                st.session_state["discovery_res"] = d_res
                st.session_state["ranked_res"] = r_res
                st.success(f"Completed! Found {len(d_res.posts)} posts and {len(r_res)} unique commenters.")
        except Exception as exc:
            st.error(f"Pipeline error: {exc}")

discovery_res: DiscoveryResult | None = st.session_state.get("discovery_res")
ranked_res: List[RankedCommenter] = st.session_state.get("ranked_res") or []

if not discovery_res:
    st.info("Configure a data source in the sidebar and click **Run Discovery & AI Ranking**.")
    st.stop()

# Map post_url -> Post label ("Post #1 (Author)") for direct card traceability
post_label_map: Dict[str, str] = {
    p.post_url: f"Post #{idx} ({p.author_name})"
    for idx, p in enumerate(discovery_res.posts, start=1)
}

# KPI Summary Row
high_fit_count = sum(1 for c in ranked_res if c.relevance_score >= 65)
multi_post_count = sum(1 for c in ranked_res if c.post_count > 1)
engine_label = ranked_res[0].scoring_method if ranked_res else "N/A"

st.caption(f"**Active Query:** `{discovery_res.phrase}`  |  **Source:** {discovery_res.source}  |  **Scoring Engine:** `{engine_label}`")

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Recent Posts</div><div class="metric-value">{len(discovery_res.posts)}</div></div>', unsafe_allow_html=True)
with k2:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Matched Comments</div><div class="metric-value">{discovery_res.total_raw_comments_matched}</div></div>', unsafe_allow_html=True)
with k3:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Unique Commenters</div><div class="metric-value">{len(ranked_res)}</div></div>', unsafe_allow_html=True)
with k4:
    st.markdown(f'<div class="metric-card"><div class="metric-label">High-Fit Leads (&ge;65)</div><div class="metric-value">{high_fit_count}</div></div>', unsafe_allow_html=True)

st.write("")

tab_leads, tab_posts, tab_export, tab_method = st.tabs(
    [
        f"Ranked Influencers ({len(ranked_res)})",
        f"Discovered Posts ({len(discovery_res.posts)})",
        "Traceability & Export",
        "Ranking & Compliance",
    ]
)

# TAB 1: Ranked Influencers (Stages 4 & 5)
with tab_leads:
    f1, f2, f3, f4 = st.columns([2.2, 1.4, 2.0, 1.7])
    with f1:
        query_filter = st.text_input("Search Name, Role, Org, or Comment", value="", placeholder="e.g. consultant, principal, Texas...")
    with f2:
        min_score = st.slider("Min Relevance Score", min_value=0, max_value=95, value=0, step=5)
    with f3:
        categories = sorted({c.persona_category for c in ranked_res})
        selected_cats = st.multiselect("Persona Category", options=categories, default=categories)
    with f4:
        st.write("")
        only_multi = st.checkbox(f"Multi-Post ({multi_post_count})", value=False)

    q_lower = query_filter.strip().lower()
    filtered = [
        c
        for c in ranked_res
        if c.relevance_score >= min_score
        and c.persona_category in selected_cats
        and (not only_multi or c.post_count > 1)
        and (
            not q_lower
            or q_lower in c.name.lower()
            or q_lower in c.current_role.lower()
            or q_lower in c.organization.lower()
            or q_lower in c.location.lower()
            or q_lower in c.headline.lower()
            or any(q_lower in a.comment_text.lower() for a in c.appearances)
        )
    ]

    st.caption(f"Showing **{len(filtered)}** of **{len(ranked_res)}** de-duplicated LinkedIn commenters.")

    for c in filtered:
        safe_name = html.escape(c.name)
        safe_role = html.escape(c.current_role)
        safe_org = html.escape(c.organization)
        safe_loc = html.escape(c.location)
        safe_cat = html.escape(c.persona_category)
        safe_exp = html.escape(c.explanation)
        badge_cls = _score_class(c.relevance_score)
        pills_html = "".join(
            f'<span class="tag-pill">{html.escape(ind)}</span>'
            for ind in c.school_ecosystem_indicators
        )
        source_links_html = " &nbsp;•&nbsp; ".join(
            f'<a href="{html.escape(purl)}" target="_blank">{html.escape(post_label_map.get(purl, "LinkedIn Post"))} ↗</a>'
            for purl in c.post_urls
        )
        llm_part = f" • LLM: {c.llm_score}" if c.llm_score is not None else ""

        st.markdown(
            f"""
            <div class="lead-card">
              <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:12px; flex-wrap:wrap;">
                <div style="flex:1; min-width:260px;">
                  <strong style="font-size:1.05rem;">#{c.rank} {safe_name}</strong>
                  &nbsp;·&nbsp;<a href="{html.escape(c.linkedin_url)}" target="_blank">LinkedIn Profile ↗</a>
                  <div style="color:#475569; font-size:0.87rem; margin-top:3px;">
                    <strong>Role:</strong> {safe_role} &nbsp;|&nbsp;
                    <strong>Org:</strong> {safe_org} &nbsp;|&nbsp;
                    <strong>Location:</strong> {safe_loc}
                  </div>
                </div>
                <div style="text-align:right;">
                  <span class="score-badge {badge_cls}">Score: {c.relevance_score} / 100</span>
                  <div style="font-size:0.76rem; color:#64748B; margin-top:4px;">
                    {safe_cat} • Emb: {c.embedding_score}{llm_part} • Posts: {c.post_count}
                  </div>
                </div>
              </div>
              <div style="margin-top:8px;">{pills_html}</div>
              <div style="margin-top:8px; font-size:0.88rem; color:#1E293B;">
                <strong>Why they match:</strong> {safe_exp}
              </div>
              <div class="trace-line">
                <strong>Commented on:</strong> {source_links_html}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(f"Inspect raw headline & {len(c.appearances)} traceable comment(s) — {c.name}"):
            st.write(f"**Public Headline:** {c.headline or 'Not listed publicly'}")
            for idx, app in enumerate(c.appearances, start=1):
                reply_tag = " (Reply)" if app.is_reply else ""
                st.markdown(
                    f"**{idx}. On post by {app.post_author}** ({_format_iso_date(app.commented_at)}){reply_tag} — "
                    f"[Open Post ↗]({app.post_url})"
                )
                st.caption(f"“{app.comment_text}”")

# TAB 2: Discovered Posts (Stage 2)
with tab_posts:
    st.subheader(f"Top {len(discovery_res.posts)} Recent LinkedIn Posts Matching '{discovery_res.phrase}'")
    for idx, p in enumerate(discovery_res.posts, start=1):
        post_commenters = [
            c for c in ranked_res if any(a.post_url == p.post_url for a in c.appearances)
        ]
        author_link = (
            f'<a href="{html.escape(p.author_url)}" target="_blank">{html.escape(p.author_name)} ↗</a>'
            if p.author_url
            else html.escape(p.author_name)
        )
        st.markdown(
            f"""
            <div class="post-card">
              <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px;">
                <div>
                  <strong>Post #{idx} — {author_link}</strong>
                  <span style="color:#64748B; font-size:0.84rem;">({html.escape(_format_iso_date(p.posted_at))})</span>
                </div>
                <div>
                  <a href="{html.escape(p.post_url)}" target="_blank">View LinkedIn Post ↗</a>
                </div>
              </div>
              <div style="color:#475569; font-size:0.84rem; margin-top:3px;">{html.escape(p.author_headline)}</div>
              <p style="margin:10px 0 8px 0; color:#1E293B; font-size:0.92rem;">{html.escape(p.snippet)}</p>
              <div style="font-size:0.80rem; color:#64748B;">
                Likes: <strong>{p.likes_count}</strong> &nbsp;|&nbsp;
                Reported Comments: <strong>{p.comments_count}</strong> &nbsp;|&nbsp;
                Extracted Unique Commenters: <strong>{len(post_commenters)}</strong>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(f"See {len(post_commenters)} commenters linked to Post #{idx}"):
            if not post_commenters:
                st.write("No public comments extracted on this post.")
            else:
                for c in post_commenters:
                    st.markdown(
                        f"- **#{c.rank} [{c.relevance_score}] [{c.name}]({c.linkedin_url})** — {c.persona_category}"
                    )

# TAB 3: Traceability & Export (Stages 3 & 6)
with tab_export:
    st.subheader("Exports & Post-to-Commenter Traceability")
    csv_bytes = export_csv_bytes(ranked_res)
    json_bytes = export_json_bytes(
        phrase=discovery_res.phrase,
        source=discovery_res.source,
        posts=discovery_res.posts,
        ranked=ranked_res,
    )

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="Download Ranked CSV",
            data=csv_bytes,
            file_name="linkedin_school_influencers.csv",
            mime="text/csv",
            use_container_width=True,
            type="primary",
        )
    with d2:
        st.download_button(
            label="Download Traceable JSON",
            data=json_bytes,
            file_name="linkedin_school_influencers.json",
            mime="application/json",
            use_container_width=True,
        )

    st.markdown("#### Post → Commenter Traceability Summary")
    trace_rows = []
    for idx, p in enumerate(discovery_res.posts, start=1):
        linked = [c for c in ranked_res if any(a.post_url == p.post_url for a in c.appearances)]
        top_names = ", ".join(f"{c.name} ({c.relevance_score})" for c in linked[:3]) or "None"
        trace_rows.append(
            {
                "Post #": f"Post #{idx}",
                "Author": p.author_name,
                "Date": _format_iso_date(p.posted_at),
                "Unique Commenters": len(linked),
                "Top Ranked Commenters": top_names,
                "Post URL": p.post_url,
            }
        )
    st.dataframe(
        pd.DataFrame(trace_rows),
        use_container_width=True,
        hide_index=True,
        column_config={"Post URL": st.column_config.LinkColumn("Post URL")},
    )

    st.markdown("#### Full De-duplicated Commenters Table")
    df = build_commenters_dataframe(ranked_res)
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={"LinkedIn Profile URL": st.column_config.LinkColumn("LinkedIn Profile")},
    )

# TAB 4: Methodology & Compliance
with tab_method:
    st.markdown(
        """
        ### Architecture & Ranking Pipeline
        1. **Compliant Post Discovery:** Uses `harvestapi/linkedin-post-search` via Apify (no LinkedIn account cookies, no login automation, no CAPTCHA bypassing). Fetches a small recent pool and surfaces the **top 5 recent posts** prioritizing posts with real public comment engagement.
        2. **Cross-Post Commenter Extraction & De-duplication:** Extracts top-level commenters and non-author replies, normalizes `linkedin.com/in/...` URLs, and merges duplicate appearances across posts while preserving full `post_urls` traceability.
        3. **Non-Keyword AI Ranking (`ranker.py`):**
           - **Semantic Vector Similarity (`all-MiniLM-L6-v2`):** Encodes each commenter's public headline and comment text into dense 384-d embeddings and measures cosine similarity against five K-12 school ecosystem persona prototypes (*School Consultant / Advisor*, *School Owner / Director / Trustee*, *Former Principal / Educator*, *Multi-School Group / Network*, *K-12 EdTech / B2B Partner*) plus the active search phrase.
           - **Optional LLM Reasoning Layer:** When `GEMINI_API_KEY` or `GROQ_API_KEY` is supplied, batches commenters into structured JSON inference (`0.65 * LLM Score + 0.35 * Embedding Score + Multi-Post Boost`).
        4. **Strict Non-Fabrication Guarantee:** Missing employers, titles, or locations are explicitly marked `Not listed publicly` rather than guessed.
        """
    )
