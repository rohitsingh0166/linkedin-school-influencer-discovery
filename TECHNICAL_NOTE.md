# Technical Note: LinkedIn School Influencer Discovery Tool

## 1. System Architecture & Data Flow

The system is modularized into four focused components:

1. **Discovery & Deduplication (`discovery.py`):**
   - Queries `harvestapi/linkedin-post-search` via `ApifyClient` (or parses uploaded/cached real Apify dataset JSON).
   - Fetches a small recent pool (`maxPosts=15` in live mode) and selects the **top 5 recent posts** prioritizing posts with active public comments so downstream commenter analysis is meaningful.
   - Separates `"type": "post"` and `"type": "comment"` objects (including non-author nested `replies`), maps comments back to parent posts via `postId` and `query.post`, normalizes LinkedIn profile URLs (stripping query params and trailing slashes), and merges repeat commenters across posts into unique `CommenterProfile` records with `appearances` and `post_urls`.

2. **AI Analysis & Ranking (`ranker.py`):**
   - **Semantic Embedding Classification (`all-MiniLM-L6-v2`):** Each commenter's public headline and comment snippets are encoded into normalized 384-dimensional embeddings and compared via cosine similarity against five K-12 persona prototypes (*School Consultant / Advisor*, *School Owner / Director / Trustee*, *Former Principal / Educator*, *Multi-School Group / Network*, and *K-12 EdTech / B2B Partner*) plus the active search phrase.
   - **Optional LLM Reasoning Layer:** When `GEMINI_API_KEY` or `GROQ_API_KEY` is provided, commenters are analyzed in batches of 15 via structured JSON generation (`gemini-2.5-flash` / Groq `openai/gpt-oss-120b` with fallbacks) to extract `current_role`, `organization`, `location`, `school_ecosystem_indicators`, `llm_score`, and a concise grounded `explanation`.
   - **Hybrid Score Formula:**
     - With LLM enabled: `min(100, 0.65 * llm_score + 0.35 * embedding_score + multi_post_bonus)`
     - Embeddings-only mode: calibrated semantic similarity score (`0–96`) + `multi_post_bonus` (`+4` per additional discovered post, capped at `+6`).
   - **Non-Fabrication Rule:** Because LinkedIn short comment payloads expose headlines (`actor.position`) rather than full structured work-history cards, missing `organization` or `location` fields are explicitly marked `"Not listed publicly"` rather than guessed.

3. **Traceable Export (`exporter.py`):**
   - Produces a flat tabular **CSV** (`linkedin_school_influencers.csv`) with `Traceable Post URLs` and `Comments Preview`.
   - Produces a structured **JSON** (`linkedin_school_influencers.json`) containing bidirectional traceability (`discovered_posts[].traceable_commenters` and `ranked_commenters[].appearances`).

4. **UI Layer (`app.py`):**
   - Clean light-mode Streamlit interface featuring live/cached/upload data source switching, score/persona/multi-post filtering, post-by-post drill-down, and one-click CSV/JSON downloads.

---

## 2. LinkedIn API Limitations & Compliance Approach

- **Official LinkedIn API Restrictions:** LinkedIn's official Marketing & Community Management APIs do not provide open public post-content search across arbitrary hashtags/phrases or third-party commenter enumeration without approved enterprise partner permissions and OAuth access to owned company pages.
- **No Auth Bypass / Cookie Scraping:** Automated headless browser scraping using personal LinkedIn session cookies (`li_at`), credential replay, or CAPTCHA-bypass tooling violates LinkedIn's Terms of Service and puts user accounts at risk.
- **Chosen Compliant Architecture:**
  - Uses a third-party, cookie-free public data provider (`harvestapi/linkedin-post-search` on Apify) operating strictly without user credentials.
  - Supports **Supplied / Cached Real JSON Datasets** (`data/k12_b2b_sales_cache.json` and UI file upload) so reviewers can validate the entire pipeline deterministically without spending paid scraping credits or automating browser logins.
- **Compliant Path to Production:**
  - Apply for LinkedIn's official Marketing / Community Management API partner tier for owned organizational content analytics, paired with licensed B2B data/enrichment providers under formal data-processing agreements (DPAs) rather than browser automation.
  - Enforce opt-out / suppression lists, bounded retention windows in an encrypted CRM store, and lawful B2B outreach disclosures under applicable privacy regulations (DPDP Act / GDPR).

---

## 3. Data Privacy & PII Responsibility

- Only publicly visible post metadata, comment text, display names, headlines, and public profile URLs returned by the search provider are processed.
- API credentials remain strictly local in `.env` (excluded from Git via `.gitignore`) or ephemeral password inputs in the UI session.
- No commenter records are persisted to an external database; data stays transient in session state unless the operator explicitly exports a CSV/JSON report.

---

## 4. Known Limitations & Next Improvements

- **Short Profile Payload Depth:** Cookie-free comment scraping provides the commenter's public headline (`position`) rather than complete multi-year employment history or city/state fields on every profile. Adding an optional compliant public-profile enrichment pass for top-10 leads would populate missing `location` and `organization` fields cleanly.
- **Search Recency vs. Comment Density Trade-off:** Some LinkedIn search hits have zero public comments; fetching a 15-post candidate pool before picking the top 5 active posts resolves this cleanly.
- **Cloud Container Memory (512 MB Free Tier):** Local runs use full 384-d `all-MiniLM-L6-v2` embeddings (~550 MB RSS with PyTorch). For memory-constrained 512 MB free containers (such as Render Free), `render.yaml` enables `LOW_MEMORY_MODE=true` using `requirements-render.txt` (`scikit-learn` TF-IDF n-gram semantic vectors + Groq/Gemini LLM classification), keeping memory comfortably under ~150 MB without dropping LLM reasoning quality.
