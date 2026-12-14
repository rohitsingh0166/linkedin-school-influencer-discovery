# LinkedIn School Influencer Discovery Tool

An AI-powered lead discovery and ranking application built to help K-12 education teams (such as EDXSO) discover recent LinkedIn conversations around a target phrase (e.g., `"K12 B2B Sales"`), extract and de-duplicate public commenters across posts, score school-ecosystem relevance using semantic embeddings and optional LLM reasoning, and export traceable CSV/JSON reports.

## Key Features (6-Stage Pipeline)

1. **Phrase Input:** Enter any target topic or phrase (default: `K12 B2B Sales`).
2. **Compliant Post Discovery (`discovery.py`):** Uses Apify's cookie-free `harvestapi/linkedin-post-search` actor (or cached/uploaded real Apify JSON datasets) to surface **5 recent LinkedIn posts** matching the phrase along with author, date, URL, and snippet.
3. **Commenter Extraction & De-duplication (`discovery.py`):** Extracts top-level commenters and non-author replies, normalizes profile URLs, de-duplicates individuals appearing across multiple posts, and preserves complete **post-to-commenter traceability**.
4. **AI Profile Analysis (`ranker.py`):** Surfaces `Name`, `LinkedIn profile URL`, `Current role`, `Organisation`, `Location` (explicitly marked `Not listed publicly` when absent — never fabricated), `School-ecosystem indicators`, `Relevance score`, and a grounded `Explanation`.
5. **Non-Keyword AI Ranking (`ranker.py`):** Uses `sentence-transformers/all-MiniLM-L6-v2` cosine similarity against five K-12 school-ecosystem persona prototypes, combined with optional batched Gemini (`gemini-2.5-flash`) or Groq (`openai/gpt-oss-120b` / `openai/gpt-oss-20b` / `qwen/qwen3.8-27b`) structured classification.
6. **Results & Export (`app.py`, `exporter.py`):** Interactive light-mode Streamlit dashboard with score/persona filtering, post-level drill-down, and downloadable **CSV** & **JSON** exports.

## Project Structure

```text
linkedin_school_discovery/
├── app.py                     # Streamlit UI implementing all 6 workflow stages
├── cli.py                     # CLI runner supporting phrase discovery & exports
├── discovery.py               # Apify live scraper, JSON loader & commenter deduplication
├── ranker.py                  # Semantic embedding + optional Gemini/Groq LLM ranker
├── exporter.py                # CSV & bidirectional JSON traceability exporters
├── data/
│   └── k12_b2b_sales_cache.json  # Real scraped Apify dataset for instant zero-cost testing
├── .streamlit/
│   └── config.toml            # Clean light-mode Streamlit theme
├── requirements.txt           # Python dependencies
├── render.yaml                # Render cloud deployment configuration
├── .env.example               # Environment variable template
├── README.md                  # Setup & usage guide
└── TECHNICAL_NOTE.md          # Architecture, ranking logic, LinkedIn API & privacy notes
```

## Local Setup & Run

1. **Install dependencies:**
   ```powershell
   python -m pip install -r requirements.txt
   ```
   *(On Windows environments where `pip.exe` or `streamlit.exe` wrappers are restricted by Application Control, invoke via `python -m pip` and `python -m streamlit`.)*

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your keys:
   ```env
   APIFY_API_TOKEN=your_apify_token_here
   GEMINI_API_KEY=optional_gemini_key_here
   GROQ_API_KEY=optional_groq_key_here
   ```
   - `APIFY_API_TOKEN` is required only for **Live Apify Search** mode.
   - **Cached Real Apify Run** mode works immediately offline at `$0.00` cost using real scraped LinkedIn data in `data/k12_b2b_sales_cache.json`.
   - When `GEMINI_API_KEY` and `GROQ_API_KEY` are omitted, ranking runs cleanly on local `all-MiniLM-L6-v2` semantic embeddings.

3. **Launch the UI or CLI:**
   **Streamlit Web UI:**
   ```powershell
   python -m streamlit run app.py
   ```
   **CLI Runner:**
   ```powershell
   python cli.py --phrase "K12 B2B Sales" --mode cached
   # Or live Apify run:
   python cli.py --phrase "K12 B2B Sales" --mode live
   ```
