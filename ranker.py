import json
import os
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from discovery import CommentAppearance, CommenterProfile

load_dotenv()

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
_EMBEDDER: Any = None

# Multi-aspect semantic prototypes (no exact-keyword-only matching)
TARGET_PROTOTYPES = {
    "School Consultant / Advisor": (
        "Independent school education consultant, K-12 instructional advisor, school improvement strategist, "
        "academic transformation partner, education consulting across multiple schools and districts."
    ),
    "School Owner / Director / Trustee": (
        "School founder, owner, trustee, chairman, managing director, education entrepreneur, edupreneur, "
        "school board governance, executive leadership of private schools, preschools, or K-12 academy chains."
    ),
    "Former Principal / Educator": (
        "Former school principal, head of school, superintendent, retired educator, former dean or teacher "
        "now mentoring school leaders or advising education institutions."
    ),
    "Multi-School Group / Network": (
        "Cluster manager, regional academic head, partnerships lead or network director working across "
        "multiple schools, school groups, charter networks, or international school chains."
    ),
    "K-12 EdTech / B2B Partner": (
        "K-12 EdTech business development, strategic school partnerships, B2B education sales, "
        "curriculum solutions specialist collaborating with schools and educational organizations."
    ),
}


class RankedCommenter(BaseModel):
    rank: int = 0
    name: str
    linkedin_url: str
    headline: str = ""
    current_role: str = "Not listed publicly"
    organization: str = "Not listed publicly"
    location: str = "Not listed publicly"
    school_ecosystem_indicators: List[str] = Field(default_factory=list)
    persona_category: str = "Unclear / Other"
    relevance_score: float = 0.0
    embedding_score: float = 0.0
    llm_score: Optional[float] = None
    explanation: str = ""
    post_count: int = 1
    post_urls: List[str] = Field(default_factory=list)
    appearances: List[CommentAppearance] = Field(default_factory=list)
    scoring_method: str = ""


def _get_embedder() -> Any:
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer

        try:
            _EMBEDDER = SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=True)
        except Exception:
            _EMBEDDER = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _EMBEDDER


def _build_profile_text(c: CommenterProfile) -> str:
    comments_preview = " | ".join(
        a.comment_text for a in c.appearances[:3] if a.comment_text
    )[:400]
    headline = c.headline or "No public headline"
    return f"Headline: {headline}. Recent comments: {comments_preview}"


def _compute_tfidf_signals(
    commenters: List[CommenterProfile], phrase: str
) -> List[Dict[str, Any]]:
    """Lightweight (~120MB RAM) semantic n-gram similarity for constrained 512MB cloud containers."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    proto_labels = list(TARGET_PROTOTYPES.keys())
    proto_texts = list(TARGET_PROTOTYPES.values()) + [
        f"Senior decision-maker, consultant, or influencer relevant to {phrase} in the K-12 school ecosystem."
    ]
    profile_texts = [_build_profile_text(c) for c in commenters]

    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    all_vecs = vec.fit_transform(proto_texts + profile_texts)
    proto_vecs = all_vecs[: len(proto_texts)]
    profile_vecs = all_vecs[len(proto_texts) :]
    sim_matrix = cosine_similarity(profile_vecs, proto_vecs).tolist()

    results: List[Dict[str, Any]] = []
    for row in sim_matrix:
        persona_sims = row[:-1]
        query_sim = row[-1]
        best_idx = max(range(len(persona_sims)), key=lambda idx: persona_sims[idx])
        best_sim = persona_sims[best_idx]
        combined_raw = 0.70 * best_sim + 0.30 * query_sim
        normalized = max(0.0, min(92.0, (combined_raw / 0.25) * 92.0))
        matched_labels = [
            proto_labels[i]
            for i, s in enumerate(persona_sims)
            if s >= max(0.04, best_sim * 0.65)
        ][:3]
        results.append(
            {
                "embedding_score": round(normalized, 1),
                "top_prototype": proto_labels[best_idx] if best_sim >= 0.03 else "General / Outside K-12 Ecosystem",
                "semantic_indicators": matched_labels,
            }
        )
    return results


def _compute_embedding_signals(
    commenters: List[CommenterProfile], phrase: str
) -> tuple[List[Dict[str, Any]], str]:
    """Compute semantic similarity via SentenceTransformers (or lightweight TF-IDF in 512MB mode)."""
    if not commenters:
        return [], EMBEDDING_MODEL_NAME

    low_mem = os.getenv("LOW_MEMORY_MODE", "").strip().lower() in ("1", "true", "yes")
    if low_mem:
        return _compute_tfidf_signals(commenters, phrase), "TF-IDF N-Gram Vectors"

    try:
        from sentence_transformers import util

        model = _get_embedder()
        proto_labels = list(TARGET_PROTOTYPES.keys())
        proto_texts = list(TARGET_PROTOTYPES.values()) + [
            f"Senior decision-maker, consultant, or influencer relevant to {phrase} in the K-12 school ecosystem."
        ]
        profile_texts = [_build_profile_text(c) for c in commenters]

        proto_embs = model.encode(proto_texts, normalize_embeddings=True)
        profile_embs = model.encode(profile_texts, normalize_embeddings=True)
        sim_matrix = util.cos_sim(profile_embs, proto_embs).cpu().tolist()

        results: List[Dict[str, Any]] = []
        for row in sim_matrix:
            persona_sims = row[:-1]
            query_sim = row[-1]
            best_idx = max(range(len(persona_sims)), key=lambda idx: persona_sims[idx])
            best_sim = persona_sims[best_idx]

            # Calibrate cosine similarity (~0.10..0.68) onto a nuanced 0..96 scale
            combined_raw = 0.65 * best_sim + 0.35 * query_sim
            normalized = max(0.0, min(96.0, ((combined_raw - 0.10) / 0.58) * 96.0))

            matched_labels = [
                proto_labels[i]
                for i, s in enumerate(persona_sims)
                if s >= max(0.24, best_sim - 0.05)
            ][:3]

            results.append(
                {
                    "embedding_score": round(normalized, 1),
                    "top_prototype": proto_labels[best_idx] if best_sim >= 0.22 else "General / Outside K-12 Ecosystem",
                    "semantic_indicators": matched_labels,
                }
            )
        return results, EMBEDDING_MODEL_NAME
    except (ImportError, MemoryError):
        return _compute_tfidf_signals(commenters, phrase), "TF-IDF N-Gram Vectors"


def _fallback_role_org_location(headline: str) -> Dict[str, str]:
    """Conservative text parser used when LLM extraction is unavailable. Never fabricates."""
    role = "Not listed publicly"
    org = "Not listed publicly"
    location = "Not listed publicly"

    if not headline:
        return {"role": role, "org": org, "location": location}

    parts = [p.strip() for p in re.split(r"\s*\|\s*", headline) if p.strip()]
    if parts:
        first = parts[0]
        at_match = re.search(r"^(.+?)\s+(?:at|@)\s+(.+)$", first, flags=re.IGNORECASE)
        dash_match = re.search(r"^(.+?)\s+[-–]\s+([A-Z][A-Za-z0-9&.,' ]{2,})$", first)
        if at_match:
            role = at_match.group(1).strip()
            org = at_match.group(2).strip(" @")
        elif dash_match and not re.search(r"\bIndia\b|\bUSA\b|\bUAE\b", dash_match.group(2)):
            role = dash_match.group(1).strip()
            org = dash_match.group(2).strip()
        else:
            role = first

        # Inspect trailing segments for explicit org ("at X") or explicit location ("City, ST" / country)
        for seg in parts[1:]:
            loc_match = re.search(r"\b([A-Za-z .]+,\s*[A-Z]{2}|India|USA|UK|UAE)\b", seg)
            if loc_match and location == "Not listed publicly":
                location = loc_match.group(0).strip()
            elif org == "Not listed publicly":
                seg_at = re.search(r"(?:at|@)\s+(.+)$", seg, flags=re.IGNORECASE)
                if seg_at:
                    org = seg_at.group(1).strip()

    def _clean_trim(val: str, limit: int) -> str:
        val = re.sub(r"\s+", " ", val).strip()
        if len(val) <= limit:
            return val
        cut = val[: limit - 3].rsplit(" ", 1)[0].rstrip(".,;:-")
        return (cut or val[: limit - 3]) + "..."

    return {
        "role": _clean_trim(role, 110),
        "org": _clean_trim(org, 90),
        "location": _clean_trim(location, 60),
    }


def _build_llm_prompt(batch: List[CommenterProfile], phrase: str) -> tuple[str, Dict[str, str]]:
    """Build token-compact prompt using short integer IDs to minimize latency and avoid TPM limits."""
    id_to_key: Dict[str, str] = {}
    payload = []
    for idx, c in enumerate(batch):
        sid = str(idx)
        id_to_key[sid] = c.profile_key
        top_comment = next((a.comment_text[:110] for a in c.appearances if a.comment_text), "")
        payload.append(
            {
                "id": sid,
                "n": c.name,
                "h": (c.headline or "Not provided")[:180],
                "c": top_comment,
                "p": c.post_count,
            }
        )

    prompt = (
        f'Target: "{phrase}" for EDXSO (K-12 school consulting). '
        'Analyze profiles strictly from h(headline) and c(comment). NEVER guess missing fields; use "Not listed publicly". '
        'Score 80-100: K-12 consultants/advisors, former principals, school owners/directors/trustees, multi-school leaders. '
        '55-79: K-12 EdTech sales/partnerships. 35-54: adjacent education. 0-34: unrelated/spam.\n'
        'Return ONLY JSON {"a":[{"id":"0","r":"role","o":"org","l":"location",'
        '"cat":"School Decision Maker|School Consultant / Advisor|Former Educator / Principal|Multi-School Network|K-12 EdTech / B2B Partner|Unrelated / Low Fit",'
        '"ind":["indicator"],"s":0,"e":"1-sentence grounded reason"}]}\n'
        f"Data:{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
    )
    return prompt, id_to_key


def _parse_json_response(raw_text: str, id_to_key: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    parsed = json.loads(text)
    items = parsed.get("a") or parsed.get("analyses") if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        return {}

    mapped: Dict[str, Dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("id") if item.get("id") is not None else item.get("profile_key") or "")
        pkey = id_to_key.get(sid) or sid
        if pkey not in id_to_key.values():
            continue
        mapped[pkey] = {
            "current_role": item.get("r") or item.get("current_role") or "Not listed publicly",
            "organization": item.get("o") or item.get("organization") or "Not listed publicly",
            "location": item.get("l") or item.get("location") or "Not listed publicly",
            "persona_category": item.get("cat") or item.get("persona_category") or "",
            "school_ecosystem_indicators": item.get("ind") or item.get("school_ecosystem_indicators") or [],
            "llm_score": item.get("s") if item.get("s") is not None else item.get("llm_score"),
            "explanation": item.get("e") or item.get("explanation") or "",
        }
    return mapped


def _call_gemini_batch(prompt: str, id_to_key: Dict[str, str], api_key: str) -> Optional[Dict[str, Dict[str, Any]]]:
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        for model_name in ("gemini-2.5-flash", "gemini-2.0-flash"):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={"response_mime_type": "application/json", "temperature": 0.1},
                )
                if resp and resp.text:
                    parsed = _parse_json_response(resp.text, id_to_key)
                    if parsed:
                        return parsed
            except Exception:
                continue
    except Exception:
        return None
    return None


def _call_groq_batch(
    prompt: str,
    id_to_key: Dict[str, str],
    api_key: str,
    batch_index: int = 0,
) -> tuple[Optional[Dict[str, Dict[str, Any]]], str]:
    try:
        from groq import Groq

        client = Groq(api_key=api_key, max_retries=0, timeout=25.0)
        # Rotate starting model across parallel batches to avoid 8,000 TPM throttling on any single model
        models = [
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
        ]
        ordered = models[batch_index % 2 :] + models[: batch_index % 2]
        # Keep gpt-oss models prioritized before legacy fallback
        if ordered[0] == "llama-3.3-70b-versatile":
            ordered = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "llama-3.3-70b-versatile"]

        for model_name in ordered:
            try:
                extra: Dict[str, Any] = {"reasoning_effort": "low"} if "gpt-oss" in model_name else {}
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "Return compact valid JSON only."},
                        {"role": "user", "content": prompt},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.1,
                    max_tokens=2400,
                    **extra,
                )
                content = resp.choices[0].message.content if resp.choices else ""
                if content:
                    parsed = _parse_json_response(content, id_to_key)
                    if parsed:
                        return parsed, model_name
            except Exception:
                continue
    except Exception:
        return None, ""
    return None, ""


def analyze_and_rank_commenters(
    commenters: List[CommenterProfile],
    phrase: str,
    gemini_api_key: Optional[str] = None,
    groq_api_key: Optional[str] = None,
    use_llm: bool = True,
    batch_size: int = 17,
) -> List[RankedCommenter]:
    """Rank deduplicated commenters using SentenceTransformer embeddings + optional LLM analysis."""
    if not commenters:
        return []

    emb_signals, vec_label = _compute_embedding_signals(commenters, phrase)
    g_key = (gemini_api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    q_key = (groq_api_key or os.getenv("GROQ_API_KEY") or "").strip()

    llm_map: Dict[str, Dict[str, Any]] = {}
    used_provider = f"Semantic Vectors ({vec_label})"

    if use_llm and (g_key or q_key):
        batches = [
            (idx, commenters[start : start + batch_size])
            for idx, start in enumerate(range(0, len(commenters), batch_size))
        ]
        # Run sequentially across alternating Groq models (~7s total for 49 profiles) to avoid concurrent TPM spikes
        for idx, batch in batches:
            prompt, id_to_key = _build_llm_prompt(batch, phrase)
            batch_result = None

            if g_key:
                batch_result = _call_gemini_batch(prompt, id_to_key, g_key)
                if batch_result:
                    used_provider = f"Hybrid ({vec_label} + Gemini LLM)"

            if not batch_result and q_key:
                batch_result, groq_model = _call_groq_batch(prompt, id_to_key, q_key, batch_index=idx)
                if batch_result:
                    used_provider = f"Hybrid ({vec_label} + Groq {groq_model})"

            if batch_result:
                llm_map.update(batch_result)

    is_tfidf = vec_label != EMBEDDING_MODEL_NAME
    llm_weight = 0.80 if is_tfidf else 0.65
    vec_weight = 1.0 - llm_weight

    ranked: List[RankedCommenter] = []
    for c, emb in zip(commenters, emb_signals):
        emb_score = float(emb["embedding_score"])
        llm_data = llm_map.get(c.profile_key)
        multi_post_bonus = min(6.0, float(max(0, c.post_count - 1) * 4.0))

        if llm_data:
            llm_score = float(max(0, min(100, float(llm_data.get("llm_score") or 0))))
            final_score = min(100.0, round(llm_weight * llm_score + vec_weight * emb_score + multi_post_bonus, 1))
            indicators = [str(x) for x in (llm_data.get("school_ecosystem_indicators") or []) if x]
            if not indicators and emb["semantic_indicators"]:
                indicators = emb["semantic_indicators"]

            ranked.append(
                RankedCommenter(
                    name=c.name,
                    linkedin_url=c.linkedin_url,
                    headline=c.headline,
                    current_role=str(llm_data.get("current_role") or "Not listed publicly"),
                    organization=str(llm_data.get("organization") or "Not listed publicly"),
                    location=str(llm_data.get("location") or "Not listed publicly"),
                    school_ecosystem_indicators=indicators,
                    persona_category=str(llm_data.get("persona_category") or emb["top_prototype"]),
                    relevance_score=final_score,
                    embedding_score=emb_score,
                    llm_score=llm_score,
                    explanation=str(llm_data.get("explanation") or ""),
                    post_count=c.post_count,
                    post_urls=c.post_urls,
                    appearances=c.appearances,
                    scoring_method=used_provider,
                )
            )
        else:
            parsed = _fallback_role_org_location(c.headline)
            final_score = min(100.0, round(emb_score + multi_post_bonus, 1))
            indicators = emb["semantic_indicators"] or ["No strong school-ecosystem signal"]
            explanation = (
                f"Semantic match ({emb_score}/100) via {vec_label} against "
                f"'{emb['top_prototype']}' profile prototype"
                + (f"; commented across {c.post_count} discovered posts." if c.post_count > 1 else ".")
            )

            ranked.append(
                RankedCommenter(
                    name=c.name,
                    linkedin_url=c.linkedin_url,
                    headline=c.headline,
                    current_role=parsed["role"],
                    organization=parsed["org"],
                    location=parsed["location"],
                    school_ecosystem_indicators=indicators,
                    persona_category=emb["top_prototype"],
                    relevance_score=final_score,
                    embedding_score=emb_score,
                    llm_score=None,
                    explanation=explanation,
                    post_count=c.post_count,
                    post_urls=c.post_urls,
                    appearances=c.appearances,
                    scoring_method=f"Semantic Vectors ({vec_label})",
                )
            )

    ranked.sort(key=lambda item: (item.relevance_score, item.post_count, item.embedding_score), reverse=True)
    for idx, item in enumerate(ranked, start=1):
        item.rank = idx

    return ranked