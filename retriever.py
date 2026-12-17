"""
Retrieval module: finds historical incidents similar to a proposed deployment.

Technique: TF-IDF vectorisation + cosine similarity (scikit-learn).
This is classic lexical retrieval (it matches WORDS). It is NOT neural/semantic
embedding retrieval and no LLM is involved.
"""
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from scorer import DeploymentInput

DATA_PATH = Path(__file__).resolve().parent / "incident_data.json"

# ---- Configurable settings -------------------------------------------------
TOP_K = 3               # maximum number of incidents to return
MIN_SIMILARITY = 0.15   # below this, an incident is NOT considered relevant
MEMORY_HIGH_MB = 1024   # query expansion: memory at/above this adds memory keywords
CPU_HIGH_PCT = 75       # query expansion: CPU above this adds CPU keywords
# ----------------------------------------------------------------------------


def load_incidents(path: Path = DATA_PATH) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def incident_to_text(incident: dict) -> str:
    """Flatten one incident into a single searchable text document."""
    parts = [
        incident["title"],
        incident["description"],
        incident["root_cause"],
        incident["impact"],
        incident["resolution"],
        " ".join(incident.get("tags", [])),
    ]
    return " ".join(parts)


def build_query(inputs: DeploymentInput) -> str:
    """
    Build the search query from the developer's description PLUS keywords derived
    from the structured fields (simple rule-based query expansion).
    Keywords are only added when a metric is elevated, so a low-risk deployment
    does not get matched to unrelated incidents.
    """
    parts = [inputs.description]
    if inputs.memory_mb >= MEMORY_HIGH_MB:
        parts.append("high memory usage memory exhaustion out-of-memory")
    if inputs.cpu_pct > CPU_HIGH_PCT:
        parts.append("high cpu usage cpu consumption instability")
    if inputs.traffic == "High":
        parts.append("high traffic load unavailable")
    if inputs.category == "Dependency Update":
        parts.append("dependency update library upgrade compatibility")
    elif inputs.category == "Configuration Change":
        parts.append("configuration change settings startup failure")
    return " ".join(parts)


class IncidentRetriever:
    def __init__(self, incidents: list[dict]):
        self.incidents = incidents
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform(
            [incident_to_text(i) for i in incidents]
        )

    def search(self, query: str, top_k: int = TOP_K,
               min_similarity: float = MIN_SIMILARITY) -> list[dict]:
        """Return up to top_k incidents with similarity >= min_similarity,
        most similar first. Returns [] when nothing is relevant enough."""
        if not query.strip():
            return []
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).ravel()
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results = []
        for idx in ranked[:top_k]:
            if scores[idx] >= min_similarity:
                item = dict(self.incidents[idx])
                item["similarity"] = float(scores[idx])
                results.append(item)
        return results


# ---- Learned incidents (Fig 01 stage 10: knowledge-base update) -------------
LEARNED_PATH = Path(__file__).resolve().parent / "learned_incidents.json"


def load_learned_incidents(path: Path = LEARNED_PATH) -> list[dict]:
    """Incidents added by the system itself after a failed rollout (may not exist yet)."""
    if not Path(path).exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def save_learned_incident(incident: dict, path: Path = LEARNED_PATH) -> None:
    learned = load_learned_incidents(path)
    learned.append(incident)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(learned, f, indent=2)


def reset_learned_incidents(path: Path = LEARNED_PATH) -> None:
    """Delete learned incidents (use before a demo to return to the original 10)."""
    p = Path(path)
    if p.exists():
        p.unlink()


def load_all_incidents() -> list[dict]:
    """Original knowledge base + incidents learned so far."""
    return load_incidents() + load_learned_incidents()
