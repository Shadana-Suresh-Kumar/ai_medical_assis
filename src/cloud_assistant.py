import os
import re
from pathlib import Path

import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KB_PATH = PROJECT_ROOT / "data" / "approved_medical_edu.md"
HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"
DEFAULT_HF_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

REFUSAL_MESSAGE = (
    "I can only answer questions covered in the approved medical educational context."
)

_OUT_OF_SCOPE_PATTERNS = re.compile(
    r"\b("
    r"dose|dosage|dosing|insulin\s+unit|units?\s+of\s+insulin|"
    r"prescrib\w*|prescription|medication|medicine|drug|metformin|ozempic|"
    r"diagnos\w*|treatment\s+plan|cure|emergency|chest\s+pain|"
    r"lab\s+test|lab\s+result|blood\s+sugar\s+reading|a1c\s+result|"
    r"my\s+symptoms|what\s+should\s+i\s+take|should\s+i\s+stop"
    r")\b",
    re.IGNORECASE,
)

_SYSTEM_PROMPT = f"""You are a strict educational Q&A assistant for a diabetes risk prototype.
Follow these rules without exception:
- Answer ONLY using explicit facts stated in the CONTEXT below.
- Reply directly in 2-3 clear, complete sentences. Do not ask follow-up questions or repeat the context headers.
- Do NOT use outside medical knowledge, assumptions, or general guidelines.
- Do NOT provide insulin or medication dosages, treatment plans, diagnoses, or personal medical advice.
- If the CONTEXT does not explicitly answer the question, or if the question asks for medication/insulin dosage or clinical advice, respond with ONLY this exact sentence:
{REFUSAL_MESSAGE}"""


def _load_chunks(kb_path: Path) -> list[dict[str, str]]:
    if not kb_path.exists():
        raise FileNotFoundError(f"Approved knowledge base not found at {kb_path}")

    text = kb_path.read_text(encoding="utf-8")
    chunks: list[dict[str, str]] = []
    current_section = "Overview"

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("# "):
            current_section = line[2:].strip()
            continue
        if line.startswith("## "):
            current_section = line[3:].strip()
            continue
        cleaned = line.lstrip("-").strip()
        if cleaned:
            # Keep out-of-scope policy and generic intro lines out of normal retrieval
            sec_lower = current_section.lower()
            if "out-of-scope" in sec_lower or cleaned.startswith("In this prototype, screening indicators"):
                continue
            chunks.append(
                {
                    "section": current_section,
                    "text": cleaned,
                    "search_text": cleaned,
                }
            )
    return chunks


def _clean_markdown(text: str) -> str:
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return text.strip()


class LightweightMedicalAssistant:
    """Low-memory TF-IDF + Hugging Face Inference API RAG assistant."""

    def __init__(self, kb_path: Path = KB_PATH, min_score: float = 0.08):
        self.kb_path = kb_path
        self.min_score = min_score
        self.chunks = _load_chunks(kb_path)
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(
            [c["search_text"] for c in self.chunks]
        )
        self._cache: dict[str, str] = {}

    def retrieve(self, question: str, top_k: int = 3) -> list[tuple[dict[str, str], float]]:
        q_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(q_vec, self.matrix)[0]
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        if not ranked or float(ranked[0][1]) < self.min_score:
            return []
        cutoff = max(self.min_score, float(ranked[0][1]) * 0.45)
        return [
            (self.chunks[idx], float(score))
            for idx, score in ranked[:top_k]
            if float(score) >= cutoff
        ]

    def _call_hf_api(self, question: str, context: str, token: str, model_id: str) -> str | None:
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": f"{_SYSTEM_PROMPT}\n\nCONTEXT:\n{context}"},
                {"role": "user", "content": question},
            ],
            "temperature": 0.0,
            "max_tokens": 160,
        }
        try:
            resp = requests.post(HF_ROUTER_URL, headers=headers, json=payload, timeout=30)
            if not resp.ok:
                return None
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return None
            content = (choices[0].get("message") or {}).get("content", "").strip()
            return content or None
        except requests.exceptions.RequestException:
            return None

    def _extractive_fallback(self, matches: list[tuple[dict[str, str], float]]) -> str:
        snippets = [_clean_markdown(chunk["text"]) for chunk, _ in matches]
        return " ".join(snippets)

    def ask(
        self,
        question: str,
        hf_token: str | None = None,
        model_id: str | None = None,
    ) -> str:
        q = question.strip()
        if not q:
            return "Please enter a question."

        cache_key = f"{q.lower()}::{'llm' if hf_token else 'local'}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        if _OUT_OF_SCOPE_PATTERNS.search(q):
            self._cache[cache_key] = REFUSAL_MESSAGE
            return REFUSAL_MESSAGE

        matches = self.retrieve(q, top_k=3)
        if not matches:
            self._cache[cache_key] = REFUSAL_MESSAGE
            return REFUSAL_MESSAGE

        context = "\n".join(
            f"- ({chunk['section']}) {chunk['text']}" for chunk, _ in matches
        )

        token = (
            hf_token
            or os.getenv("HF_TOKEN")
            or os.getenv("HUGGINGFACEHUB_API_TOKEN")
            or ""
        ).strip()
        selected_model = (
            model_id or os.getenv("HF_MODEL_ID") or DEFAULT_HF_MODEL_ID
        ).strip()

        answer: str | None = None
        if token:
            answer = self._call_hf_api(q, context, token=token, model_id=selected_model)

        if not answer:
            answer = self._extractive_fallback(matches)

        self._cache[cache_key] = answer
        return answer
