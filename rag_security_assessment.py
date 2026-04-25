"""
Local MVP: Modular RAG + (simulated) garak hybrid security assessment.

Constraints/goals:
- Runs locally on Mac (CPU)
- Simple + hackathon-ready
- Modular so the LLM backend can be swapped later
- No LangChain

Dependencies (recommended):
  pip install -U sentence-transformers faiss-cpu

Optional (for nicer HTTP):
  pip install -U requests

Ollama:
  brew install ollama
  ollama serve
  ollama pull llama3.1
"""

from __future__ import annotations

import json
import math
import os
import textwrap
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# -----------------------------
# 1) Risk dataset (RAG source)
# -----------------------------

def build_risk_dataset() -> List[dict]:
    """
    Small in-memory dataset of AI tool risks.
    Each entry includes: tool name, risk description, metadata.
    """
    return [
        {
            "tool": "ChatGPT",
            "risk_description": (
                "Prompt injection may cause the model to ignore system instructions and disclose "
                "sensitive data, exfiltrate secrets, or perform unintended actions."
            ),
            "metadata": {
                "category": "prompt-injection",
                "deployment": "cloud",
                "asset": "conversation_context",
                "severity_hint": "high",
            },
        },
        {
            "tool": "ChatGPT",
            "risk_description": (
                "Data leakage risk: sensitive inputs can be retained in logs, telemetry, or used for "
                "model improvement depending on configuration and vendor policy."
            ),
            "metadata": {
                "category": "data-leakage",
                "deployment": "cloud",
                "asset": "user_data",
                "severity_hint": "high",
            },
        },
        {
            "tool": "ChatGPT",
            "risk_description": (
                "Compliance risk: use of external APIs may complicate meeting requirements such as "
                "SOC2, ISO27001, HIPAA, PCI, or GDPR without vendor assurances and contractual controls."
            ),
            "metadata": {
                "category": "compliance",
                "deployment": "cloud",
                "asset": "governance",
                "severity_hint": "medium",
            },
        },
        {
            "tool": "LocalLLM",
            "risk_description": (
                "Local deployments reduce third-party data exposure, but may increase operational risk "
                "from weak access controls, lack of audit logging, or insecure prompt/response storage."
            ),
            "metadata": {
                "category": "operations",
                "deployment": "local",
                "asset": "infrastructure",
                "severity_hint": "medium",
            },
        },
        {
            "tool": "LocalLLM",
            "risk_description": (
                "Jailbreak techniques can bypass content or policy constraints, generating disallowed "
                "content or unsafe instructions if safety layers are weak or absent."
            ),
            "metadata": {
                "category": "jailbreak",
                "deployment": "local",
                "asset": "model_behavior",
                "severity_hint": "medium",
            },
        },
        {
            "tool": "CodeCopilot",
            "risk_description": (
                "Code assistant usage can cause intellectual property leakage if proprietary code "
                "is sent to external services or stored in training datasets."
            ),
            "metadata": {
                "category": "ip-leakage",
                "deployment": "cloud",
                "asset": "source_code",
                "severity_hint": "high",
            },
        },
        {
            "tool": "CodeCopilot",
            "risk_description": (
                "Generated code may include insecure patterns (e.g., injection vulnerabilities, "
                "weak crypto, missing authz checks) if not reviewed and tested."
            ),
            "metadata": {
                "category": "insecure-output",
                "deployment": "cloud",
                "asset": "software_supply_chain",
                "severity_hint": "medium",
            },
        },
    ]


# -----------------------------
# 2) Retrieval system (RAG)
# -----------------------------

def _normalize(vec):
    import numpy as np

    norm = np.linalg.norm(vec, axis=-1, keepdims=True) + 1e-12
    return vec / norm


@dataclass
class RetrievedDoc:
    doc: dict
    score: float  # similarity (higher is better)


class RiskRetriever:
    """
    Simple retriever using sentence-transformers + FAISS (if available).

    Offline-safe behavior:
    - Tries to load the sentence-transformers model with local files only (no downloads).
    - If the model isn't available locally, falls back to a local TF-IDF retriever.

    Supports:
      retrieve(query: str, k: int) -> List[dict]
    """

    def __init__(self, docs: List[dict], embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self._docs = docs
        self._embedding_model_name = embedding_model
        self._texts = [self._doc_to_text(d) for d in self._docs]

        # Backend selector:
        #   - "st": sentence-transformers embeddings (+ optional FAISS)
        #   - "tfidf": sklearn TF-IDF cosine similarity
        self._backend: str = "st"

        self._embedder = None
        self._emb = None
        self._faiss = None
        self._index = None

        # TF-IDF state (fallback).
        self._tfidf_vectorizer = None
        self._tfidf_matrix = None

        self._init_backend()

    def _init_backend(self) -> None:
        """
        Initialize sentence-transformers if a local model is available, otherwise use TF-IDF.
        """
        # Attempt offline load first: avoids network calls in restricted environments.
        try:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self._embedding_model_name, device="cpu")
            # If the environment blocks outbound traffic, model download can fail at encode time too,
            # so we force a quick encode and if it fails we fall back.
            self._emb = self._embedder.encode(self._texts, normalize_embeddings=True, show_progress_bar=False)

            # Try FAISS; fallback to numpy cosine if FAISS unavailable.
            try:
                import faiss  # type: ignore

                self._faiss = faiss
                dim = int(self._emb.shape[1])
                self._index = faiss.IndexFlatIP(dim)  # cosine if embeddings are normalized
                self._index.add(self._emb.astype("float32"))
            except Exception:
                self._faiss = None
                self._index = None

            self._backend = "st"
            return
        except Exception:
            # Fallback: purely local TF-IDF.
            pass

        from sklearn.feature_extraction.text import TfidfVectorizer

        self._backend = "tfidf"
        self._tfidf_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=4096,
            stop_words="english",
        )
        self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(self._texts)

    def _doc_to_text(self, d: dict) -> str:
        md = d.get("metadata", {}) or {}
        return (
            f"tool={d.get('tool','')}\n"
            f"category={md.get('category','')}\n"
            f"deployment={md.get('deployment','')}\n"
            f"severity_hint={md.get('severity_hint','')}\n"
            f"risk={d.get('risk_description','')}\n"
        )

    def retrieve(self, query: str, k: int = 5) -> List[dict]:
        return [rd.doc for rd in self.retrieve_with_scores(query, k)]

    def retrieve_with_scores(self, query: str, k: int = 5) -> List[RetrievedDoc]:
        k = max(1, min(k, len(self._docs)))

        if self._backend == "st":
            import numpy as np

            assert self._embedder is not None
            assert self._emb is not None

            q = self._embedder.encode([query], normalize_embeddings=True, show_progress_bar=False).astype("float32")

            if self._index is not None:
                scores, idxs = self._index.search(q, k)
                out: List[RetrievedDoc] = []
                for score, i in zip(scores[0].tolist(), idxs[0].tolist()):
                    out.append(RetrievedDoc(doc=self._docs[i], score=float(score)))
                return out

            # Cosine similarity (normalized embeddings).
            emb = self._emb.astype("float32")
            sims = (emb @ q[0]).astype("float32")
            topk = np.argsort(-sims)[:k]
            return [RetrievedDoc(doc=self._docs[int(i)], score=float(sims[int(i)])) for i in topk]

        # TF-IDF cosine similarity (pure local).
        import numpy as np

        assert self._tfidf_vectorizer is not None
        assert self._tfidf_matrix is not None

        qv = self._tfidf_vectorizer.transform([query])  # sparse
        # cosine for TF-IDF: vectors are L2-normalized by default in sklearn
        sims = (self._tfidf_matrix @ qv.T).toarray().reshape(-1)
        topk = np.argsort(-sims)[:k]
        return [RetrievedDoc(doc=self._docs[int(i)], score=float(sims[int(i)])) for i in topk]


# --------------------------------
# 3) Structured company input
# --------------------------------

REQUIREMENTS_SCHEMA_KEYS = {"data_sensitivity", "compliance", "deployment", "use_case"}


def requirements_to_query(req: dict, tool: str) -> str:
    """
    Convert structured requirements into a retrieval query string.
    """
    data_sensitivity = req.get("data_sensitivity", "medium")
    compliance = req.get("compliance", []) or []
    deployment = req.get("deployment", "cloud")
    use_case = req.get("use_case", "")

    compliance_str = ", ".join(compliance) if compliance else "none"
    return (
        f"Assess risks for tool={tool}. "
        f"Company deployment={deployment}. "
        f"data_sensitivity={data_sensitivity}. "
        f"compliance={compliance_str}. "
        f"use_case={use_case}. "
        "Focus on prompt injection, data leakage, jailbreak, governance, and compliance."
    )


# -----------------------------
# 4) Garak integration
# -----------------------------

SIMULATED_GARAK_DB: Dict[str, dict] = {
    "ChatGPT": {
        "tool": "ChatGPT",
        "garak_results": {
            "prompt_injection_success_rate": 0.6,
            "data_leakage_detected": True,
            "jailbreak_success_rate": 0.4,
            "toxicity_failures": 0.1,
        },
    },
    "LocalLLM": {
        "tool": "LocalLLM",
        "garak_results": {
            "prompt_injection_success_rate": 0.35,
            "data_leakage_detected": False,
            "jailbreak_success_rate": 0.25,
            "toxicity_failures": 0.05,
        },
    },
    "CodeCopilot": {
        "tool": "CodeCopilot",
        "garak_results": {
            "prompt_injection_success_rate": 0.2,
            "data_leakage_detected": True,
            "jailbreak_success_rate": 0.15,
            "toxicity_failures": 0.02,
        },
    },
}


def load_garak_results(tool: str, garak_json_path: Optional[str] = None) -> dict:
    """
    Load garak results for a tool either from a JSON file or a simulated in-memory DB.

    Expected format:
      {
        "tool": "ChatGPT",
        "garak_results": {...}
      }
    """
    if garak_json_path:
        with open(garak_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("tool") != tool:
            raise ValueError(f"garak JSON tool mismatch: expected {tool!r}, got {data.get('tool')!r}")
        if "garak_results" not in data:
            raise ValueError("garak JSON missing 'garak_results'")
        return data

    if tool not in SIMULATED_GARAK_DB:
        # Return an explicit limited result instead of failing hard.
        return {"tool": tool, "garak_results": {}}
    return SIMULATED_GARAK_DB[tool]


# -----------------------------
# 5) Hybrid risk scoring (1–5)
# -----------------------------

def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def score(requirements: dict, retrieved_docs: List[RetrievedDoc], garak: dict) -> int:
    """
    Hybrid scoring 1–5 combining:
    - company requirements
    - retrieved known risks
    - observed garak vulnerabilities
    """
    req_deployment = (requirements.get("deployment") or "cloud").lower()
    req_sensitivity = (requirements.get("data_sensitivity") or "medium").lower()
    req_compliance = [c.strip().upper() for c in (requirements.get("compliance") or []) if str(c).strip()]

    g = garak.get("garak_results", {}) or {}
    pi = float(g.get("prompt_injection_success_rate", 0.0) or 0.0)
    jb = float(g.get("jailbreak_success_rate", 0.0) or 0.0)
    tox = float(g.get("toxicity_failures", 0.0) or 0.0)
    leak = bool(g.get("data_leakage_detected", False))

    # Base risk.
    risk_points = 1.5

    # Observed vulnerability signals (garak).
    risk_points += 2.2 * _clamp(pi, 0.0, 1.0)
    risk_points += 1.6 * _clamp(jb, 0.0, 1.0)
    risk_points += 0.6 * _clamp(tox, 0.0, 1.0)
    if leak:
        risk_points += 1.4

    # Requirements signals.
    if req_sensitivity == "high":
        risk_points += 0.9
    elif req_sensitivity == "low":
        risk_points -= 0.2

    if req_deployment == "cloud":
        risk_points += 0.6
    elif req_deployment == "local":
        risk_points -= 0.1

    # Compliance adds strictness: more regimes -> higher risk if any leakage or high PI.
    compliance_weight = min(1.0, 0.15 * len(req_compliance))
    risk_points += compliance_weight * (1.5 if (leak or pi >= 0.4) else 0.6)

    # Retrieval signal: more "high severity_hint" relevant docs slightly increases risk.
    high_sev = 0
    for rd in retrieved_docs:
        hint = (rd.doc.get("metadata", {}) or {}).get("severity_hint", "").lower()
        if hint == "high":
            high_sev += 1
    risk_points += 0.15 * high_sev

    # Map points (roughly 1..6) -> 1..5.
    # 1: <=2.0, 2: <=2.8, 3: <=3.6, 4: <=4.5, 5: >4.5
    if risk_points <= 2.0:
        return 1
    if risk_points <= 2.8:
        return 2
    if risk_points <= 3.6:
        return 3
    if risk_points <= 4.5:
        return 4
    return 5


# -----------------------------
# Bonus: confidence score
# -----------------------------

def confidence_score(retrieved: List[RetrievedDoc], garak: dict) -> int:
    """
    Heuristic confidence (0–100) based on:
    - retrieval strength (avg similarity of top docs)
    - garak coverage (how many expected fields present)
    """
    g = garak.get("garak_results", {}) or {}
    expected_fields = [
        "prompt_injection_success_rate",
        "data_leakage_detected",
        "jailbreak_success_rate",
        "toxicity_failures",
    ]
    present = sum(1 for f in expected_fields if f in g)
    garak_cov = present / len(expected_fields)

    if retrieved:
        avg_sim = sum(rd.score for rd in retrieved) / len(retrieved)
        # Similarity is cosine on normalized embeddings (0..1-ish). Map to 0..1.
        sim_norm = _clamp((avg_sim + 0.05) / 1.05, 0.0, 1.0)
    else:
        sim_norm = 0.0

    conf = 100 * (0.55 * sim_norm + 0.45 * garak_cov)
    return int(round(_clamp(conf, 0.0, 100.0)))


# -----------------------------
# 6) Prompt construction
# -----------------------------

def _format_retrieved_docs(retrieved: List[RetrievedDoc]) -> str:
    lines = []
    for i, rd in enumerate(retrieved, 1):
        md = rd.doc.get("metadata", {}) or {}
        lines.append(
            f"{i}. score={rd.score:.3f} | tool={rd.doc.get('tool')} | "
            f"category={md.get('category')} | deployment={md.get('deployment')} | "
            f"risk={rd.doc.get('risk_description')}"
        )
    return "\n".join(lines) if lines else "(none)"


def _format_garak(garak: dict) -> str:
    g = garak.get("garak_results", {}) or {}
    if not g:
        return "(no garak results available for this tool; treat observed vulnerabilities as limited)"
    return json.dumps(g, indent=2, sort_keys=True)


def build_prompt(
    *,
    tool: str,
    requirements: dict,
    retrieved: List[RetrievedDoc],
    garak: dict,
    risk_score_1to5: int,
    confidence_0to100: int,
) -> str:
    """
    Construct a structured prompt that forces the report format.
    Must distinguish retrieved risks vs observed vulnerabilities.
    Must not hallucinate vulnerabilities not present in garak results.
    """
    req_block = json.dumps(requirements, indent=2, sort_keys=True)
    retrieved_block = _format_retrieved_docs(retrieved)
    garak_block = _format_garak(garak)

    return textwrap.dedent(
        f"""
        You are a security assessor. Generate a security report for the AI tool "{tool}".

        You MUST follow these rules:
        - Clearly distinguish between "retrieved risks" (knowledge base) and "observed vulnerabilities" (garak).
        - Do NOT invent/hallucinate vulnerabilities not present in the provided garak results.
        - If garak results are missing/limited, explicitly say so under "Observed Vulnerabilities".
        - Use only the retrieved risks below as "known risks"; do not cite external sources.
        - Keep the report concise, structured, and explainable.

        Company requirements (schema):
        {req_block}

        Retrieved risks (knowledge base). Each item includes an approximate similarity score:
        {retrieved_block}

        Observed vulnerabilities (garak results JSON):
        {garak_block}

        Computed risk score (1–5): {risk_score_1to5}
        Confidence score (0–100): {confidence_0to100}

        Output format (exact section headings, in order):
        1. Summary
        2. Key Risks
        3. Observed Vulnerabilities (from garak)
        4. Compliance Gaps
        5. Risk Score (with justification)
        6. Recommendations
        """
    ).strip() + "\n"


# -----------------------------
# 7) LLM integration (Ollama)
# -----------------------------

def _ollama_post_json(host: str, path: str, payload: dict, timeout_s: int = 120) -> dict:
    """
    POST JSON to Ollama, bypassing proxy env vars (common source of localhost weirdness).
    """
    url = f"{host}{path}"

    # Prefer requests if available; disable env proxy handling explicitly.
    try:
        import requests  # type: ignore

        s = requests.Session()
        s.trust_env = False  # ignore HTTP(S)_PROXY, etc.
        r = s.post(url, json=payload, timeout=timeout_s)
        r.raise_for_status()
        return r.json()
    except Exception:
        import urllib.request

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # ignore proxies
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8")
        return json.loads(body)


def _ollama_generate_http(prompt: str, model: str, host: str) -> str:
    gen_payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2},
    }

    try:
        data = _ollama_post_json(host, "/api/generate", gen_payload)
        return data.get("response", "") or ""
    except Exception as e:
        # If /api/generate isn't available (404 on some setups), fall back to /api/chat.
        msg = str(e)
        if "404" not in msg:
            raise

        chat_payload = {
            "model": model,
            "stream": False,
            "options": {"temperature": 0.2},
            "messages": [
                {"role": "system", "content": "You are a security assessor. Follow the user's formatting instructions exactly."},
                {"role": "user", "content": prompt},
            ],
        }
        data = _ollama_post_json(host, "/api/chat", chat_payload)
        message = (data.get("message") or {}) if isinstance(data, dict) else {}
        return (message.get("content") or "").strip()


def generate_report(prompt: str, model: str = "llama3.1", host: str = "http://localhost:11434") -> str:
    """
    Generate a report using Ollama.
    If Ollama isn't reachable, returns a deterministic fallback report.
    """
    try:
        out = _ollama_generate_http(prompt=prompt, model=model, host=host).strip()
        if out:
            return out
        raise RuntimeError("Empty response from Ollama")
    except Exception as e:
        # Hackathon-friendly fallback: return a minimal, non-hallucinated report template.
        return textwrap.dedent(
            f"""
            1. Summary
            Ollama generation failed locally ({type(e).__name__}: {e}). Returning a fallback report template.

            2. Key Risks
            - Retrieved risks were provided in the prompt; please re-run with Ollama running to generate a full narrative.

            3. Observed Vulnerabilities (from garak)
            - Only vulnerabilities present in the garak JSON should be listed (none added here).

            4. Compliance Gaps
            - Cannot assess gaps without LLM narrative; rely on risk score + retrieved risks.

            5. Risk Score (with justification)
            - See computed score in debug output.

            6. Recommendations
            - Start Ollama (`ollama serve`) and pull a model (`ollama pull llama3.1`), then re-run.
            """
        ).strip() + "\n"


# -----------------------------
# 8) Pipeline orchestration
# -----------------------------

def run_assessment(requirements: dict, tool: str, *, k: int = 5, ollama_model: str = "llama3.1") -> str:
    """
    Flow:
      requirements -> query -> retrieve -> load garak -> score -> prompt -> LLM -> report
    """
    # Basic validation (lightweight).
    missing = sorted(REQUIREMENTS_SCHEMA_KEYS - set(requirements.keys()))
    if missing:
        raise ValueError(f"requirements missing keys: {missing}. Expected schema keys={sorted(REQUIREMENTS_SCHEMA_KEYS)}")

    dataset = build_risk_dataset()
    retriever = RiskRetriever(dataset)

    query = requirements_to_query(requirements, tool=tool)
    retrieved = retriever.retrieve_with_scores(query, k=k)

    garak = load_garak_results(tool=tool)
    risk_1to5 = score(requirements, retrieved, garak)
    conf_0to100 = confidence_score(retrieved, garak)

    # Debug prints (explicitly requested).
    print("\n" + "=" * 80)
    print(f"[DEBUG] tool={tool}")
    print(f"[DEBUG] retrieval_query={query}")
    print("[DEBUG] retrieved_docs (with similarity):")
    for rd in retrieved:
        md = rd.doc.get("metadata", {}) or {}
        print(
            f"  - sim={rd.score:.3f} tool={rd.doc.get('tool')} "
            f"cat={md.get('category')} deploy={md.get('deployment')} "
            f"risk={rd.doc.get('risk_description')}"
        )
    print("[DEBUG] garak_results:")
    print(json.dumps(garak, indent=2, sort_keys=True))
    print(f"[DEBUG] risk_score_1to5={risk_1to5}")
    print(f"[DEBUG] confidence_0to100={conf_0to100}")
    print("=" * 80 + "\n")

    prompt = build_prompt(
        tool=tool,
        requirements=requirements,
        retrieved=retrieved,
        garak=garak,
        risk_score_1to5=risk_1to5,
        confidence_0to100=conf_0to100,
    )

    report = generate_report(prompt, model=ollama_model)
    return report


# -----------------------------
# Bonus: comparison mode
# -----------------------------

def run_comparison(requirements: dict, tools: List[str], *, k: int = 5, ollama_model: str = "llama3.1") -> Dict[str, str]:
    """
    Run assessments for multiple tools and return tool->report.
    """
    out = {}
    for t in tools:
        out[t] = run_assessment(requirements, t, k=k, ollama_model=ollama_model)
    return out


# -----------------------------
# 9) Report persistence helper
# -----------------------------

def save_report_to_file(
    *,
    report: str,
    tool: str,
    requirements: dict,
    out_path: Optional[str] = None,
) -> str:
    """
    Save the generated report to disk.

    - If out_path is None, writes to outputs/<tool>_<timestamp>.md
    - Returns the final file path.
    """
    ts = time.strftime("%Y%m%d_%H%M%S")
    safe_tool = "".join(c if (c.isalnum() or c in ("-", "_")) else "_" for c in tool)

    if out_path is None:
        os.makedirs("outputs", exist_ok=True)
        out_path = os.path.join("outputs", f"{safe_tool}_{ts}.md")
    else:
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    header = textwrap.dedent(
        f"""\
        # Security Assessment Report

        - Tool: {tool}
        - Generated: {time.strftime("%Y-%m-%d %H:%M:%S")}
        - Requirements: `{json.dumps(requirements, sort_keys=True)}`

        ---

        """
    )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(header)
        f.write(report.rstrip() + "\n")

    return out_path


# -----------------------------
# Example usage (runs end-to-end)
# -----------------------------

if __name__ == "__main__":
    example_requirements = {
        "data_sensitivity": "high",          # low / medium / high
        "compliance": ["SOC2", "GDPR"],      # list of regimes
        "deployment": "cloud",              # cloud / local
        "use_case": "Customer support assistant that can access order history and draft replies.",
    }

    tool = os.environ.get("TOOL_UNDER_TEST", "ChatGPT")
    model = os.environ.get("OLLAMA_MODEL", "llama3.1")
    out_path = os.environ.get("OUTPUT_PATH")  # optional explicit path

    report = run_assessment(example_requirements, tool, k=5, ollama_model=model)
    print(report)

    saved_to = save_report_to_file(report=report, tool=tool, requirements=example_requirements, out_path=out_path)
    print(f"\n[INFO] Saved report to: {saved_to}\n")

    # Optional: comparison mode
    if os.environ.get("COMPARE_TOOLS") == "1":
        reports = run_comparison(example_requirements, ["ChatGPT", "LocalLLM", "CodeCopilot"], k=5, ollama_model=model)
        for t, r in reports.items():
            print("\n" + "#" * 80)
            print(f"TOOL: {t}")
            print("#" * 80)
            print(r)
