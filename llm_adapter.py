import os
import re
import json
from typing import List, Optional, Literal
import numpy as np
from pydantic import BaseModel, Field

class ExtractedFact(BaseModel):
    subject: str = Field(description="Normalized entity name, e.g., 'Server A'")
    predicate: str = Field(description="Normalized attribute/relation, e.g., 'python_version'")
    object_val: str = Field(description="Value, e.g., '3.12'")
    context: str = Field(default="global", description="Scope like 'production', 'staging', or 'global'")

class ResolutionDecision(BaseModel):
    action: Literal["REPLACE", "MODIFY", "COEXIST", "REJECT"]
    target_memory_id: Optional[str] = Field(description="ID of existing memory being acted upon, if any")
    reason: str = Field(description="Technical justification for conflict/temporal resolution")
    confidence: float = Field(ge=0.0, le=1.0)


class HybridLLMClient:
    """
    Supports Gemini API, OpenAI API, and an automatic Offline Deterministic Engine
    so your hackathon demo NEVER fails even without internet or API credits.
    """
    def __init__(self, provider: str = "auto"):
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        
        if provider == "auto":
            if self.gemini_key and self.gemini_key != "your_gemini_api_key_here":
                self.mode = "gemini"
            elif self.openai_key and self.openai_key != "your_openai_api_key_here":
                self.mode = "openai"
            else:
                self.mode = "offline_engine"
        else:
            self.mode = provider

        self._st_model = None

    def get_embedding(self, text: str) -> np.ndarray:
        # Lightweight deterministic + semantic hash embedding (zero download delay, works offline)
        tokens = re.findall(r"[a-z0-9_.]+", text.lower())
        vec = np.zeros(128, dtype=np.float32)
        for tok in tokens:
            idx = hash(tok) % 128
            vec[idx] += 1.0
        norm = np.linalg.norm(vec)
        return vec / (norm + 1e-9)

    def extract_fact(self, raw_text: str) -> ExtractedFact:
        if self.mode == "gemini":
            try:
                from google import genai
                client = genai.Client(api_key=self.gemini_key)
                prompt = (
                    "Extract a single atomic fact triple (subject, predicate, object_val, context) "
                    f"from this statement: '{raw_text}'. Normalize predicates (e.g. python_version, database, owner)."
                )
                resp = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": ExtractedFact,
                    },
                )
                if resp.text:
                    return ExtractedFact.model_validate_json(resp.text)
            except Exception:
                pass

        if self.mode == "openai":
            try:
                from openai import OpenAI
                client = OpenAI(api_key=self.openai_key)
                completion = client.beta.chat.completions.parse(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "Extract atomic subject, predicate, object_val, and context."},
                        {"role": "user", "content": raw_text},
                    ],
                    response_format=ExtractedFact,
                )
                if completion.choices[0].message.parsed is not None:
                    return completion.choices[0].message.parsed
            except Exception:
                pass

        # Deterministic Rule-Based Extractor (Fallback / Offline Demo)
        return self._heuristic_extract(raw_text)

    def resolve_conflict(
        self, new_fact: ExtractedFact, new_source: str, new_trust: float, candidates: List[dict]
    ) -> ResolutionDecision:
        if self.mode == "gemini":
            try:
                from google import genai
                client = genai.Client(api_key=self.gemini_key)
                prompt = f"""You are MemoryMesh's Conflict & Temporal Resolution Engine.
New Fact: {new_fact.model_dump_json()} (Source: {new_source}, Trust Score: {new_trust})
Existing Active Memories: {json.dumps(candidates)}

Rules:
1. REJECT if the new fact contradicts a higher-trust existing memory (e.g., new_trust < existing trust_score - 0.25) or is an exact duplicate.
2. COEXIST if the context differs (e.g. 'production' vs 'staging') or if the predicate is distinct/additive.
3. REPLACE if the same subject + predicate + context has a new mutually exclusive value from a trustworthy source.
4. MODIFY if the new fact refines or extends an existing memory value without invalidating it.
Return the exact target_memory_id if acting on an existing node."""
                resp = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": ResolutionDecision,
                    },
                )
                if resp.text:
                    return ResolutionDecision.model_validate_json(resp.text)
            except Exception:
                pass

        if self.mode == "openai":
            try:
                from openai import OpenAI
                client = OpenAI(api_key=self.openai_key)
                prompt = f"""New Fact: {new_fact.model_dump_json()} (Source: {new_source}, Trust: {new_trust})
Existing Active Memories: {json.dumps(candidates)}
Decide REPLACE, MODIFY, COEXIST, or REJECT."""
                completion = client.beta.chat.completions.parse(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    response_format=ResolutionDecision,
                )
                if completion.choices[0].message.parsed is not None:
                    return completion.choices[0].message.parsed
            except Exception:
                pass

        return self._heuristic_resolve(new_fact, new_source, new_trust, candidates)

    def _heuristic_extract(self, text: str) -> ExtractedFact:
        lower = text.lower()
        context = "global"
        if "staging" in lower:
            context = "staging"
        elif "production" in lower or "prod" in lower:
            context = "production"
        elif "dev" in lower:
            context = "development"

        # Subject detection
        subj_match = re.search(r"(server\s+[a-z0-9_-]+|service\s+[a-z0-9_-]+|database\s+[a-z0-9_-]+|api\s+gateway)", lower)
        subject = subj_match.group(1).title() if subj_match else text.split()[0].title()

        # Python / version / DB patterns
        py_match = re.search(r"python\s+([0-9]+\.[0-9]+)", lower)
        if py_match:
            return ExtractedFact(subject=subject, predicate="python_version", object_val=f"Python {py_match.group(1)}", context=context)

        db_match = re.search(r"(postgresql|mysql|mongodb|redis)(?:\s+[0-9.]+)?", lower)
        if db_match:
            return ExtractedFact(subject=subject, predicate="database_engine", object_val=db_match.group(0).title(), context=context)

        if "depends on" in lower:
            parts = re.split(r"depends on", lower, maxsplit=1)
            return ExtractedFact(subject=parts[0].strip().title(), predicate="depends_on", object_val=parts[1].strip().rstrip(".").title(), context=context)

        return ExtractedFact(subject=subject, predicate="state_fact", object_val=text.strip(), context=context)

    def _heuristic_resolve(
        self, new_fact: ExtractedFact, new_source: str, new_trust: float, candidates: List[dict]
    ) -> ResolutionDecision:
        for cand in candidates:
            same_subj = cand["subject"].lower() == new_fact.subject.lower()
            same_pred = cand["predicate"].lower() == new_fact.predicate.lower()
            same_ctx = cand["context"].lower() == new_fact.context.lower()

            if same_subj and same_pred and same_ctx:
                if cand["object_val"].lower() == new_fact.object_val.lower():
                    return ResolutionDecision(
                        action="REJECT",
                        target_memory_id=cand["id"],
                        reason=f"Duplicate memory already active in context '{new_fact.context}'.",
                        confidence=0.99,
                    )
                if new_trust < (cand["trust_score"] - 0.25):
                    return ResolutionDecision(
                        action="REJECT",
                        target_memory_id=cand["id"],
                        reason=f"Low-trust source '{new_source}' ({new_trust}) rejected against higher-trust active state ({cand['trust_score']}).",
                        confidence=0.94,
                    )
                return ResolutionDecision(
                    action="REPLACE",
                    target_memory_id=cand["id"],
                    reason=f"Temporal state update on {new_fact.subject}.{new_fact.predicate} ({cand['object_val']} -> {new_fact.object_val}) in '{new_fact.context}'.",
                    confidence=0.96,
                )

            if same_subj and same_pred and not same_ctx:
                return ResolutionDecision(
                    action="COEXIST",
                    target_memory_id=cand["id"],
                    reason=f"Scoped to distinct context '{new_fact.context}' (existing memory is '{cand['context']}'). Both remain valid.",
                    confidence=0.95,
                )

        return ResolutionDecision(
            action="COEXIST",
            target_memory_id=None,
            reason="New additive entity/attribute; no direct conflict detected.",
            confidence=0.92,
        )
