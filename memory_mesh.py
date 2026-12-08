import uuid
import json
from datetime import datetime, timezone
from typing import Optional, List
import networkx as nx
import numpy as np
from llm_adapter import ExtractedFact, ResolutionDecision


class MemoryMesh:
    def __init__(self, llm_client):
        self.graph = nx.MultiDiGraph()
        self.llm = llm_client
        self.audit_log: List[dict] = []

    def _cosine_sim(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    def _find_candidates(self, fact: ExtractedFact, top_k: int = 5) -> List[dict]:
        query_vec = self.llm.get_embedding(f"{fact.subject} {fact.predicate} {fact.object_val}")
        scored = []
        for _, data in self.graph.nodes(data=True):
            if not data.get("is_active", True):
                continue
            sim = self._cosine_sim(query_vec, np.array(data["embedding"]))
            if data["subject"].lower() == fact.subject.lower():
                sim += 0.35
            if sim > 0.35:
                scored.append((sim, {k: v for k, v in data.items() if k != "embedding"}))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored[:top_k]]

    def ingest(self, raw_text: str, source: str = "user", trust_score: float = 0.85, timestamp: Optional[str] = None) -> dict:
        now = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        fact: ExtractedFact = self.llm.extract_fact(raw_text)
        candidates = self._find_candidates(fact)

        if not candidates:
            decision = ResolutionDecision(
                action="COEXIST",
                target_memory_id=None,
                reason="Initial memory ingestion; no prior conflicting state found.",
                confidence=1.0,
            )
        else:
            decision = self.llm.resolve_conflict(
                new_fact=fact, new_source=source, new_trust=trust_score, candidates=candidates
            )

        new_id = str(uuid.uuid4())[:8]
        vec = self.llm.get_embedding(f"{fact.subject} {fact.predicate} {fact.object_val}").tolist()

        if decision.action == "REJECT":
            self._log_event("REJECT", new_id, fact, source, trust_score, decision)
            return {
                "status": "REJECT",
                "fact": fact.model_dump(),
                "decision": decision.model_dump(),
            }

        self.graph.add_node(
            new_id,
            id=new_id,
            subject=fact.subject,
            predicate=fact.predicate,
            object_val=fact.object_val,
            context=fact.context,
            valid_from=now,
            valid_to=None,
            is_active=True,
            source=source,
            trust_score=trust_score,
            embedding=vec,
        )

        # Link dependency edges if predicate is depends_on
        if fact.predicate == "depends_on":
            for nid, ndata in self.graph.nodes(data=True):
                if nid != new_id and ndata.get("is_active") and ndata["subject"].lower() == fact.object_val.lower():
                    self.graph.add_edge(new_id, nid, relation="DEPENDS_ON", timestamp=now, reason="Service dependency")

        target_id = decision.target_memory_id
        if decision.action in ("REPLACE", "MODIFY") and target_id and self.graph.has_node(target_id):
            self.graph.nodes[target_id]["is_active"] = False
            self.graph.nodes[target_id]["valid_to"] = now
            self.graph.add_edge(
                new_id,
                target_id,
                relation="SUPERSEDES" if decision.action == "REPLACE" else "REFINES",
                timestamp=now,
                reason=decision.reason,
            )

        self._log_event(decision.action, new_id, fact, source, trust_score, decision)
        return {
            "status": decision.action,
            "node_id": new_id,
            "fact": fact.model_dump(),
            "decision": decision.model_dump(),
        }

    def query(self, question: str, include_historical: bool = False, context_filter: Optional[str] = None) -> List[dict]:
        q_vec = self.llm.get_embedding(question)
        results = []
        q_lower = question.lower()
        for _, data in self.graph.nodes(data=True):
            if not include_historical and not data["is_active"]:
                continue
            if context_filter and context_filter != "ALL" and data["context"].lower() != context_filter.lower():
                continue
            score = self._cosine_sim(q_vec, np.array(data["embedding"]))
            if data["subject"].lower() in q_lower:
                score += 0.30
            clean_node = {k: v for k, v in data.items() if k != "embedding"}
            clean_node["relevance"] = round(min(score, 1.0), 3)
            results.append(clean_node)
        results.sort(key=lambda x: (x["is_active"], x["relevance"]), reverse=True)
        return results[:8]

    def export_state(self) -> str:
        nodes = [{k: v for k, v in d.items() if k != "embedding"} for _, d in self.graph.nodes(data=True)]
        edges = [{"source": u, "target": v, **d} for u, v, d in self.graph.edges(data=True)]
        return json.dumps({"nodes": nodes, "edges": edges, "audit_log": self.audit_log}, indent=2)

    def _log_event(self, action: str, node_id: str, fact: ExtractedFact, source: str, trust: float, decision: ResolutionDecision):
        self.audit_log.insert(0, {
            "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
            "action": action,
            "node_id": node_id,
            "triple": f"({fact.subject}) -[{fact.predicate}]-> ({fact.object_val}) [{fact.context}]",
            "source": f"{source} (trust={trust})",
            "target_id": decision.target_memory_id,
            "reason": decision.reason,
            "confidence": decision.confidence,
        })
