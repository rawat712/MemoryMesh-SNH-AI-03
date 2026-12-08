# MemoryMesh (SNH-AI-03) — Conflict-Aware Long-Term AI Memory

**SpectoV National Hackathon '26 | Track 1: Artificial Intelligence**

MemoryMesh replaces naive append-only vector storage with a **Temporal Contradiction & Provenance Knowledge Graph**. Every incoming memory is parsed into a structured triple, compared against active graph states, and resolved via four deterministic actions: `REPLACE`, `MODIFY`, `COEXIST`, or `REJECT`.

## Features
- **Temporal Validity (`valid_from` / `valid_to`)**: Superseded facts are marked historical (`is_active=False`) with directed `SUPERSEDES` edges instead of being overwritten or duplicated.
- **Provenance & Trust Guardrails**: Low-trust sources cannot overwrite verified high-trust facts.
- **Context Isolation**: Production, staging, and development states coexist cleanly without false contradictions.
- **Time-Travel Retrieval**: Query current truth by default or toggle historical audit views.

## Quickstart in VS Code
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
