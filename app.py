import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network
from dotenv import load_dotenv
from llm_adapter import HybridLLMClient
from memory_mesh import MemoryMesh

load_dotenv()

st.set_page_config(page_title="MemoryMesh | SNH-AI-03", layout="wide", page_icon="🧠")

# Initialize Session State
if "mesh" not in st.session_state:
    client = HybridLLMClient(provider="auto")
    st.session_state.llm_mode = client.mode
    st.session_state.mesh = MemoryMesh(llm_client=client)

mesh: MemoryMesh = st.session_state.mesh

# --- Header ---
st.title("🧠 MemoryMesh: Conflict-Aware Long-Term AI Memory")
st.caption(
    f"SNH-AI-03 Prototype • Active Reasoning Backend: **{st.session_state.llm_mode.upper()}** "
    "• Temporal Versioning + Provenance + Contradiction Graph"
)

# --- Sidebar: One-Click Hackathon Demo Scenarios ---
with st.sidebar:
    st.header("⚡ 1-Click Demo Scenarios")
    st.markdown("Run these sequentially to demonstrate all problem constraints:")

    if st.button("1️⃣ Ingest Initial Fact (Python 3.10)", use_container_width=True):
        res = mesh.ingest("Server A runs Python 3.10 in production.", source="devops_ci", trust_score=0.90)
        st.toast(f"Action: {res['status']}")

    if st.button("2️⃣ Temporal Shift (Migrate to 3.12)", use_container_width=True):
        res = mesh.ingest("Server A migrated to Python 3.12 in production.", source="devops_ci", trust_score=0.95)
        st.toast(f"Action: {res['status']} (Superseded old memory!)")

    if st.button("3️⃣ Context Split (Staging on 3.10)", use_container_width=True):
        res = mesh.ingest("Server A uses Python 3.10 in staging.", source="staging_manifest", trust_score=0.88)
        st.toast(f"Action: {res['status']} (Coexists in staging!)")

    if st.button("4️⃣ Low-Trust Contradiction (Reject)", use_container_width=True):
        res = mesh.ingest("Server A runs Python 2.7 in production.", source="unverified_slack_rumor", trust_score=0.20)
        st.toast(f"Action: {res['status']} (Blocked low-trust conflict!)")

    if st.button("5️⃣ Add Dependency (Billing API)", use_container_width=True):
        res = mesh.ingest("Service Billing depends on Server A.", source="arch_registry", trust_score=0.92)
        st.toast(f"Action: {res['status']} (Dependency linked!)")

    st.divider()
    if st.button("🗑️ Reset Memory Graph", use_container_width=True):
        client = HybridLLMClient(provider="auto")
        st.session_state.mesh = MemoryMesh(llm_client=client)
        st.rerun()

# --- Main Layout ---
col_left, col_right = st.columns([1.15, 1])

with col_left:
    st.subheader("1. Ingest New Memory")
    with st.form("ingest_form", clear_on_submit=True):
        raw_input = st.text_input(
            "Statement / Observation",
            placeholder="e.g., Server A migrated to Python 3.12 in production.",
        )
        c1, c2 = st.columns(2)
        source_input = c1.text_input("Source Provenance", value="admin_console")
        trust_input = c2.slider("Source Trust Score", 0.0, 1.0, 0.85, 0.05)
        submitted = st.form_submit_button("Ingest & Resolve Conflicts", use_container_width=True)
        if submitted and raw_input.strip():
            result = mesh.ingest(raw_input.strip(), source=source_input, trust_score=trust_input)
            status = result["status"]
            reason = result["decision"]["reason"]
            if status == "REJECT":
                st.error(f"**{status}**: {reason}")
            elif status == "REPLACE":
                st.warning(f"**{status}**: {reason}")
            else:
                st.success(f"**{status}**: {reason}")

    st.subheader("2. Context & Time-Travel Retrieval")
    q_col1, q_col2, q_col3 = st.columns([2, 1, 1])
    query_text = q_col1.text_input("Query Memory", value="What Python version does Server A use?")
    ctx_filter = q_col2.selectbox("Context", ["ALL", "production", "staging", "global"])
    include_hist = q_col3.checkbox("Include Historical", value=False)

    if query_text:
        hits = mesh.query(query_text, include_historical=include_hist, context_filter=ctx_filter)
        if not hits:
            st.info("No memories matched. Use the sidebar buttons or ingest a fact above.")
        for h in hits:
            badge = "🟢 CURRENT" if h["is_active"] else "⚪ HISTORICAL (Superseded)"
            with st.expander(f"{badge} | {h['subject']} → {h['object_val']} [{h['context']}] (ID: {h['id']})", expanded=True):
                st.write(
                    f"**Predicate:** `{h['predicate']}` | **Source:** `{h['source']}` (Trust: `{h['trust_score']}`) | "
                    f"**Valid From:** `{h['valid_from']}` | **Valid To:** `{h['valid_to'] or 'Present'}`"
                )

with col_right:
    st.subheader("3. Live Temporal Knowledge Graph")
    if mesh.graph.number_of_nodes() == 0:
        st.info("Graph is empty. Click **1️⃣ Ingest Initial Fact** in the sidebar to begin.")
    else:
        net = Network(height="400px", width="100%", bgcolor="#0e1117", directed=True)
        net.font_color = "white"  # type: ignore
        for nid, data in mesh.graph.nodes(data=True):
            is_active = data["is_active"]
            color = "#22c55e" if is_active else "#64748b"
            label = f"{data['subject']}\n{data['predicate']}: {data['object_val']}\n[{data['context']}]"
            title = (
                f"ID: {nid}<br>Status: {'ACTIVE' if is_active else 'HISTORICAL'}<br>"
                f"Source: {data['source']} ({data['trust_score']})<br>"
                f"Valid: {data['valid_from']} -> {data['valid_to'] or 'Present'}"
            )
            net.add_node(nid, label=label, title=title, color=color, shape="box")

        for u, v, edata in mesh.graph.edges(data=True):
            rel = edata.get("relation", "")
            ecolor = "#f59e0b" if rel == "SUPERSEDES" else "#38bdf8"
            net.add_edge(u, v, label=rel, color=ecolor, arrows="to")

        net.repulsion(node_distance=160, spring_length=140)
        html_graph = net.generate_html()
        components.html(html_graph, height=415)

    st.subheader("4. Contradiction & Provenance Audit Log")
    if mesh.audit_log:
        st.dataframe(mesh.audit_log, use_container_width=True, hide_index=True)
    else:
        st.caption("No resolution events logged yet.")
