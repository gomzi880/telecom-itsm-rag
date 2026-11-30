import streamlit as st
import os
from typing import Optional
from dotenv import load_dotenv

# Load local environment variables if available
load_dotenv()

from data.telecom_itsm_kb import (
    TELECOM_ITSM_DOCUMENT,
    PAGE_SPLITS,
    SAMPLE_QUESTIONS
)
from rag_engine import TelecomRAGEngine, TelecomITSMKnowledgeBase

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Telecom ITSM RAG Operations Assistant",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Carrier-Grade NOC Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #38bdf8;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #94a3b8;
        margin-bottom: 1.2rem;
    }
    .badge-p1 {
        background-color: #ef4444;
        color: white;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-sop {
        background-color: #0284c7;
        color: white;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .source-box {
        background-color: #1e293b;
        border-left: 4px solid #38bdf8;
        padding: 12px;
        border-radius: 4px;
        margin-bottom: 8px;
        font-size: 0.88rem;
    }
    .metric-card {
        background-color: #1e293b;
        padding: 12px;
        border-radius: 8px;
        border: 1px solid #334155;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


# --- SECRET RETRIEVAL HELPER ---
def get_secret(key_name: str) -> Optional[str]:
    """Retrieve secret from Streamlit secrets, env variables, or return None."""
    try:
        if key_name in st.secrets:
            return str(st.secrets[key_name])
    except Exception:
        pass
    return os.getenv(key_name, None)


# --- INITIALIZE SESSION STATE ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "👋 **Welcome to the Telecom ITSM Operations AI Assistant.**\n\n"
                "I am grounded exclusively in the **TelcoCore Standard Operating Manual (SOP-TEL-ITSM-2026-V4)** "
                "covering 4G/5G Core (UPF/AMF), DWDM optical transport, incident classification (P1-P4), "
                "SOP execution, CAB rules, and post-mortem SLA protocols.\n\n"
                "💡 *Try asking an operational question or select one from the quick prompts in the sidebar!*"
            ),
            "sources": []
        }
    ]

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/satellite-sending-signal.png", width=64)
    st.title("📡 Telco NOC Console")
    st.caption("Carrier-Grade ITSM Operations Hub")

    st.markdown("---")
    st.subheader("🔑 API Key Configuration")
    
    # Check pre-configured secrets (Streamlit Cloud or .env)
    env_openai_key = get_secret("OPENAI_API_KEY")
    env_deepseek_key = get_secret("DEEPSEEK_API_KEY")
    
    has_env_openai = bool(env_openai_key and not env_openai_key.startswith("sk-..."))
    has_env_deepseek = bool(env_deepseek_key and not env_deepseek_key.startswith("sk-..."))

    if has_env_openai:
        st.success("🟢 OpenAI Key: Loaded from Secrets", icon="✅")
        openai_input = env_openai_key
    else:
        openai_input = st.text_input(
            "OpenAI API Key (text-embedding-3-small)",
            value="",
            type="password",
            placeholder="sk-proj-...",
            help="Used for embedding the 3-page ITSM document into FAISS vector space."
        )

    if has_env_deepseek:
        st.success("🟢 DeepSeek Key: Loaded from Secrets", icon="✅")
        deepseek_input = env_deepseek_key
    else:
        deepseek_input = st.text_input(
            "DeepSeek API Key (deepseek-chat)",
            value="",
            type="password",
            placeholder="sk-...",
            help="Used for strict grounded question-answering with zero hallucination."
        )

    st.markdown("---")
    st.subheader("🎯 Quick Test Questions")
    st.caption("Click any question to ask immediately:")
    for idx, q in enumerate(SAMPLE_QUESTIONS):
        if st.button(f"👉 {q}", key=f"sq_{idx}", use_container_width=True):
            st.session_state.pending_prompt = q
            st.rerun()

    st.markdown("---")
    st.markdown("### ☁️ Streamlit Cloud Setup")
    st.info(
        "To deploy to Streamlit Cloud without re-typing keys:\n"
        "1. Go to your App settings on Streamlit Cloud\n"
        "2. Add to **Secrets**:\n"
        "```toml\n"
        "OPENAI_API_KEY = \"sk-...\"\n"
        "DEEPSEEK_API_KEY = \"sk-...\"\n"
        "```",
        icon="ℹ️"
    )


# --- RAG ENGINE FACTORY (CACHED) ---
@st.cache_resource(show_spinner=False)
def get_rag_engine(openai_key: Optional[str], deepseek_key: Optional[str]) -> TelecomRAGEngine:
    engine = TelecomRAGEngine(openai_api_key=openai_key, deepseek_api_key=deepseek_key)
    if openai_key and not openai_key.startswith("sk-..."):
        engine.build_or_load_index()
    return engine

rag_engine = get_rag_engine(openai_input, deepseek_input)

# Check if OpenAI quota warning should be shown
if rag_engine.embedding_error:
    st.warning(
        f"⚠️ **Embedding Notice**: {rag_engine.embedding_error}\n\n"
        "The system has automatically engaged the fallback semantic retriever. DeepSeek grounded answering remains 100% active!",
        icon="🔔"
    )


# --- MAIN HEADER ---
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown('<div class="main-header">📡 Telecom ITSM Grounded RAG Chatbot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Powered by <b>FAISS Vector Store</b> + '
        '<b>OpenAI text-embedding-3-small</b> (1536-dim) + <b>DeepSeek-Chat</b> LLM</div>',
        unsafe_allow_html=True
    )

with col_h2:
    is_ready, msg = rag_engine.is_configured()
    if is_ready and rag_engine.index is not None:
        st.success("🟢 FAISS & DeepSeek Ready", icon="⚡")
    elif is_ready:
        st.warning("🟡 Index Initializing...", icon="⏳")
    else:
        st.info("ℹ️ Enter API Keys in Sidebar", icon="🔑")


# --- TABS: CHAT, DOCUMENT VIEWER, VECTOR INSPECTOR ---
tab_chat, tab_doc, tab_vector = st.tabs([
    "💬 Operations Chatbot",
    "📄 Document Viewer (All 3 Pages)",
    "🔍 FAISS Vector Store & Grounding Inspector"
])


# =========================================================
# TAB 1: OPERATIONS CHATBOT
# =========================================================
with tab_chat:
    # Display message history
    for msg_data in st.session_state.messages:
        with st.chat_message(msg_data["role"]):
            st.markdown(msg_data["content"])
            
            # Show grounding sources if available
            if msg_data.get("sources"):
                with st.expander(f"🔎 Grounding Verification ({len(msg_data['sources'])} Retrieved Chunks)", expanded=False):
                    for i, src in enumerate(msg_data["sources"], 1):
                        score = src.get("similarity_score", 0.0)
                        st.markdown(
                            f"""
                            <div class="source-box">
                                <b>Chunk #{i}: {src.get('title')}</b> | 
                                <span class="badge-sop">Page {src.get('page_number')}</span> | 
                                <span class="badge-sop">Section: {src.get('section')}</span> | 
                                <b>Cosine Similarity: {score:.4f}</b>
                                <hr style="margin: 6px 0; border-color: #334155;"/>
                                <i>{src.get('text')}</i>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

    # Process pending question from quick buttons or standard chat input
    user_prompt = st.chat_input("Ask about SLAs, P1-P4 incidents, SOP-TEL-01/02/03, CAB windows...")
    if st.session_state.pending_prompt:
        user_prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if user_prompt:
        # Append User Message
        st.session_state.messages.append({"role": "user", "content": user_prompt, "sources": []})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        # Generate Grounded Response
        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant ITSM context and generating grounded response..."):
                retrieved_chunks = rag_engine.retrieve(user_prompt, top_k=3)
                result = rag_engine.generate_grounded_answer(user_prompt, retrieved_chunks)
                
                answer_content = result["answer"]
                st.markdown(answer_content)
                
                # Grounding verification display
                if retrieved_chunks:
                    with st.expander(f"🔎 Grounding Verification ({len(retrieved_chunks)} Retrieved Chunks)", expanded=True):
                        for i, src in enumerate(retrieved_chunks, 1):
                            score = src.get("similarity_score", 0.0)
                            st.markdown(
                                f"""
                                <div class="source-box">
                                    <b>Chunk #{i}: {src.get('title')}</b> | 
                                    <span class="badge-sop">Page {src.get('page_number')}</span> | 
                                    <span class="badge-sop">Section: {src.get('section')}</span> | 
                                    <b>Cosine Similarity: {score:.4f}</b>
                                    <hr style="margin: 6px 0; border-color: #334155;"/>
                                    <i>{src.get('text')}</i>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer_content,
                "sources": retrieved_chunks
            })


# =========================================================
# TAB 2: DOCUMENT VIEWER (VERIFY GROUNDING AGAINST RAW TEXT)
# =========================================================
with tab_doc:
    st.markdown("### 📖 Standard Operating Manual: TelcoCore Global Operations (SOP-TEL-ITSM-2026-V4)")
    st.caption("You can read the entire 3-page document text below to verify that every answer generated by DeepSeek is strictly grounded.")

    doc_col1, doc_col2, doc_col3 = st.columns(3)
    with doc_col1:
        st.markdown(
            '<div class="metric-card"><b>Page 1: SLA Matrix</b><br/><small>P1-P4, 5-Nines, $15k Penalties</small></div>',
            unsafe_allow_html=True
        )
    with doc_col2:
        st.markdown(
            '<div class="metric-card"><b>Page 2: Standard SOPs</b><br/><small>Fiber Cut, UPF HPA, Kafka Lag</small></div>',
            unsafe_allow_html=True
        )
    with doc_col3:
        st.markdown(
            '<div class="metric-card"><b>Page 3: CAB & RCA</b><br/><small>01:00-05:00 EMW, 45-Min Rule, 5-Whys</small></div>',
            unsafe_allow_html=True
        )

    st.markdown("<br/>", unsafe_allow_html=True)

    page_tabs = st.tabs([p["title"] for p in PAGE_SPLITS])
    for i, p in enumerate(PAGE_SPLITS):
        with page_tabs[i]:
            st.markdown(f"#### 📑 {p['title']}")
            st.info(f"**Key Sections:** {', '.join(p['sections'])}")
            st.code(p["content"], language="text")

    with st.expander("📄 View Full Raw Text (All 3 Pages Combined)"):
        st.text_area("Complete Document Payload", TELECOM_ITSM_DOCUMENT.strip(), height=400)


# =========================================================
# TAB 3: FAISS VECTOR STORE & GROUNDING INSPECTOR
# =========================================================
with tab_vector:
    st.markdown("### 🔬 FAISS Index & Semantic Chunking Metadata")
    st.caption("Review how the 3-page document is parsed into semantic vector embeddings.")

    chunks = TelecomITSMKnowledgeBase.get_chunks()
    
    col_v1, col_v2, col_v3 = st.columns(3)
    with col_v1:
        st.metric("Total Indexed Chunks", len(chunks))
    with col_v2:
        st.metric("Embedding Model", "text-embedding-3-small")
    with col_v3:
        st.metric("Vector Dimension", "1536-D (Inner Product / Cosine)")

    st.markdown("---")
    st.subheader("Interactive Semantic Retrieval Probe")
    test_query = st.text_input(
        "Enter a test query to probe FAISS vector distance:",
        value="What is the rollback condition if BER exceeds threshold?"
    )
    if st.button("Run FAISS Vector Probe", key="btn_probe"):
        results = rag_engine.retrieve(test_query, top_k=4)
        for rank, item in enumerate(results, 1):
            st.markdown(
                f"""
                <div class="source-box">
                    <b>Rank #{rank}: {item.get('title')}</b><br/>
                    <b>Page:</b> {item.get('page_number')} | <b>Section:</b> {item.get('section')} | 
                    <b>Score:</b> {item.get('similarity_score')}
                    <p style="margin-top: 6px;">{item.get('text')}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("---")
    st.subheader("All Indexed Chunks in Knowledge Base")
    for ch in chunks:
        with st.expander(f"📌 {ch['chunk_id']} - {ch['title']} ({len(ch['text'])} chars)"):
            st.write(f"**Page Number:** {ch['page_number']}")
            st.write(f"**Section Header:** {ch['section']}")
            st.text(ch["text"])
