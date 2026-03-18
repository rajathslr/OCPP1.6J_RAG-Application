"""
chat_ui.py — Streamlit chat UI for the OCPP 1.6 J RAG assistant.

Run with:
    streamlit run app/chat_ui.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st
import yaml

# ---------------------------------------------------------------------------
# Path setup — ensure project root is importable
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Page config — must be the FIRST Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="OCPP 1.6 J Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS for GPT-like dark theme
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Dark background */
    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
        min-height: 100vh;
    }

    /* Hide Streamlit branding */
    #MainMenu, footer, header { visibility: hidden; }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.03);
        border-right: 1px solid rgba(255, 255, 255, 0.07);
    }

    /* Chat message bubbles */
    [data-testid="stChatMessage"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 12px;
        margin-bottom: 0.75rem;
        padding: 0.5rem;
        backdrop-filter: blur(8px);
    }

    /* User message accent */
    [data-testid="stChatMessage"][data-testid*="user"] {
        background: rgba(99, 102, 241, 0.1);
        border-color: rgba(99, 102, 241, 0.2);
    }

    /* ============================================================
       TEXT VISIBILITY FIXES — use broad selectors to ensure
       typed text is always visible against the dark background
    ============================================================ */

    /* All textarea elements everywhere in the app */
    textarea,
    textarea:focus,
    textarea:active,
    div textarea,
    .stChatInput textarea,
    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInput"] > div > textarea,
    [data-baseweb="textarea"] textarea,
    [data-baseweb="base-input"] textarea {
        color: #f1f5f9 !important;
        background-color: rgba(30, 30, 60, 0.85) !important;
        border: 1px solid rgba(129, 140, 248, 0.45) !important;
        border-radius: 12px !important;
        caret-color: #818cf8 !important;
        -webkit-text-fill-color: #f1f5f9 !important;
    }

    /* Placeholder text */
    textarea::placeholder,
    [data-testid="stChatInput"] textarea::placeholder {
        color: #64748b !important;
        -webkit-text-fill-color: #64748b !important;
        opacity: 1 !important;
    }

    /* All regular text inputs too */
    input[type="text"],
    input[type="search"],
    input:not([type="checkbox"]):not([type="radio"]):not([type="submit"]) {
        color: #f1f5f9 !important;
        background-color: rgba(30, 30, 60, 0.85) !important;
        -webkit-text-fill-color: #f1f5f9 !important;
    }

    /* Chat message inner text — specific variants so we don't break code blocks */
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] ol,
    [data-testid="stChatMessage"] ul,
    [data-testid="stChatMessage"] h1,
    [data-testid="stChatMessage"] h2,
    [data-testid="stChatMessage"] h3,
    [data-testid="stChatMessage"] strong,
    [data-testid="stChatMessage"] em {
        color: #f1f5f9 !important;
    }

    /* Explicit Dark Theme for Code Blocks */
    [data-testid="stChatMessage"] pre {
        background-color: #151520 !important; /* Dark background */
        border: 1px solid rgba(129, 140, 248, 0.3) !important;
        border-radius: 8px !important;
    }

    /* Syntax higlight text colors inside pre */
    [data-testid="stChatMessage"] pre code {
        color: #f1f5f9 !important; /* Readable base color */
        background-color: transparent !important; 
    }

    /* Inline code blocks */
    [data-testid="stChatMessage"] p code, 
    [data-testid="stChatMessage"] li code {
        color: #818cf8 !important; /* Accent color for inline code */
        background-color: rgba(255, 255, 255, 0.1) !important;
        border-radius: 4px !important;
        padding: 0.15rem 0.3rem !important;
    }

    /* Markdown content in main area */
    .element-container p,
    .element-container span,
    .stMarkdown p,
    .stMarkdown li {
        color: #e2e8f0 !important;
    }

    /* Sidebar text */
    [data-testid="stSidebar"] * {
        color: #cbd5e1 !important;
    }
    [data-testid="stSidebar"] .metric-card span {
        color: #818cf8 !important;
    }

    /* ============================================================ */

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #4f46e5);
        color: white !important;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 500;
        transition: all 0.2s ease;
        width: 100%;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #818cf8, #6366f1);
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
    }

    /* Badges / metrics */
    .metric-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.85rem;
        color: #94a3b8;
    }
    .metric-card span {
        color: #818cf8;
        font-weight: 600;
    }

    /* Source expander */
    .streamlit-expanderHeader {
        font-size: 0.8rem;
        color: #94a3b8 !important;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 3px; }

    /* Title gradient */
    .title-gradient {
        background: linear-gradient(135deg, #818cf8, #6ee7b7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 0;
    }
    .subtitle {
        color: #64748b;
        font-size: 0.9rem;
        margin-top: 0.25rem;
        margin-bottom: 1.5rem;
    }
    /* Token usage badge */
    .token-badge {
        display: inline-flex;
        gap: 0.6rem;
        align-items: center;
        background: rgba(99, 102, 241, 0.12);
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 8px;
        padding: 0.3rem 0.7rem;
        font-size: 0.75rem;
        color: #94a3b8;
        margin-top: 0.5rem;
    }
    .token-badge .tok-num {
        color: #818cf8;
        font-weight: 600;
    }
    .token-badge .tok-est {
        color: #f59e0b;
        font-size: 0.7rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Load config
# ---------------------------------------------------------------------------
@st.cache_resource
def load_config():
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


CONFIG = load_config()
APP_CFG = CONFIG.get("app", {})
MEMORY_CFG = CONFIG.get("memory", {})
MAX_TURNS = MEMORY_CFG.get("max_history_turns", 6)
SHOW_SOURCES = APP_CFG.get("show_sources", True)


# ---------------------------------------------------------------------------
# Ingestion helper (runs in-process for the sidebar button)
# ---------------------------------------------------------------------------
def trigger_ingestion(force: bool = True):
    """Run ingestion pipeline and display progress in the UI."""
    from ingest.embed_and_store import run_ingestion

    with st.spinner("📄 Ingesting PDF — this may take a few minutes…"):
        try:
            run_ingestion(config_path=str(ROOT / "config.yaml"), force=force)
            st.success("✅ Ingestion complete!")
            # Clear cached retriever so it picks up the new collection
            load_retriever.clear()
        except FileNotFoundError as e:
            st.error(
                f"❌ PDF not found: {e}\n\n"
                "Please place `ocpp_1.6j.pdf` in the `data/` folder."
            )
        except Exception as e:
            st.error(f"❌ Ingestion failed: {e}")


# ---------------------------------------------------------------------------
# Retriever loader (cached across sessions)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_retriever():
    from rag.retriever import Retriever
    return Retriever(CONFIG)


@st.cache_resource
def load_llm():
    from rag.llm_client import LLMClient
    return LLMClient(CONFIG)


# ---------------------------------------------------------------------------
# Check if collection exists; auto-trigger ingestion if not
# ---------------------------------------------------------------------------
def collection_ready() -> bool:
    try:
        r = load_retriever()
        return r.count() > 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "history" not in st.session_state:
    st.session_state.history = []  # [{role, content}, …]

# Token counters
if "session_tokens" not in st.session_state:
    st.session_state.session_tokens = {
        "prompt": 0,
        "completion": 0,
        "total": 0,
        "calls": 0,
    }


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<p class="title-gradient">⚡ OCPP RAG</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">OCPP 1.6 J Assistant</p>', unsafe_allow_html=True)

    st.divider()

    # Config display
    strategy = CONFIG.get("chunking", {}).get("strategy", "N/A")
    model_name = CONFIG.get("embeddings", {}).get("model", "N/A")

    st.markdown(
        f"""
        <div class="metric-card">🗂️ Strategy: <span>{strategy}</span></div>
        <div class="metric-card">🧠 Embed Model: <span>{model_name}</span></div>
        """,
        unsafe_allow_html=True,
    )

    # Chunk count (live)
    try:
        retriever = load_retriever()
        chunk_count = retriever.count()
        st.markdown(
            f'<div class="metric-card">📦 Chunks in DB: <span>{chunk_count:,}</span></div>',
            unsafe_allow_html=True,
        )
    except Exception:
        st.markdown(
            '<div class="metric-card">📦 Chunks in DB: <span>Not ingested</span></div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Token Usage Counter ──────────────────────────────────────
    st.markdown("**🔢 Token Usage (Session)**", unsafe_allow_html=False)
    tok = st.session_state.session_tokens
    st.markdown(
        f"""
        <div class="metric-card">📥 Prompt: <span>{tok['prompt']:,}</span></div>
        <div class="metric-card">📤 Completion: <span>{tok['completion']:,}</span></div>
        <div class="metric-card">🔢 Total: <span>{tok['total']:,}</span></div>
        <div class="metric-card">💬 API Calls: <span>{tok['calls']}</span></div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    if st.button("🔄 Re-ingest PDF"):
        trigger_ingestion(force=True)
        st.rerun()

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.history = []
        st.session_state.session_tokens = {"prompt": 0, "completion": 0, "total": 0, "calls": 0}
        st.rerun()


# ---------------------------------------------------------------------------
# Main area — title
# ---------------------------------------------------------------------------
st.markdown(
    '<h1 class="title-gradient">⚡ OCPP 1.6 J Assistant</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="subtitle">Ask anything about the OCPP 1.6 J specification</p>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Auto-ingest on first load
# ---------------------------------------------------------------------------
if not collection_ready():
    st.info(
        "🔍 No vector database found. Starting automatic ingestion of the PDF…\n\n"
        "Make sure `ocpp_1.6j.pdf` is in the `data/` folder."
    )
    trigger_ingestion(force=True)
    st.rerun()

# ---------------------------------------------------------------------------
# Render existing messages
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show sources for assistant messages
        if msg["role"] == "assistant" and SHOW_SOURCES and msg.get("sources"):
            with st.expander("📚 Sources", expanded=False):
                for i, src in enumerate(msg["sources"], 1):
                    meta = src.get("metadata", {})
                    section = meta.get("section", "Unknown")
                    page = meta.get("page", "?")
                    score = src.get("score", 0.0)
                    text_preview = src.get("text", "")[:400]

                    st.markdown(
                        f"**[{i}] Section:** `{section}` | **Page:** {page} | **Score:** {score:.3f}"
                    )
                    st.caption(text_preview + ("…" if len(src.get("text", "")) > 400 else ""))
                    if i < len(msg["sources"]):
                        st.divider()

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
if prompt := st.chat_input("Ask about OCPP 1.6 J…"):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Retrieve context
    retriever = load_retriever()
    chunks = retriever.retrieve(prompt)

    # Build messages
    from rag.prompt_builder import build_messages

    # Trim history to last N turns (each turn = 2 messages)
    trimmed_history = st.session_state.history[-(MAX_TURNS * 2):]
    messages = build_messages(prompt, chunks, trimmed_history)

    # Stream response
    llm = load_llm()
    full_response = ""

    with st.chat_message("assistant"):
        placeholder = st.empty()
        for token in llm.stream(messages):
            full_response += token
            placeholder.markdown(full_response + "▌")
        placeholder.markdown(full_response)

        # ── Token usage badge ────────────────────────────────────
        usage = llm.last_usage
        is_est = usage.get("estimated", False)
        est_label = '<span class="tok-est">(~est)</span>' if is_est else ""
        st.markdown(
            f"""
            <div class="token-badge">
                📥 Prompt: <span class="tok-num">{usage['prompt_tokens']:,}</span>
                &nbsp;|&nbsp;
                📤 Completion: <span class="tok-num">{usage['completion_tokens']:,}</span>
                &nbsp;|&nbsp;
                🔢 Total: <span class="tok-num">{usage['total_tokens']:,}</span>
                {est_label}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Accumulate session totals
        st.session_state.session_tokens["prompt"] += usage["prompt_tokens"]
        st.session_state.session_tokens["completion"] += usage["completion_tokens"]
        st.session_state.session_tokens["total"] += usage["total_tokens"]
        st.session_state.session_tokens["calls"] += 1

        # Show sources inline
        if SHOW_SOURCES and chunks:
            with st.expander("📚 Sources", expanded=False):
                for i, src in enumerate(chunks, 1):
                    meta = src.get("metadata", {})
                    section = meta.get("section", "Unknown")
                    page = meta.get("page", "?")
                    score = src.get("score", 0.0)
                    text_preview = src.get("text", "")[:400]

                    st.markdown(
                        f"**[{i}] Section:** `{section}` | **Page:** {page} | **Score:** {score:.3f}"
                    )
                    st.caption(text_preview + ("…" if len(src.get("text", "")) > 400 else ""))
                    if i < len(chunks):
                        st.divider()

    # Update session state
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": full_response,
            "sources": chunks,
        }
    )

    # Update conversation history for memory
    st.session_state.history.append({"role": "user", "content": prompt})
    st.session_state.history.append({"role": "assistant", "content": full_response})
