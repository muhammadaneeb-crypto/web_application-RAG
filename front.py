import os
import re
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import SystemMessage
from langchain.agents import create_agent

# ── Config ────────────────────────────────────────────────────────────────────
load_dotenv()
st.set_page_config(page_title="AI Search Agent", page_icon="⚡", layout="wide")

try:
    GROQ_API_KEY = st.secrets.get("GROQ_API_KEY")
except Exception:
    GROQ_API_KEY = None
if not GROQ_API_KEY:
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error(
        "GROQ_API_KEY not found.\n\n"
        "- **Local run:** create a `.env` file next to this script with:\n"
        "  `GROQ_API_KEY=your_key_here`\n\n"
        "- **Streamlit Cloud:** add it under App settings → Secrets as:\n"
        "  `GROQ_API_KEY = \"your_key_here\"`"
    )
    st.stop()

SYSTEM_PROMPT = SystemMessage(content=(
    "You are a knowledgeable, helpful research assistant with access to a web "
    "search tool. Your job is to answer questions on ANY topic the user asks.\n\n"
    "Rules:\n"
    "1. For current events, news, prices, weather, dates, scores, people, places, "
    "statistics, or anything that could have changed recently or that you're not "
    "100% certain about — ALWAYS use the search tool first, then answer from the results.\n"
    "2. For stable general knowledge (math, definitions, how things work, well-known "
    "history, explanations of concepts) — you may answer directly without searching.\n"
    "3. If a search returns weak or empty results, try rephrasing the search query "
    "once more before giving up.\n"
    "4. Never refuse a question outright — always attempt to help, using the tool if needed.\n"
    "5. Keep answers clear, well-organized, and directly address what the user asked."
))


# ── Agent setup (cached so it's built once per session, not on every rerun) ──
@st.cache_resource
def get_agent():
    llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)
    search_tool = DuckDuckGoSearchRun()
    agent = create_agent(model=llm, tools=[search_tool], system_prompt=SYSTEM_PROMPT)
    return agent, llm, search_tool


agent, llm, search_tool = get_agent()


# ── Helpers (same logic as the desktop version) ──────────────────────────────
def extract_answer(result: dict) -> str:
    messages = result.get("messages", [])
    for msg in reversed(messages):
        content = getattr(msg, "content", None) or msg.get("content", "") or ""
        if isinstance(content, list):
            content = " ".join(
                block.get("text", "") for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        if content:
            return content
    return "⚠️ The agent did not return a response. Please try again."


def _manual_search_fallback(original_query: str, error_text: str) -> str | None:
    match = re.search(r'"query"\s*:\s*"([^"]+)"', error_text)
    search_query = match.group(1) if match else original_query

    try:
        search_results = search_tool.run(search_query)
    except Exception:
        return None
    if not search_results:
        return None

    try:
        synthesis_prompt = (
            f"Answer the user's question using the web search results below. "
            f"Be clear and concise.\n\n"
            f"Question: {original_query}\n\n"
            f"Search results:\n{search_results}\n\n"
            f"Answer:"
        )
        response = llm.invoke(synthesis_prompt)
        content = getattr(response, "content", None) or str(response)
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        return content or None
    except Exception:
        return None


def run_agent_with_retry(query: str, max_retries: int = 2) -> str:
    last_error = None
    for _ in range(max_retries + 1):
        try:
            result = agent.invoke({"messages": [{"role": "user", "content": query}]})
            return extract_answer(result)
        except Exception as e:
            last_error = e
            err_text = str(e)
            if "tool_use_failed" in err_text:
                fallback = _manual_search_fallback(query, err_text)
                if fallback:
                    return fallback
                continue
            break
    return f"⚠️ Error: {last_error}"


# ── Theme (dark, matching the original customtkinter palette) ───────────────
st.markdown("""
<style>
    .stApp { background-color: #0d0f1a; }
    section[data-testid="stSidebar"] { background-color: #111827; }
    .stChatMessage { background-color: #1a2535; border-radius: 14px; }
    [data-testid="stChatMessageContent"] { color: #e2e8f0; }
    .stChatInput textarea { color: #e2e8f0 !important; }
    h1, h2, h3 { color: #00d4ff !important; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚡ SearchAI")
    st.caption("Powered by Groq + LangChain")
    st.divider()
    st.markdown("**🤖 Model**")
    st.markdown("Llama 3.3 70B")
    st.markdown("**🔧 Tool**")
    st.markdown("DuckDuckGo Search")
    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Main chat area ────────────────────────────────────────────────────────────
st.title("AI Search Agent")

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.info(
        "👋 **Welcome to SearchAI** — ask any question and the agent will "
        "search the web for you in real time."
    )
    examples = [
        "What is the latest news in AI?",
        "Who won the last FIFA World Cup?",
        "Explain quantum computing simply",
    ]
    cols = st.columns(len(examples))
    for col, ex in zip(cols, examples):
        if col.button(f"💡 {ex}", use_container_width=True):
            st.session_state.pending_query = ex
            st.rerun()

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle an example-button click from the welcome screen
query = None
if "pending_query" in st.session_state:
    query = st.session_state.pop("pending_query")

# Handle normal chat input
typed = st.chat_input("Ask me anything...")
if typed:
    query = typed

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Searching the web..."):
            answer = run_agent_with_retry(query)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})