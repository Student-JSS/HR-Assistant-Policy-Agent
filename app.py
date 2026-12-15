"""Streamlit chatbot UI for the HR Policy Assistant.

Run with:
    streamlit run app.py
"""

import streamlit as st

from hr_assistant import config
from hr_assistant.pipeline import ask, build_hr_assistant

st.set_page_config(
    page_title="HR Policy Chatbot",
    page_icon="💬",
    layout="centered",
)

CUSTOM_CSS = """
<style>
    .block-container {
        max-width: 780px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .chat-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 1rem 1.25rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid rgba(148, 163, 184, 0.2);
        color: #f8fafc;
        margin-bottom: 1.25rem;
    }
    .chat-header-title {
        font-size: 1.35rem;
        font-weight: 700;
        margin: 0;
    }
    .chat-header-sub {
        font-size: 0.85rem;
        color: #94a3b8;
        margin: 0.15rem 0 0 0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SUGGESTED_QUESTIONS = [
    "How many paid annual leave days do I get?",
    "What is the work from home policy?",
    "What is the notice period during probation?",
]


@st.cache_resource(show_spinner="Starting HR Policy Assistant...")
def get_agent():
    """Build and cache the RAG agent (Pinecone + LLM)."""
    return build_hr_assistant()


def init_state():
    """Initialize chat history and pending prompt state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def missing_required_keys() -> list[str]:
    """Return names of any missing required API keys."""
    missing = []
    if not config.GROQ_API_KEY:
        missing.append("GROQ_API_KEY")
    if not config.JINA_API_KEY:
        missing.append("JINA_API_KEY")
    if not config.PINECONE_API_KEY:
        missing.append("PINECONE_API_KEY")
    return missing


def main():
    init_state()

    col_title, col_clear = st.columns([5, 1], vertical_alignment="center")
    with col_title:
        st.markdown(
            """
            <div class="chat-header">
                <div>
                    <div class="chat-header-title">💬 HR Policy Assistant</div>
                    <div class="chat-header-sub">Ask anything about company leave, WFH, probation, reimbursements, or conduct</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_clear:
        if st.button("New Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    missing = missing_required_keys()
    if missing:
        st.warning(
            f"Missing `.env` key(s): **{', '.join(missing)}**. Add them to start chatting.",
            icon="⚠️",
        )

    if not st.session_state.messages:
        st.caption("Try asking:")
        cols = st.columns(len(SUGGESTED_QUESTIONS))
        for col, q in zip(cols, SUGGESTED_QUESTIONS):
            with col:
                if st.button(q, use_container_width=True):
                    st.session_state.pending_prompt = q
                    st.rerun()

    for msg in st.session_state.messages:
        avatar = "🧑" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])

    user_input = st.chat_input("Type your HR question...")
    if st.session_state.pending_prompt:
        user_input = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if not user_input:
        return

    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_input)

    if missing:
        reply = f"Unable to respond — missing `{', '.join(missing)}` in `.env`."
        st.session_state.messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant", avatar="🤖"):
            st.error(reply)
        return

    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking..."):
            try:
                agent = get_agent()
                reply = ask(agent, user_input)
            except Exception as exc:
                st.error(f"Error: {exc}")
                return
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
