import os
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

# =========================================================
# 1. PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Anas AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# =========================================================
# 2. SECRETS / CONFIG
# =========================================================
def read_secret(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name, None)
        if value:
            return str(value)
    except Exception:
        pass
    return os.getenv(name, default)


GROQ_API_KEY = read_secret("GROQ_API_KEY")
DEFAULT_MODEL = read_secret("GROQ_MODEL", "openai/gpt-oss-20b")

if not GROQ_API_KEY:
    st.error("Groq API key not found.")
    st.info(
        "For local use, add GROQ_API_KEY=your_key to a .env file. "
        "For Streamlit Community Cloud, add GROQ_API_KEY under App → Settings → Secrets."
    )
    st.stop()

# =========================================================
# 3. SESSION STATE
# =========================================================
def new_conversation():
    return {
        "id": str(uuid.uuid4()),
        "title": "New conversation",
        "messages": [],
    }


if "conversations" not in st.session_state:
    first = new_conversation()
    st.session_state.conversations = [first]
    st.session_state.active_chat_id = first["id"]

if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = st.session_state.conversations[0]["id"]

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

if "regenerate_requested" not in st.session_state:
    st.session_state.regenerate_requested = False

active_chat = next(
    (c for c in st.session_state.conversations if c["id"] == st.session_state.active_chat_id),
    None,
)
if active_chat is None:
    active_chat = new_conversation()
    st.session_state.conversations.append(active_chat)
    st.session_state.active_chat_id = active_chat["id"]


def select_chat(chat_id: str):
    st.session_state.active_chat_id = chat_id
    st.session_state.pending_prompt = None
    st.rerun()


def to_langchain_history(messages):
    history = []
    for message in messages:
        if message["role"] == "user":
            history.append(HumanMessage(content=message["content"]))
        elif message["role"] == "assistant":
            history.append(AIMessage(content=message["content"]))
    return history


@st.cache_resource(show_spinner=False)
def get_chat_model(model_name, temperature, max_tokens, api_key):
    return ChatGroq(
        model=model_name,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=120,
        max_retries=2,
    )


# =========================================================
# 4. CUSTOM STREAMLIT CSS
# =========================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --page: #090b14;
        --panel: #111522;
        --panel-2: #171c2d;
        --border: rgba(164, 147, 255, .17);
        --muted: #9ba3b9;
        --text: #f4f3ff;
        --purple: #9b87ff;
        --blue: #69a9ff;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
          radial-gradient(ellipse at 75% 0%, rgba(105, 73, 190, .16), transparent 34%),
          radial-gradient(ellipse at 5% 35%, rgba(52, 100, 180, .10), transparent 30%),
          var(--page);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(9, 11, 20, .72);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111525 0%, #0d1120 100%);
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.1rem;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #b9bfd1;
    }

    .brand-row {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 8px 4px 18px 4px;
    }

    .brand-icon {
        width: 43px;
        height: 43px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 14px;
        font-size: 22px;
        background: linear-gradient(135deg, #8067f5, #438fe8);
        box-shadow: 0 8px 28px rgba(117, 91, 242, .30);
    }

    .brand-name {
        color: #fff;
        font-size: 20px;
        font-weight: 800;
        letter-spacing: -.6px;
        line-height: 1.1;
    }

    .brand-caption {
        color: #929bb3;
        font-size: 11px;
        margin-top: 4px;
        letter-spacing: .3px;
    }

    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 14px;
        padding: 4px 0 18px 0;
    }

    .eyebrow {
        color: #a99aff;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 2px;
        font-weight: 700;
        margin-bottom: 7px;
    }

    .page-title {
        font-size: clamp(27px, 4vw, 39px);
        font-weight: 800;
        letter-spacing: -1.6px;
        color: #fbfaff;
        line-height: 1.12;
        margin: 0;
    }

    .page-subtitle {
        color: #9da6bd;
        font-size: 14px;
        margin-top: 8px;
    }

    .online-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 8px 12px;
        border: 1px solid rgba(76, 210, 151, .22);
        border-radius: 999px;
        background: rgba(37, 150, 105, .10);
        color: #8ce6bb;
        font-size: 12px;
        white-space: nowrap;
    }

    .online-dot {
        width: 7px;
        height: 7px;
        background: #4ed49a;
        border-radius: 50%;
        box-shadow: 0 0 12px rgba(78, 212, 154, .8);
    }

    .hero {
        position: relative;
        overflow: hidden;
        border: 1px solid rgba(160, 140, 255, .24);
        border-radius: 24px;
        padding: 30px;
        margin: 20px 0 22px 0;
        background:
          radial-gradient(circle at 88% 18%, rgba(104, 132, 255, .25), transparent 28%),
          linear-gradient(125deg, rgba(83, 58, 159, .32), rgba(23, 36, 67, .88) 60%, rgba(19, 26, 45, .94));
        box-shadow: 0 18px 55px rgba(0, 0, 0, .20);
    }

    .hero-kicker {
        color: #c5baff;
        font-size: 12px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.8px;
        margin-bottom: 12px;
    }

    .hero h2 {
        color: #fff;
        font-size: clamp(25px, 3vw, 34px);
        letter-spacing: -1px;
        line-height: 1.15;
        margin: 0 0 10px 0;
    }

    .hero p {
        color: #c1c9df;
        font-size: 14px;
        max-width: 620px;
        line-height: 1.7;
        margin: 0;
    }

    .section-label {
        color: #dcd9f3;
        font-weight: 700;
        font-size: 13px;
        margin: 20px 0 10px 2px;
    }

    .mini-card {
        height: 100%;
        min-height: 115px;
        border: 1px solid var(--border);
        border-radius: 17px;
        padding: 16px;
        background: linear-gradient(145deg, rgba(29, 34, 55, .94), rgba(17, 22, 37, .94));
    }

    .mini-card-icon {
        font-size: 21px;
        margin-bottom: 10px;
    }

    .mini-card-title {
        color: #f5f3ff;
        font-size: 13px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .mini-card-desc {
        color: #9da7c0;
        font-size: 11px;
        line-height: 1.5;
    }

    [data-testid="stChatMessage"] {
        background: rgba(20, 25, 42, .72);
        border: 1px solid rgba(155, 135, 255, .12);
        border-radius: 18px;
        padding: 15px 17px;
        margin-bottom: 13px;
    }

    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: rgba(61, 67, 111, .23);
        border-color: rgba(130, 145, 255, .18);
    }

    [data-testid="stChatInput"] {
        border: 1px solid rgba(155, 135, 255, .32) !important;
        border-radius: 18px !important;
        background: #151a2a !important;
        box-shadow: 0 10px 35px rgba(0, 0, 0, .22);
    }

    [data-testid="stChatInput"] textarea {
        color: #f7f5ff !important;
    }

    .stButton > button {
        border-radius: 12px;
        border: 1px solid rgba(155, 135, 255, .22);
        background: rgba(31, 36, 59, .88);
        color: #f3f1ff;
        font-weight: 600;
        min-height: 42px;
        transition: all .18s ease;
    }

    .stButton > button:hover {
        border-color: #9b87ff;
        background: rgba(91, 72, 163, .35);
        color: white;
        transform: translateY(-1px);
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(110deg, #8067ed, #4d8fe8);
        border: 0;
        color: white;
    }

    .stTextInput input, .stSelectbox [data-baseweb="select"],
    .stTextArea textarea, .stSlider {
        border-radius: 10px;
    }

    div[data-testid="stExpander"] {
        border: 1px solid var(--border);
        border-radius: 13px;
        background: rgba(20, 25, 42, .45);
    }

    .muted-note {
        color: #858fa9;
        font-size: 11px;
        line-height: 1.6;
    }

    .footer {
        text-align: center;
        color: #737e99;
        font-size: 11px;
        padding: 28px 0 12px 0;
    }

    hr {
        border-color: rgba(155, 135, 255, .13) !important;
    }

    @media (max-width: 700px) {
        .hero { padding: 22px; border-radius: 18px; }
        .online-pill { font-size: 10px; padding: 7px 9px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# 5. SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
          <div class="brand-icon">✦</div>
          <div>
            <div class="brand-name">Anas AI</div>
            <div class="brand-caption">YOUR PERSONAL AI WORKSPACE</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("＋  New conversation", use_container_width=True, type="primary"):
        chat = new_conversation()
        st.session_state.conversations.append(chat)
        st.session_state.active_chat_id = chat["id"]
        st.rerun()

    st.markdown("#### Your conversations")
    history_query = st.text_input(
        "Search conversations",
        placeholder="Search your chats...",
        label_visibility="collapsed",
        key="history_search",
    )

    for chat in reversed(st.session_state.conversations):
        if history_query and history_query.lower() not in chat["title"].lower():
            continue
        active = chat["id"] == st.session_state.active_chat_id
        # Keep button labels short enough for the sidebar.
        label = ("●  " if active else "   ") + chat["title"][:32]
        if st.button(label, key=f"chat_{chat['id']}", use_container_width=True):
            select_chat(chat["id"])

    st.divider()
    st.markdown("#### Model configuration")

    model_name = st.text_input(
        "Groq model ID",
        value=DEFAULT_MODEL,
        help="Enter a model ID that is available in your Groq account.",
    )

    temperature = st.slider("Creativity", 0.0, 1.0, 0.6, 0.1)
    max_tokens = st.slider("Maximum response tokens", 256, 4096, 1024, 256)
    context_turns = st.slider("Conversation context (turns)", 1, 12, 6)

    answer_style = st.selectbox(
        "Answer style",
        ["Balanced", "Concise", "Detailed", "Teaching mode"],
        index=3,
    )

    with st.expander("Conversation actions"):
        if st.button("Rename current conversation", use_container_width=True):
            st.session_state.show_rename = True
        if st.button("Clear current conversation", use_container_width=True):
            active_chat["messages"] = []
            active_chat["title"] = "New conversation"
            st.rerun()
        if st.button("Delete current conversation", use_container_width=True):
            if len(st.session_state.conversations) > 1:
                st.session_state.conversations = [
                    c for c in st.session_state.conversations
                    if c["id"] != st.session_state.active_chat_id
                ]
                st.session_state.active_chat_id = st.session_state.conversations[0]["id"]
            else:
                active_chat["messages"] = []
                active_chat["title"] = "New conversation"
            st.rerun()

    if st.session_state.get("show_rename", False):
        new_title = st.text_input("New conversation name", value=active_chat["title"])
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Save", use_container_width=True):
                active_chat["title"] = new_title.strip() or "New conversation"
                st.session_state.show_rename = False
                st.rerun()
        with col_b:
            if st.button("Cancel", use_container_width=True):
                st.session_state.show_rename = False
                st.rerun()

    st.divider()
    st.markdown("#### Workspace")
    st.markdown(
        f"""
        <div class="muted-note">
          <b>Provider</b> · Groq Cloud<br>
          <b>Framework</b> · LangChain<br>
          <b>Messages</b> · {len(active_chat["messages"])}<br>
          <b>Runtime</b> · Streamlit
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Your API key is kept server-side.")

# =========================================================
# 6. MAIN HEADER
# =========================================================
left, right = st.columns([5, 1])
with left:
    st.markdown(
        """
        <div class="topbar">
          <div>
            <div class="eyebrow">AI assistant · LangChain + Groq</div>
            <h1 class="page-title">Anas AI <span style="color:#a795ff">✦</span></h1>
            <div class="page-subtitle">Think clearly. Build boldly. Learn something new.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with right:
    st.markdown(
        '<div style="text-align:right;padding-top:17px">'
        '<span class="online-pill"><span class="online-dot"></span> API configured</span>'
        "</div>",
        unsafe_allow_html=True,
    )

st.divider()

# =========================================================
# 7. WELCOME SCREEN / SUGGESTIONS
# =========================================================
if not active_chat["messages"]:
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">✦ Welcome to your AI workspace</div>
          <h2>What are we creating<br>or learning today?</h2>
          <p>Ask questions, explore ideas, write code, or work through a difficult concept.
          Anas AI is ready to help you move from curiosity to creation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-label">Start with an idea</div>', unsafe_allow_html=True)
    prompts = [
        ("🧠", "Understand a concept", "Explain self-attention in Transformers with a simple example."),
        ("⌨️", "Build with Python", "Teach me Python decorators with practical code examples."),
        ("🚀", "Create an AI project", "Give me a step-by-step LangChain project for my portfolio."),
    ]
    prompt_cols = st.columns(3)
    for i, (icon, title, prompt) in enumerate(prompts):
        with prompt_cols[i]:
            st.markdown(
                f"""
                <div class="mini-card">
                  <div class="mini-card-icon">{icon}</div>
                  <div class="mini-card-title">{title}</div>
                  <div class="mini-card-desc">A quick way to get started with Anas AI.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Try this prompt ↗", key=f"suggest_{i}", use_container_width=True):
                st.session_state.pending_prompt = prompt
                st.rerun()

# =========================================================
# 8. DISPLAY MESSAGES
# =========================================================
for message in active_chat["messages"]:

    if message["role"] == "user":
        avatar = "🧑‍💻"
    else:
        avatar = "🤖"

    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
# =========================================================
# 9. INPUT / REGENERATE
# =========================================================
user_prompt = st.chat_input("Message Anas AI...")

if st.session_state.pending_prompt:
    user_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if st.session_state.get("regenerate_requested"):
    st.session_state.regenerate_requested = False
    if active_chat["messages"] and active_chat["messages"][-1]["role"] == "assistant":
        active_chat["messages"].pop()
    if active_chat["messages"] and active_chat["messages"][-1]["role"] == "user":
        user_prompt = active_chat["messages"][-1]["content"]

# =========================================================
# 10. GENERATE RESPONSE
# =========================================================
if user_prompt:
    previous_messages = active_chat["messages"].copy()

    # Avoid duplicating the last user message when regenerating.
    is_regenerate = (
        len(previous_messages) >= 1
        and previous_messages[-1]["role"] == "user"
        and not (
            len(previous_messages) >= 2
            and previous_messages[-2]["role"] == "assistant"
        )
    )

    if not is_regenerate:
        active_chat["messages"].append({"role": "user", "content": user_prompt})

    if active_chat["title"] == "New conversation":
        title = " ".join(user_prompt.split())
        active_chat["title"] = title[:34] + ("…" if len(title) > 34 else "")

    style_instructions = {
        "Balanced": "Give clear, useful answers with enough detail.",
        "Concise": "Keep answers short and focused unless more detail is requested.",
        "Detailed": "Give comprehensive explanations, examples, and practical details.",
        "Teaching mode": "Teach step by step in beginner-friendly language. Define important terms, use simple examples, and explain difficult concepts.",
    }

    system_instructions = (
        "You are Anas AI, a helpful, friendly, accurate AI assistant. "
        "Use Markdown when helpful. Provide working code when requested. "
        "Never claim to perform actions you have not performed. "
        + style_instructions[answer_style]
    )

    # During regeneration, exclude the final user message from history because
    # it is passed separately as the current input below.
    history_source = previous_messages[:-1] if is_regenerate else previous_messages
    history = to_langchain_history(history_source[-(context_turns * 2):])

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "{instructions}"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ]
    )

    try:
        llm = get_chat_model(model_name.strip(), temperature, max_tokens, GROQ_API_KEY)
        chain = prompt | llm | StrOutputParser()

        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(user_prompt)

        with st.chat_message("assistant", avatar="✦"):
            with st.spinner("Anas AI is thinking..."):
                answer = st.write_stream(
                    chain.stream(
                        {
                            "instructions": system_instructions,
                            "chat_history": history,
                            "input": user_prompt,
                        }
                    )
                )

        active_chat["messages"].append({"role": "assistant", "content": answer})
        st.rerun()

    except Exception as exc:
        if active_chat["messages"] and active_chat["messages"][-1]["role"] == "user":
            active_chat["messages"].pop()
        st.error("Anas AI couldn't complete that request.")
        st.caption(f"{type(exc).__name__}: {str(exc)[:500]}")
        st.info("Check your Groq model ID, API key, internet connection, and API limits.")

# =========================================================
# 11. CHAT ACTIONS / EXPORT
# =========================================================
if active_chat["messages"]:
    st.divider()
    action_cols = st.columns([1, 1, 3])
    with action_cols[0]:
        if st.button("↻ Regenerate", use_container_width=True):
            if active_chat["messages"] and active_chat["messages"][-1]["role"] == "assistant":
                st.session_state.regenerate_requested = True
                st.rerun()
    with action_cols[1]:
        if st.button("＋ New chat", use_container_width=True):
            chat = new_conversation()
            st.session_state.conversations.append(chat)
            st.session_state.active_chat_id = chat["id"]
            st.rerun()

    export_text = "# Anas AI Conversation\n\n"
    for msg in active_chat["messages"]:
        role = "You" if msg["role"] == "user" else "Anas AI"
        export_text += f"## {role}\n\n{msg['content']}\n\n"

    st.download_button(
        "⬇ Download conversation",
        data=export_text,
        file_name="anas_ai_conversation.md",
        mime="text/markdown",
        use_container_width=True,
    )

# =========================================================
# 12. FOOTER
# =========================================================
st.markdown(
    """
    <div class="footer">
      ANAS AI &nbsp;·&nbsp; Built with Streamlit, LangChain & Groq
      <br>AI can make mistakes. Review important information.S
    </div>
    """,
    unsafe_allow_html=True,
)
